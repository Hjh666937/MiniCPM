"""S3 batching 轴：并发序列数扫描。

工具选型的原因：
- llama-bench 的 -b 只是 prompt 微批大小，不是并发请求数，不能用于本阶段
- llama-batched-bench 的 -npl 才是并行 prompt 数，且直接输出聚合吞吐与总耗时

必须注意的口径：
llama.cpp 的 KV cache 在启动时按 -c 预分配（统一 KV buffer），
所以固定 -c 扫描并发时，峰值显存基本不变，batching 的显存成本被前置了。
因此本脚本提供两种 ctx 模式：
  fixed : -c 固定，隔离出"吞吐换延迟"的纯调度效应
  min   : -c 取该并发下的最小需求，显存随并发线性增长，反映真实容量成本
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
from collect import PeakSampler, gpu_baseline_mb, query_buffers  # noqa: E402


def buffer_args(a, ctx):
    """query_buffers 只认 llama-cli 那套参数，这里包一层对齐口径。"""
    return SimpleNamespace(
        llama_cli=a.llama_cli, model=a.model, device="cuda" if a.ngl > 0 else "cpu",
        ngl=a.ngl, kv_type=a.kv_type, kv_type_v=None, flash_attn=False,
        timeout=a.timeout,
    )


def run_once(a, ctx, pl):
    cmd = [
        a.llama_batched_bench, "-m", a.model,
        "-c", str(ctx), "-b", str(a.n_batch), "-ub", str(a.ubatch),
        "-ngl", str(a.ngl), "-ctk", a.kv_type, "-ctv", a.kv_type,
        "-npp", str(a.npp), "-ntg", str(a.ntg), "-npl", str(pl),
        "-kvu" if a.kv_layout == "unified" else "-no-kvu",
        "--output-format", "jsonl",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace")
    sampler = PeakSampler(proc.pid, gpu=(a.ngl > 0))
    sampler.start()
    try:
        out, _ = proc.communicate(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise RuntimeError("llama-batched-bench 超时")
    finally:
        sampler.stop()
    if proc.returncode != 0:
        raise RuntimeError("llama-batched-bench 退出码 " + str(proc.returncode))
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and '"pl"' in line:
            # CPU 下没有显存，取进程 RSS
            peak = sampler.gpu_peak if a.ngl > 0 else sampler.rss_peak_mb
            return json.loads(line), peak
    raise RuntimeError("未找到并发结果行:\n" + out[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tag", default="batch")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--npp", type=int, default=512, help="每请求 prompt token 数")
    ap.add_argument("--ntg", type=int, default=128, help="每请求生成 token 数")
    ap.add_argument("--ctx-mode", choices=["fixed", "min"], default="fixed")
    ap.add_argument("--ctx", type=int, default=8192, help="fixed 模式下的 -c")
    ap.add_argument("--n-batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--kv-layout", choices=["unified", "split"], default="unified",
                    help="unified=所有序列共用一个 KV 池；split=每序列独立 KV buffer")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--llama-batched-bench", required=True)
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--out", default="bench/results/batching.jsonl")
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    baseline = gpu_baseline_mb() if a.ngl > 0 else 0.0
    print(f"GPU 基线显存 {baseline:.0f} MiB（峰值会扣掉这部分）", flush=True)

    for pl in [int(x) for x in a.concurrency.split(",")]:
        # min 模式：每请求需要 npp+ntg 个 KV 槽位，再留 20% 余量
        ctx = a.ctx if a.ctx_mode == "fixed" else int(pl * (a.npp + a.ntg) * 1.2)
        buffers = query_buffers(buffer_args(a, ctx), ctx)

        # 预热一次并丢弃，避免把首次 kernel 编译算进稳态
        run_once(a, ctx, pl)

        rows, peaks = [], []
        for _ in range(a.reps):
            row, peak = run_once(a, ctx, pl)
            rows.append(row)
            peaks.append(peak)

        med = {k: statistics.median([r[k] for r in rows]) for k in rows[0]}
        model_mb = buffers.get("cuda_model_mb", 0.0)
        kv_mb = buffers.get("cuda_kv_mb", 0.0)
        compute_mb = buffers.get("cuda_compute_mb", 0.0)
        peak = max(peaks) - baseline

        rec = {
            "stage": "s3_batch",
            "model": a.label,
            "tag": a.tag,
            "backend": "llama-batched-bench",
            "device": "cuda" if a.ngl > 0 else "cpu",
            "mem_kind": "gpu_vram" if a.ngl > 0 else "ram_rss",
            "ngl": a.ngl,
            "ctx_mode": a.ctx_mode,
            "ctx": ctx,
            "n_batch": a.n_batch,
            "ubatch": a.ubatch,
            "kv_type": a.kv_type,
            "kv_layout": a.kv_layout,
            "in_tokens_per_req": a.npp,
            "out_tokens_per_req": a.ntg,
            "concurrency": pl,
            "reps": a.reps,
            # 单请求视角
            "ttft_ms": round(med["t_pp"] * 1000, 2),
            "tpot_ms": round(med["t_tg"] / a.ntg * 1000, 3),
            "per_req_decode_tps": round(med["speed_tg"] / pl, 3),
            "wall_ms": round(med["t"] * 1000, 2),
            # 聚合视角
            "agg_decode_tps": round(med["speed_tg"], 3),
            "agg_prompt_tps": round(med["speed_pp"], 3),
            "agg_tps": round(med["speed"], 3),
            # 显存（KV 预分配，故 fixed 模式下不随并发增长）
            "vram_model_mb": model_mb,
            "vram_kv_mb": kv_mb,
            "vram_kv_used_tokens": med["n_kv"],
            "vram_compute_mb": compute_mb,
            "vram_peak_mb": round(peak, 1),
            "vram_residual_mb": round(peak - model_mb - kv_mb - compute_mb, 1),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
