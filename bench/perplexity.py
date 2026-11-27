"""S1 精度采集：量化到底损失多少。

吞吐/显存由 collect.py 负责，本脚本只回答"掉点"：同一份语料、同一 chunk
长度、同一 KV 设置下，不同量化档的困惑度差异。PPL 只在不同量化档之间
同口径比较才有意义，绝对值随语料变化，不要单独引用。

llama-perplexity 直接从 GGUF 算，不需要装 torch/transformers。

用法:

    python bench/perplexity.py --model ../models/MiniCPM5-2B-Q4_K_M.gguf \
        --label MiniCPM5-2B-Q4_K_M --corpus ../data/wikitext-2/test-raw.txt \
        --chunks 32 --ctx 512 --kv-type f16 --ngl 99
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import PeakSampler, gpu_baseline_mb, parse_buffers  # noqa: E402
from gguf_meta import arch_info, kv_cache_mb, weight_mb  # noqa: E402

_RE_FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)")


def run_perplexity(cmd: list, timeout: int, gpu: bool) -> dict:
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            startupinfo=startupinfo)
    sampler = PeakSampler(proc.pid, gpu=gpu)
    sampler.start()
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    finally:
        sampler.stop()

    m = _RE_FINAL.search(out)
    bufs = parse_buffers(out)
    return {
        "ppl": float(m.group(1)) if m else None,
        "ppl_std": float(m.group(2)) if m else None,
        "exit_code": proc.returncode,
        "gpu_peak_mb": sampler.gpu_peak,
        "rss_peak_mb": sampler.rss_peak_mb,
        "cuda_model_mb": bufs.get("cuda_model_mb"),
        "cuda_kv_mb": bufs.get("cuda_kv_mb"),
        "cuda_compute_mb": bufs.get("cuda_compute_mb"),
        "stdout_tail": "" if m else (out[-800:] if out else ""),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="S1 精度采集：量化档 -> PPL")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--corpus", required=True, help="纯文本测试语料（如 wikitext-2 test-raw.txt）")
    p.add_argument("--chunks", type=int, default=32, help="最多处理多少 chunk（控制耗时）")
    p.add_argument("--ctx", type=int, default=512, help="每 chunk 的上下文长度，必须跨档一致")
    p.add_argument("--kv-type", default="f16")
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--llama-perplexity", default="llama-perplexity")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    for path in (args.model, args.corpus):
        if not Path(path).exists():
            print(f"[错误] 找不到文件: {path}", file=sys.stderr)
            return 2

    cmd = [args.llama_perplexity, "-m", str(args.model), "-f", str(args.corpus),
           "-c", str(args.ctx), "--chunks", str(args.chunks),
           "-ngl", str(0 if args.device == "cpu" else args.ngl),
           "-ctk", args.kv_type, "-ctv", args.kv_type]
    if args.dry_run:
        print(" ".join(cmd))
        return 0

    baseline = 0.0 if args.device == "cpu" else gpu_baseline_mb()
    run = run_perplexity(cmd, args.timeout, gpu=(args.device != "cpu"))
    if run["ppl"] is None:
        print("[错误] 未解析到 PPL，原始输出：", file=sys.stderr)
        print(run["stdout_tail"], file=sys.stderr)
        return 1

    info = arch_info(args.model)
    w_mb = weight_mb(args.model)
    kv_formula = kv_cache_mb(info, args.ctx, args.kv_type)
    peak = (run["gpu_peak_mb"] - baseline) if args.device != "cpu" else run["rss_peak_mb"]
    model_mb = run.get("cuda_model_mb") or w_mb
    kv_mb = run.get("cuda_kv_mb") or kv_formula
    compute_mb = run.get("cuda_compute_mb") or 0.0

    record = {
        "label": args.label or Path(args.model).stem,
        "model": str(Path(args.model)),
        "arch": info["arch"],
        "corpus": str(Path(args.corpus)),
        "chunks": args.chunks,
        "ctx": args.ctx,
        "kv_type": args.kv_type,
        "ppl": run["ppl"],
        "ppl_std": run["ppl_std"],
        "gguf_weights_mb": round(w_mb, 1),
        "vram_model_mb": round(model_mb, 1),
        "vram_kv_mb": round(kv_mb, 1),
        "vram_kv_formula_mb": round(kv_formula, 1),
        "vram_compute_mb": round(compute_mb, 1),
        "vram_peak_mb": round(peak, 1),
        "vram_residual_mb": round(peak - model_mb - kv_mb - compute_mb, 1),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(cmd),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "s1_ppl.jsonl"
    with out_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"PPL = {run['ppl']:.4f} +/- {run['ppl_std']:.4f}   "
          f"({record['label']}, {args.chunks} chunks, ctx={args.ctx})")
    print(f"-> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
