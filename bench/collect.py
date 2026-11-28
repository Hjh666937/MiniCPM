"""S0 统一采集器：一次运行 = 一条 JSON 记录。

测量引擎用官方 llama-bench（`-o json` 输出精确的 avg_ns / avg_ts），
而不是外部秒表或 llama-cli 的交互输出——后者在 0.8.0 之后只打印
`[ Prompt: x t/s | Generation: y t/s ]` 这种丢失毫秒数的摘要。

采集内容严格按 S0 定义的三类指标：

    显存   权重（GGUF 体积） + KV cache（解析计算） + 激活/缓冲（实测残差）
    延迟   TTFT（prompt 处理耗时） + TPOT（每 token 解码耗时）
    吞吐   decode tokens/s，以及按中文换算的 字/秒（估算，见 CHARS_PER_TOKEN）

注意 llama-bench 用固定长度的合成 token，而不是 bench/prompts 里的真实文本：
合成 token 不影响矩阵乘耗时，但换来可精确复现的输入长度。真实文本
（bench/prompts/*.txt）留给后续 llama-server 并发测（S3）和体验校验使用。

用法示例（短输入 + f16 KV，GPU 全 offload）:

    python bench/collect.py --model ../models/MiniCPM5-2B-Q4_K_M.gguf \
        --label MiniCPM5-2B-Q4_K_M --tag quant --tier short \
        --kv-type f16 --ngl 99 --reps 3
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_meta import arch_info, kv_cache_mb, weight_mb  # noqa: E402
from prompts import TIERS, ensure_prompts  # noqa: E402

# 报告口径：中文约 1 token ≈ 1.5 字。只用于给"每秒多少字"一个人性化参考值，
# 真正的吞吐指标是 decode_tps（tokens/s），两者都会写进 JSON。
CHARS_PER_TOKEN = 1.5


class PeakSampler(threading.Thread):
    """后台轮询：GPU 显存占用（nvidia-smi）与进程常驻内存（psutil）。"""

    def __init__(self, pid: int, gpu: bool, interval: float = 0.1):
        super().__init__(daemon=True)
        self.pid = pid
        self.gpu = gpu
        self.interval = interval
        self.gpu_peak = 0.0
        self.rss_peak_mb = 0.0
        self._stop = threading.Event()

    @staticmethod
    def _gpu_used_mb() -> float:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            values = [float(x) for x in out.stdout.split() if x.strip().replace(".", "").isdigit()]
            return max(values) if values else 0.0
        except Exception:
            return 0.0

    def run(self):
        proc = psutil.Process(self.pid)
        while not self._stop.is_set():
            if self.gpu:
                self.gpu_peak = max(self.gpu_peak, self._gpu_used_mb())
            try:
                rss = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    rss += child.memory_info().rss
                self.rss_peak_mb = max(self.rss_peak_mb, rss / 2**20)
            except psutil.Error:
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=2)


def gpu_baseline_mb(samples: int = 3) -> float:
    """运行前的 GPU 显存基线（浏览器等其他进程的占用要先扣掉）。"""
    values = []
    for _ in range(samples):
        v = PeakSampler._gpu_used_mb()
        if v:
            values.append(v)
        time.sleep(0.2)
    return statistics.median(values) if values else 0.0


def build_command(args, n_prompt: int) -> list:
    cmd = [args.llama_bench, "-m", str(args.model),
           "-p", str(n_prompt), "-n", str(args.max_tokens),
           "-r", str(args.reps), "-o", "json",
           "-ngl", str(0 if args.device == "cpu" else args.ngl)]
    if args.kv_type:
        cmd += ["-ctk", args.kv_type]
    if args.kv_type_v or args.kv_type:
        cmd += ["-ctv", args.kv_type_v or args.kv_type]
    if args.depth:
        cmd += ["-d", str(args.depth)]
    if args.batch:
        cmd += ["-b", str(args.batch)]
    if args.ubatch:
        cmd += ["-ub", str(args.ubatch)]
    if args.flash_attn:
        cmd += ["-fa", "1"]
    if args.extra:
        cmd += args.extra.split()
    return cmd


_RE_BUFFER = re.compile(r"CUDA0 (?:(model|KV|compute) buffer size)\s*=\s*([\d.]+) MiB")


def parse_buffers(stdout: str) -> dict:
    """解析 llama.cpp 自身报告的 CUDA0 显存 buffer（权威归因，优于 GGUF 体积）。"""
    keys = {"model": "cuda_model_mb", "KV": "cuda_kv_mb", "compute": "cuda_compute_mb"}
    vals = {}
    for kind, num in _RE_BUFFER.findall(stdout):
        key = keys[kind]
        vals[key] = max(vals.get(key, 0.0), float(num))
    return vals


def parse_bench_json(stdout: str) -> dict:
    """从 llama-bench 的 JSON 输出中取出 pp / tg 两条结果。

    -v 会在 JSON 前后插入日志行，所以从最后一个行首 '[' 开始解析。
    """
    start = -1
    for match in re.finditer(r"(?m)^\[", stdout):
        start = match.start()
    if start < 0:
        return {}
    try:
        entries = json.loads(stdout[start:])
    except json.JSONDecodeError:
        return {}
    if not isinstance(entries, list):
        return {}

    parsed = {}
    for e in entries:
        if not isinstance(e, dict):
            continue
        n_prompt = int(e.get("n_prompt") or 0)
        n_gen = int(e.get("n_gen") or 0)
        item = {
            "n_prompt": n_prompt, "n_gen": n_gen,
            "avg_ns": e.get("avg_ns"), "avg_ts": e.get("avg_ts"),
            "stddev_ts": e.get("stddev_ts"),
        }
        if n_gen == 0 and n_prompt > 0:
            parsed["prefill"] = item
        elif n_prompt == 0 and n_gen > 0:
            parsed["decode"] = item
    return parsed


def query_buffers(args, ctx: int) -> dict:
    """单独用 llama-cli -v 加载一次模型，取 llama.cpp 报告的 buffer 大小。

    llama-bench 的 -v 会把日志插进 JSON 输出里，导致解析失败，所以分开跑。
    这一步只加载 + 生成 1 token，代价是一次模型加载。
    """
    if not args.llama_cli:
        return {}
    cmd = [args.llama_cli, "-m", str(args.model), "-p", "hi", "-n", "1",
           "-st", "-v", "-c", str(ctx),
           "-ngl", str(0 if args.device == "cpu" else args.ngl)]
    if args.kv_type:
        cmd += ["-ctk", args.kv_type, "-ctv", args.kv_type_v or args.kv_type]
    if args.flash_attn:
        cmd += ["-fa", "1"]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=args.timeout).stdout
    except Exception:
        return {}
    return parse_buffers(out)


def run_once(cmd: list, args) -> dict:
    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            startupinfo=startupinfo)
    sampler = PeakSampler(proc.pid, gpu=(args.device != "cpu"))
    sampler.start()
    try:
        out, _ = proc.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    finally:
        sampler.stop()

    result = parse_bench_json(out)
    result.update(parse_buffers(out))
    result["exit_code"] = proc.returncode
    result["gpu_peak_mb"] = sampler.gpu_peak
    result["rss_peak_mb"] = sampler.rss_peak_mb
    if "decode" not in result:
        result["stdout_tail"] = out[-800:] if out else ""
    return result


def derive_metrics(run: dict, args, info: dict, baseline_gpu: float, n_prompt: int) -> dict:
    prefill = run.get("prefill") or {}
    decode = run.get("decode") or {}

    prompt_tokens = prefill.get("n_prompt") or n_prompt
    gen_tokens = decode.get("n_gen") or args.max_tokens
    prefill_tps = prefill.get("avg_ts")
    decode_tps = decode.get("avg_ts")

    ttft_ms = prompt_tokens / prefill_tps * 1000 if prefill_tps else None
    tpot_ms = 1000 / decode_tps if decode_tps else None
    total_ms = (ttft_ms or 0) + (tpot_ms or 0) * args.max_tokens

    peak_mb = (run["gpu_peak_mb"] - baseline_gpu) if args.device != "cpu" else run["rss_peak_mb"]
    ctx_for_kv = args.ctx or (n_prompt + args.max_tokens)
    kv_formula = kv_cache_mb(info, ctx_for_kv, args.kv_type or "f16", batch=1)
    gguf_mb = weight_mb(args.model)

    # 优先用 llama.cpp 自己报告的 buffer：GGUF 体积会高估显存（部分张量留 host）
    model_mb = run.get("cuda_model_mb") or gguf_mb
    kv_mb = run.get("cuda_kv_mb") or kv_formula
    compute_mb = run.get("cuda_compute_mb") or 0.0

    return {
        # CPU 模式下没有显存，peak 取的是进程 RSS，下面 vram_* 字段此时应读作内存
        "mem_kind": "ram_rss" if args.device == "cpu" else "gpu_vram",
        "ttft_ms": round(ttft_ms, 2) if ttft_ms else None,
        "tpot_ms": round(tpot_ms, 3) if tpot_ms else None,
        "total_ms_est": round(total_ms, 1),
        "prefill_tps": round(prefill_tps, 1) if prefill_tps else None,
        "decode_tps": round(decode_tps, 2) if decode_tps else None,
        "chars_per_sec_est": round(decode_tps * CHARS_PER_TOKEN, 1) if decode_tps else None,
        "in_tokens": prompt_tokens,
        "out_tokens": gen_tokens,
        "kv_ctx": ctx_for_kv,
        "gguf_weights_mb": round(gguf_mb, 1),
        "vram_model_mb": round(model_mb, 1),
        "vram_kv_mb": round(kv_mb, 1),
        "vram_kv_formula_mb": round(kv_formula, 1),
        "vram_compute_mb": round(compute_mb, 1),
        "vram_peak_mb": round(peak_mb, 1),
        "vram_residual_mb": round(peak_mb - model_mb - kv_mb - compute_mb, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="S0 采集器：单配置 -> 单条 JSON 记录")
    p.add_argument("--model", required=True, help="GGUF 权重路径")
    p.add_argument("--label", default=None, help="配置名，如 MiniCPM5-2B-Q4_K_M")
    p.add_argument("--tag", default="s0", help="所属实验轴: quant / kv / batch / s0")
    p.add_argument("--tier", default="short", choices=list(TIERS),
                   help="输入长度档位，决定 llama-bench 的 -p")
    p.add_argument("--n-prompt", type=int, default=None, help="直接指定输入 token 数，覆盖 --tier")
    p.add_argument("--max-tokens", type=int, default=256, help="输出 token 数 -n")
    p.add_argument("--ctx", type=int, default=None, help="KV 归因用的上下文长度，默认 in+out")
    p.add_argument("--depth", type=int, default=None, help="llama-bench -d：把 KV 预填到指定深度")
    p.add_argument("--kv-type", default="f16", help="KV cache 类型: f16/q8_0/q4_0/f32")
    p.add_argument("--kv-type-v", default=None, help="V cache 类型，默认与 --kv-type 相同")
    p.add_argument("--ngl", type=int, default=99, help="offload 到 GPU 的层数")
    p.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--batch", type=int, default=None, help="-b 逻辑批大小")
    p.add_argument("--ubatch", type=int, default=None, help="-ub 物理批大小")
    p.add_argument("--flash-attn", action="store_true", help="开启 -fa 1")
    p.add_argument("--llama-bench", default="llama-bench")
    p.add_argument("--llama-cli", default="llama-cli",
                   help="用于探测 buffer 大小；设为空字符串则跳过")
    p.add_argument("--reps", type=int, default=3, help="每项测试重复次数（llama-bench -r）")
    p.add_argument("--timeout", type=int, default=900, help="单次运行超时（秒）")
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    p.add_argument("--extra", default=None, help="追加给 llama-bench 的参数")
    p.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = p.parse_args()

    ensure_prompts(Path(__file__).parent / "prompts")  # 保证真实文本输入集也已就绪
    n_prompt = args.n_prompt or TIERS[args.tier]

    if not Path(args.model).exists():
        print(f"[错误] 找不到权重文件: {args.model}", file=sys.stderr)
        return 2

    info = arch_info(args.model)
    label = args.label or Path(args.model).stem
    baseline = 0.0 if args.device == "cpu" else gpu_baseline_mb()
    cmd = build_command(args, n_prompt)

    if args.dry_run:
        print(" ".join(cmd))
        print(f"权重={weight_mb(args.model):.1f}MB  "
              f"KV({args.kv_type})={kv_cache_mb(info, args.ctx or (n_prompt + args.max_tokens), args.kv_type):.1f}MB")
        return 0

    run = run_once(cmd, args)
    if "decode" not in run:
        print("[错误] 未解析到 llama-bench 结果，原始输出：", file=sys.stderr)
        print(run.get("stdout_tail", ""), file=sys.stderr)
        return 1
    ctx_probe = args.ctx or (n_prompt + args.max_tokens)
    run.update(query_buffers(args, ctx_probe))

    record = {
        "label": label, "tag": args.tag,
        "model": str(Path(args.model)), "arch": info["arch"],
        "n_layers": info["n_layers"], "device": args.device,
        "kv_type": args.kv_type, "depth": args.depth,
        "batch": args.batch, "ubatch": args.ubatch, "flash_attn": args.flash_attn,
        "ngl": 0 if args.device == "cpu" else args.ngl,
        "prompt_tier": args.tier,
        "startup_gpu_baseline_mb": round(baseline, 1),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(cmd),
        "raw": {k: {kk: vv for kk, vv in v.items()} for k, v in run.items()
                if isinstance(v, dict)},
    }
    record.update(derive_metrics(run, args, info, baseline, n_prompt))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"s0_{args.device}.jsonl"
    with out_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    keys = ("ttft_ms", "tpot_ms", "decode_tps", "chars_per_sec_est",
            "vram_model_mb", "vram_kv_mb", "vram_compute_mb", "vram_peak_mb",
            "vram_residual_mb")
    print(json.dumps({k: record[k] for k in keys}, ensure_ascii=False, indent=2))
    print(f"-> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
