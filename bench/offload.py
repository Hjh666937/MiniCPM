"""显存约束下的 GPU/CPU 分层卸载调优（不下载新模型）。

做法：用本地已有的 8B Q4（全量 GPU 约需 4.9GB），人为设定更小的显存预算，
模拟小显存设备，搜索 --ngl（ offload 到 GPU 的层数）的最优点。

  目标：最大化 decode tokens/s
  约束：实测峰值显存 <= 预算
  变量：ngl，0 表示纯 CPU，32 表示全量 GPU

注意：预算是人为设定的，用于模拟小显存设备，不是本机真实硬件限制。
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_collect(a, tier, ngl):
    cmd = [
        sys.executable, "bench/collect.py",
        "--model", a.model, "--label", a.label,
        "--tag", f"offload_{tier}",
        "--device", "cpu" if ngl == 0 else "gpu",
        "--ngl", str(ngl), "--tier", tier,
        "--reps", str(a.reps),
        "--llama-bench", a.llama_bench, "--llama-cli", a.llama_cli,
        "--out", a.rawdir,  # 注意：collect.py 的 --out 是目录，文件名由它自己决定
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=a.timeout)
    # 直接解析采集器打印的 JSON，避免再去读它写的文件
    start, end = proc.stdout.find("{"), proc.stdout.rfind("}")
    if start < 0 or end <= start:
        raise RuntimeError(f"ngl={ngl} tier={tier} 无 JSON 输出:\n"
                           f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    rec = json.loads(proc.stdout[start:end + 1])
    rec["ngl"] = ngl
    rec["tier"] = tier
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--layers", type=int, default=32, help="模型总层数")
    ap.add_argument("--ngl-list", default="0,4,8,12,16,20,24,28,32")
    ap.add_argument("--tiers", default="short,long")
    ap.add_argument("--budgets", default="3000,2000", help="人为显存预算 MiB")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--out", default="bench/results/offload_runs.jsonl")
    ap.add_argument("--rawdir", default="bench/results/offload_raw",
                    help="collect.py 原始输出目录（其 --out 为目录）")
    a = ap.parse_args()

    records = []
    for tier in a.tiers.split(","):
        for ngl in [int(x) for x in a.ngl_list.split(",")]:
            t0 = time.time()
            rec = run_collect(a, tier, ngl)
            rec["elapsed_s"] = round(time.time() - t0, 1)
            records.append(rec)
            kind = "ram_rss" if ngl == 0 else "gpu_vram"
            print(f"[{tier} ngl={ngl:>2}] decode={rec['decode_tps']} t/s "
                  f"ttft={rec['ttft_ms']}ms peak={rec['vram_peak_mb']}MiB "
                  f"({kind}) 用时{rec['elapsed_s']}s", flush=True)

    budgets = [int(x) for x in a.budgets.split(",")]
    summary = {"stage": "s6_offload_summary", "model": a.label,
               "note": "预算为人为设定，模拟小显存设备", "tiers": {}}
    for tier in a.tiers.split(","):
        rows = [r for r in records if r["tier"] == tier]
        entry = {"points": [
            {"ngl": r["ngl"], "decode_tps": r["decode_tps"],
             "ttft_ms": r["ttft_ms"], "peak_mb": r["vram_peak_mb"]}
            for r in rows
        ], "budgets": {}}
        for b in budgets:
            feasible = [r for r in rows if r["vram_peak_mb"] <= b]
            if feasible:
                best = max(feasible, key=lambda r: r["decode_tps"])
                entry["budgets"][str(b)] = {
                    "best_ngl": best["ngl"], "decode_tps": best["decode_tps"],
                    "ttft_ms": best["ttft_ms"], "peak_mb": best["vram_peak_mb"],
                    "feasible_ngl": [r["ngl"] for r in feasible],
                }
            else:
                entry["budgets"][str(b)] = {"best_ngl": None, "feasible_ngl": []}
        summary["tiers"][tier] = entry

    sp = Path(a.out).with_name("offload_summary.json")
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
