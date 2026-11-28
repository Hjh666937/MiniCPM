"""S2 补完：KV cache 前缀复用（prefix reuse）实测。

此前 S2 只覆盖了 KV 位宽，没覆盖"复用"这一半，本脚本补上。

测量对象：llama-server 的槽位前缀复用。同一槽位上，若新请求与上一轮
存在公共前缀，已算过的前缀 KV 直接复用，只处理增量 token，
因此 TTFT（这里取服务端 timings.prompt_ms）应显著下降。

两组对照（关键是有控制组，否则无法排除"只是第二次变快"的假象）：
  warm 组：同一份长文档不变，每轮只换末尾提问 -> 前缀完全可复用
  cold 组：每轮在文档前插入不同的随机头 -> 前缀从第 0 个 token 就不同，
           复用必然失效，作为基线。长度与 warm 组基本相当

输出每轮的 prompt_n / prompt_ms / predicted_ms，并给出 warm 相对 cold 的加速比。
"""

import argparse
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from collect import PeakSampler  # noqa: E402

QUESTIONS = [
    "请用一句话概括这份材料的核心内容。",
    "这份材料适合什么样的读者？",
    "材料里提到了哪些需要权衡的因素？",
    "如果要把这份材料压缩成三条要点，你会怎么写？",
]


def http_post(url, payload, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(port, proc, timeout=300):
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("llama-server 启动失败，退出码 " + str(proc.returncode))
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server 等待就绪超时")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--doc", required=True, help="长文档路径，作为共享前缀")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=32,
                    help="每轮只生成少量 token，本实验关心的是 prompt 处理")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--out", default="bench/results/kv_prefix.jsonl")
    a = ap.parse_args()

    doc = Path(a.doc).read_text(encoding="utf-8").strip()
    rnd = random.Random(20261128)

    proc = subprocess.Popen(
        [a.llama_server, "-m", a.model, "-c", str(a.ctx), "-ngl", str(a.ngl),
         "-ctk", a.kv_type, "-ctv", a.kv_type, "--port", str(a.port),
         "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sampler = PeakSampler(proc.pid, gpu=(a.ngl > 0))
    sampler.start()
    url = f"http://127.0.0.1:{a.port}/completion"
    records = []
    try:
        wait_ready(a.port, proc)
        for group in ("cold", "warm"):
            for turn in range(a.turns):
                if group == "warm":
                    # 文档不动，只换问题 -> 前缀可复用
                    prompt = doc + "\n\n问题：" + QUESTIONS[turn % len(QUESTIONS)]
                else:
                    # 随机头破坏前缀匹配，长度与 warm 组相当
                    head = "材料编号 %06d，随机校验串 %s。\n\n" % (
                        rnd.randint(0, 999999),
                        " ".join(str(rnd.randint(0, 9999)) for _ in range(12)),
                    )
                    prompt = head + doc + "\n\n问题：" + QUESTIONS[turn % len(QUESTIONS)]

                resp = http_post(url, {
                    "prompt": prompt, "n_predict": a.max_tokens,
                    "temperature": 0.0, "cache_prompt": True,
                })
                t = resp.get("timings", {})
                rec = {
                    "stage": "s2_kv_prefix",
                    "model": a.label,
                    "group": group,
                    "turn": turn,
                    "ctx": a.ctx,
                    "kv_type": a.kv_type,
                    "device": "cuda" if a.ngl > 0 else "cpu",
                    "prompt_n": t.get("prompt_n"),
                    "prompt_ms": round(t.get("prompt_ms", 0.0), 2),
                    "prompt_per_second": round(t.get("prompt_per_second", 0.0), 2),
                    "predicted_n": t.get("predicted_n"),
                    "predicted_ms": round(t.get("predicted_ms", 0.0), 2),
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                records.append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        sampler.stop()
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()

    warm = [r for r in records if r["group"] == "warm"]
    cold = [r for r in records if r["group"] == "cold"]
    summary = {
        "stage": "s2_kv_prefix_summary",
        "model": a.label,
        "cold_prompt_ms_mean": round(sum(r["prompt_ms"] for r in cold) / len(cold), 2),
        "warm_first_prompt_ms": warm[0]["prompt_ms"],
        "warm_reuse_prompt_ms_mean": round(
            sum(r["prompt_ms"] for r in warm[1:]) / max(len(warm) - 1, 1), 2),
        "gpu_peak_mb": round(sampler.gpu_peak, 1),
        "rss_peak_mb": round(sampler.rss_peak_mb, 1),
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
