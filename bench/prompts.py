"""S0 固定评测输入集。

所有实验配置必须使用同一份 prompt 文本，否则"每秒输出多少字"和
"首 token 要多等多久"都失去可比性。prompt 第一次生成后落盘到
bench/prompts/，后续运行直接复用已存在的文件，保证跨配置、跨后端一致。

三档输入长度按目标 token 数定义：short=128 / mid=1024 / long=8192。
实际 token 数由推理引擎回报为准（不同词表切分不同），采集器会把
真实的 prompt token 数写进结果 JSON，所以这里的 char 估算只用于铺量。
"""

from pathlib import Path

# 目标 prompt token 数（不是字符数）
TIERS = {"short": 128, "mid": 1024, "long": 8192}

# 粗估：中英混排语料约 2 字符 ≈ 1 token。仅用于按字符数铺满语料，
# 真实 token 数以引擎回报的 prompt_tokens 为准。
CHARS_PER_TOKEN_EST = 2.0

# 固定语料：中英混排 + 代码片段，保持语义中性、可无限重复而不产生
# 明显重复惩罚。长度约 600 字符。
PASSAGE = (
    "端侧大模型的部署受限于内存带宽与可用显存，而非算力峰值。"
    "在手机上，模型权重通常被量化到四比特以压缩体积，"
    "推理时仍需按顺序读出全部权重，因此解码速度主要由内存带宽决定。"
    "KV cache 随上下文长度线性增长，是长文本场景下的主要显存开销来源。"
    "推测解码通过草稿模型并行预测多个候选 token，再交给目标模型校验，"
    "在显存允许时可以换来更低的单 token 延迟。"
    "批处理把多个请求拼成一个矩阵乘法，提高算术强度，"
    "但会让每个请求的首 token 等待时间变长。"
    "量化、KV cache 策略与批调度三者之间存在明确的取舍关系，"
    "任何一项优化都不是无条件收益。"
    "Edge deployment of large language models is limited by memory "
    "bandwidth rather than peak compute. Quantizing weights to four bits "
    "shrinks the footprint, while decoding still streams every weight "
    "once per token, so throughput tracks bandwidth. "
    "The key-value cache grows linearly with context length and dominates "
    "memory in long-context workloads. Speculative decoding trades extra "
    "memory for lower per-token latency. Batching raises arithmetic "
    "intensity and aggregate throughput but increases time to first token "
    "for each individual request. "
    "以下是一段示例代码：\n"
    "def attention(q, k, v, mask=None):\n"
    "    scale = q.shape[-1] ** -0.5\n"
    "    logits = q @ k.transpose(-2, -1) * scale\n"
    "    if mask is not None:\n"
    "        logits = logits.masked_fill(mask == 0, float('-inf'))\n"
    "    return logits.softmax(dim=-1) @ v\n"
)

# 末尾固定任务指令：所有档位、所有模型都问同一个问题，输出长度由解码
# 上限（采集器的 --max-tokens）统一控制，而不是靠 EOS 自然结束。
QUESTION = "\n\n请用一句话概括上述内容的核心结论，不要再重复原文。"


def build_prompt(target_tokens: int) -> str:
    """按目标 token 数铺满固定语料，并在末尾追加统一问题。"""
    target_chars = max(1, int(target_tokens * CHARS_PER_TOKEN_EST))
    repeat = max(1, target_chars // len(PASSAGE) + 1)
    context = (PASSAGE * repeat)[:target_chars].rstrip()
    return context + QUESTION


def ensure_prompts(prompt_dir: Path) -> dict:
    """确保三档 prompt 文件存在，返回 {档位名: 路径}。"""
    prompt_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, tokens in TIERS.items():
        path = prompt_dir / f"{name}.txt"
        if not path.exists():
            path.write_text(build_prompt(tokens), encoding="utf-8")
        paths[name] = path
    return paths


if __name__ == "__main__":
    out = ensure_prompts(Path(__file__).parent / "prompts")
    for name, path in out.items():
        text = path.read_text(encoding="utf-8")
        print(f"{name:6s} {TIERS[name]:>5d} tokens(目标)  {len(text):>6d} chars  {path}")
