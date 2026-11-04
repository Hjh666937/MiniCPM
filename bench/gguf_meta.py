"""S0 GGUF 元信息解析 + KV cache 显存归因。

顶点峰值显存只能告诉我们"总共占了多少"，无法说明涨的那部分是权重还是
KV cache。所以显存拆成三块：

    权重   = GGUF 文件体积（GGUF 只存权重与极小元数据，误差 < 0.1%）
    KV     = 按元信息里的层数 / KV 头数 / head_dim 解析计算
    激活   = 实测峰值 - 权重 - KV（残差项）

本模块只读 GGUF 头部元信息，不加载权重，也不依赖 llama.cpp。
"""

import struct
from pathlib import Path

GGUF_MAGIC = 0x46554747  # "GGUF"

# GGUF 元数据类型枚举 -> 单值字节数（数组类型单独处理）
_VALUE_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# 每种 KV cache 存储格式的"每元素平均字节数"（含量化块的 scale 开销）
KV_BYTES_PER_ELEM = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,   # 32 个元素 = 2 字节 scale + 32 字节 q8
    "q4_0": 18 / 32,   # 32 个元素 = 2 字节 scale + 16 字节 q4
    "q4_1": 20 / 32,
    "iq4_nl": 18 / 32,
}


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8")


def _read_value(f, vtype: int):
    """按类型读一个元信息值；数组元素递归处理。"""
    if vtype in _VALUE_FIXED_SIZE:
        size = _VALUE_FIXED_SIZE[vtype]
        raw = f.read(size)
        if vtype == 6:
            return struct.unpack("<f", raw)[0]
        if vtype == 12:
            return struct.unpack("<d", raw)[0]
        if vtype == 7:
            return bool(raw[0])
        return int.from_bytes(raw, "little", signed=vtype in (1, 3, 5, 11))
    if vtype == 8:
        return _read_string(f)
    if vtype == 9:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"未知 GGUF 元信息类型: {vtype}")


def read_metadata(path) -> dict:
    """读取 GGUF 的元信息键值对（不读张量数据）。"""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        if magic != GGUF_MAGIC:
            raise ValueError(f"不是 GGUF 文件: {path}")
        if version < 2:
            raise ValueError(f"GGUF v{version} 布局已废弃，请使用 v2/v3 权重")
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
        meta = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = _read_value(f, vtype)
    meta["_gguf_version"] = version
    meta["_tensor_count"] = tensor_count
    return meta


def arch_info(path) -> dict:
    """抽取计算 KV cache 所需的架构参数。

    head_count_kv 可能是逐层数组（混合注意力架构，部分层 KV 头数不同），
    这种情况下按层求和，不能用"层数 × 单一头数"。
    """
    meta = read_metadata(path)
    arch = meta.get("general.architecture")
    if not arch:
        raise ValueError(f"缺少 general.architecture: {path}")

    n_layers = meta.get(f"{arch}.block_count")
    n_head = meta.get(f"{arch}.attention.head_count")
    n_kv = meta.get(f"{arch}.attention.head_count_kv", n_head)
    key_length = meta.get(f"{arch}.attention.key_length")
    emb = meta.get(f"{arch}.embedding_length")

    if key_length:
        head_dim = int(key_length)
    elif emb and n_head:
        head_dim = int(emb) // int(n_head)
    else:
        raise ValueError(f"无法推导 head_dim，请检查 {arch} 的元信息字段")

    if isinstance(n_kv, list):
        kv_heads_per_layer = [int(x) for x in n_kv]
    else:
        kv_heads_per_layer = [int(n_kv)] * int(n_layers)

    return {
        "arch": arch,
        "n_layers": int(n_layers),
        "n_head": int(n_head),
        "head_dim": head_dim,
        "kv_heads_per_layer": kv_heads_per_layer,
        "n_ctx_train": meta.get(f"{arch}.context_length"),
        "params": None,  # 参数规模请由文件体积或文件名的量化档位推断
    }


def weight_mb(path) -> float:
    """权重占用（MB）：GGUF 体积近似等于权重体积。"""
    return Path(path).stat().st_size / 2**20


def kv_cache_mb(info: dict, ctx: int, kv_type: str, batch: int = 1) -> float:
    """KV cache 占用（MB）= Σ_层 (2 × kv_heads × head_dim) × (ctx × batch) × 每元素字节数。"""
    bytes_per_elem = KV_BYTES_PER_ELEM.get(kv_type)
    if bytes_per_elem is None:
        raise ValueError(f"未知 KV cache 类型 {kv_type}，可选: {sorted(KV_BYTES_PER_ELEM)}")
    per_token_elems = sum(2 * h for h in info["kv_heads_per_layer"]) * info["head_dim"]
    return per_token_elems * ctx * batch * bytes_per_elem / 2**20


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        info = arch_info(p)
        print(f"{p}")
        print(f"  架构        : {info['arch']}")
        print(f"  层数        : {info['n_layers']}")
        print(f"  head 数     : {info['n_head']}  head_dim={info['head_dim']}")
        print(f"  KV 头数/层  : {info['kv_heads_per_layer']}")
        print(f"  权重体积    : {weight_mb(p):.1f} MB")
        print(f"  KV @8K,f16  : {kv_cache_mb(info, 8192, 'f16'):.1f} MB")
