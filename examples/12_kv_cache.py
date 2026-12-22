"""第 12 章的手算：有无 KV Cache 时要算多少行，两种做法的输出是否相同，
Qwen3.5-0.8B 每个 token 的 KV 与每条请求的状态各占多少字节，一份显存预算怎样换算成容量。

公式照抄 SGLang v1.0.0：
- python/sglang/srt/model_executor/pool_configurator.py 的 _compute_cell_size 与
  DefaultPoolConfigurator.calculate_pool_sizes；
- python/sglang/srt/configs/mamba_utils.py 的 mamba_cache_per_req；
- python/sglang/srt/mem_cache/kv_cache_configurator.py 的 _profile_available_bytes、
  _handle_max_mamba_cache 与 resolve_max_num_reqs（单卡、不开推测解码）。
小模型的权重和显存预算都是演示用的，不是真实服务的测量值。只用 Python 标准库。
"""
import argparse
import math
import random

GIB = 1 << 30
# Qwen3.5-0.8B，单卡。
FULL_LAYERS, KV_HEADS, HEAD_DIM = 6, 2, 256
LINEAR_LAYERS, CONV_STATE, SSM_STATE = 18, 6144 * 3, 16 * 128 * 128
BF16, FP8, FP32 = 2, 1, 4


def rows_without_cache(prompt, output):
    return sum(prompt + i for i in range(output))


def rows_with_cache(prompt, output):
    return prompt + output - 1


class ToyModel:
    """两层单头因果注意力加残差，宽度 4，权重随机但固定。"""

    def __init__(self, dim=4, layers=2, vocab=8):
        rng = random.Random(0)
        mat = lambda r, c: [[rng.uniform(-1, 1) for _ in range(c)] for _ in range(r)]
        self.dim, self.embed = dim, mat(vocab, dim)
        self.layers = [{k: mat(dim, dim) for k in "qkv"} for _ in range(layers)]

    def forward(self, ids, cache=None):
        """处理 ids；cache 里是更早的 token 在每一层的 K、V，会被就地追加。"""
        cache = cache if cache is not None else [{"k": [], "v": []} for _ in self.layers]
        mul = lambda m, x: [sum(a * b for a, b in zip(row, x)) for row in m]
        hidden = [self.embed[i][:] for i in ids]
        for layer, kv in zip(self.layers, cache):
            start = len(kv["k"])
            kv["k"] += [mul(layer["k"], x) for x in hidden]
            kv["v"] += [mul(layer["v"], x) for x in hidden]
            out = []
            for i, x in enumerate(hidden):
                q, end = mul(layer["q"], x), start + i + 1  # 因果：只看自己和前面
                s = [sum(a * b for a, b in zip(q, k)) / math.sqrt(self.dim) for k in kv["k"][:end]]
                m = max(s)
                w = [math.exp(a - m) for a in s]
                out.append([x[d] + sum(a * v[d] for a, v in zip(w, kv["v"])) / sum(w)
                            for d in range(self.dim)])
            hidden = out
        return hidden, cache


def kv_bytes_per_token(elem=BF16):
    return KV_HEADS * (HEAD_DIM + HEAD_DIM) * FULL_LAYERS * elem


def state_bytes_per_slot():
    return (CONV_STATE * BF16 + SSM_STATE * FP32) * LINEAR_LAYERS


def plan(rest_bytes, ratio=0.9, slots_per_req=5, page_size=1):
    """rest_bytes 是减去权重和运行余量之后剩下的预算。"""
    per = state_bytes_per_slot()
    slots = int((rest_bytes * ratio / (1 + ratio) - per) // per)
    kv_budget = rest_bytes - (slots + 1) * per
    tokens = int(kv_budget // kv_bytes_per_token()) // page_size * page_size
    return {"状态槽位": slots, "状态池字节": (slots + 1) * per, "KV 池 token 数": tokens,
            "状态池允许的并发": slots // slots_per_req}


def report():
    print("prompt 1000、输出 500 时送进模型的行数：")
    print(f"  全部重算 {rows_without_cache(1000, 500):,}，使用 KV Cache {rows_with_cache(1000, 500):,}")
    kv, st = kv_bytes_per_token(), state_bytes_per_slot()
    print(f"每个 token 的 KV：bf16 {kv:,} 字节，fp8 {kv_bytes_per_token(FP8):,} 字节")
    print(f"每个状态槽位：{st:,} 字节（{st / (1 << 20):.2f} MiB），相当于 {st / kv:.0f} 个 token 的 KV")
    print(f"8192 个 token 的 KV：{8192 * kv / (1 << 20):.0f} MiB")
    print("预算 10 GiB：")
    for k, v in plan(10 * GIB).items():
        print(f"  {k} {v:,}")
    print("  同样预算、比例 0.25：", plan(10 * GIB, ratio=0.25))


def self_test():
    assert rows_without_cache(1000, 500) == 624_750 and rows_with_cache(1000, 500) == 1_499
    model, ids = ToyModel(), [1, 2, 3, 4, 5, 6, 7]
    full, _ = model.forward(ids)
    part, cache = model.forward(ids[:4])          # 预填充 4 个 token
    for t in ids[4:]:                             # 之后每次只送 1 个
        row, cache = model.forward([t], cache)
        part += row
    assert all(abs(a - b) < 1e-12 for x, y in zip(full, part) for a, b in zip(x, y))
    # 换掉后面的 token，前面各行不变。
    other, _ = model.forward(ids[:4] + [0, 0, 0])
    assert other[:4] == full[:4] and other[4:] != full[4:]
    assert kv_bytes_per_token() == 12_288 and kv_bytes_per_token(FP8) == 6_144
    assert state_bytes_per_slot() == 19_537_920
    p = plan(10 * GIB)
    assert (p["状态槽位"], p["KV 池 token 数"], p["状态池允许的并发"]) == (259, 460_413, 51), p
    print("OK: row counts, cached vs full forward, KV and state bytes, pool plan checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
