"""第 21 章的推演：同一批请求的两种位置表、分段注意力的合并、分段数，以及 MLA 的吸收。

规则取自 SGLang v1.0.0：
- python/sglang/kernels/ops/attention/kv_indices.py 的 create_flashinfer_kv_indices_triton；
- python/sglang/kernels/ops/attention/trtllm_mha_page_table.py 的 create_trtllm_mha_kv_indices_triton；
- python/sglang/kernels/ops/attention/merge_state.py 的 merge_state_kernel；
- python/sglang/kernels/ops/attention/metadata.py 的 get_num_kv_splits_triton。
槽位沿用第 14 章的两个池子，只让请求 A 再解码一步。只用 Python 标准库，不需要显卡。
"""
import argparse
import math
import random

# 第 14 章结束时的槽位，A 再解码一步：页大小 1 取空闲列表头的 6，页大小 4 用掉第 2 页的 10
POOLS = {
    1: {"A": [1, 2, 3, 4, 5, 9, 6], "C": [11, 12, 13, 14, 15, 16]},
    4: {"A": [4, 5, 6, 7, 8, 9, 10], "C": [12, 13, 14, 15, 16, 17]},
}


def csr(rows):
    """槽位首尾相接，另记每条请求从哪里开始。"""
    indptr, indices = [0], []
    for row in rows:
        indices += row
        indptr.append(len(indices))
    return indptr, indices


def page_table(rows, page_size):
    """每条请求一行，每页只读页首那个 token 的槽位，除以页大小得到页号。"""
    table = [[row[i] // page_size for i in range(0, len(row), page_size)] for row in rows]
    return table, [len(row) for row in rows]


def slots_from_pages(table, lens, page_size):
    """内核读取时的换算：第 i 个 token 在第 i // 页大小 页的第 i % 页大小 行。"""
    return [[row[i // page_size] * page_size + i % page_size for i in range(n)]
            for row, n in zip(table, lens)]


def attend(scores, values):
    """一段键值上的注意力，返回 (加权和, log(sum(exp(分数))))。"""
    top = max(scores)
    total = sum(math.exp(s - top) for s in scores)
    out = sum(math.exp(s - top) * v for s, v in zip(scores, values)) / total
    return out, top + math.log(total)


def merge_state(a, b):
    (oa, sa), (ob, sb) = a, b
    top = max(sa, sb)
    wa, wb = math.exp(sa - top), math.exp(sb - top)
    return (oa * wa + ob * wb) / (wa + wb), top + math.log(wa + wb)


def cdiv(a, b):
    return -(-a // b)


def num_kv_splits(seq_lens, cores, heads=8, kv_heads=2, max_splits=8):
    longest, shortest = max(seq_lens), min(seq_lens)
    if longest * 8 < shortest * 10:
        shortest = longest
    chunk_1 = cdiv(longest, min(cdiv(longest, shortest), max_splits))
    ext_cores = int(cores * max(math.log2(longest / 64), 1.0))
    group = heads // kv_heads
    tiles = heads if group == 1 else cdiv(heads, min(16, group))
    chunk_2 = cdiv(longest, min(cdiv(ext_cores, len(seq_lens) * tiles), max_splits))
    return [max(cdiv(n, chunk_1), cdiv(n, chunk_2)) for n in seq_lens]


def split_ranges(length, splits, block=32):
    size = cdiv(cdiv(length, splits), block) * block
    return [(i * size, min((i + 1) * size, length)) for i in range(splits) if i * size < length]


def mla_check(seed=0, heads=4, latent=6, nope=3, tokens=5):
    """展开成每个头的 K、V 再算，与把矩阵乘到查询和输出上，结果的最大差。"""
    rng = random.Random(seed)
    mat = lambda r, c: [[rng.uniform(-1, 1) for _ in range(c)] for _ in range(r)]
    dot = lambda x, y: sum(a * b for a, b in zip(x, y))
    c = mat(tokens, latent)
    worst = 0.0
    for _ in range(heads):
        w_k, w_v, q = mat(nope, latent), mat(nope, latent), mat(1, nope)[0]
        k = [[dot(row, ci) for row in w_k] for ci in c]
        v = [[dot(row, ci) for row in w_v] for ci in c]
        plain = [attend([dot(q, ki) for ki in k], [vi[d] for vi in v])[0] for d in range(nope)]
        q_abs = [sum(q[i] * w_k[i][j] for i in range(nope)) for j in range(latent)]
        scores = [dot(q_abs, ci) for ci in c]
        mixed = [attend(scores, [ci[j] for ci in c])[0] for j in range(latent)]
        absorbed = [dot(row, mixed) for row in w_v]
        worst = max(worst, max(abs(a - b) for a, b in zip(plain, absorbed)))
    return worst


# Kimi-K3 的 config.json：96 个头，nope 128、rope 64、v 128，kv_lora_rank 512，24 个 MLA 层；bf16 每个数 2 字节
def kimi_k3_bytes():
    full = 96 * ((128 + 64) + 128) * 2
    latent = (512 + 64) * 2
    return full, latent


def main():
    for page_size, pool in POOLS.items():
        rows = [pool["A"], pool["C"]]
        print(f"页大小 {page_size}")
        print("  kv_indptr, kv_indices =", csr(rows))
        print("  页表, 长度 =", page_table(rows, page_size))
    prefix, new = attend([0, math.log(3)], [10, 20]), attend([math.log(4)], [40])
    print("前缀段", prefix, "新 token 段", new)
    print("合并", merge_state(prefix, new)[0])
    for name, lens in (("[4096, 512]", [4096, 512]), ("64 条 4096", [4096] * 64), ("256 条 4096", [4096] * 256)):
        print(f"100 个核，{name}：每条的段数 {sorted(set(num_kv_splits(lens, 100)), reverse=True)}")
    print("4096 个 token 分 5 段：", split_ranges(4096, 5))
    print("MLA 展开与吸收的最大差", mla_check())
    full, latent = kimi_k3_bytes()
    print(f"Kimi-K3 每 token 每层：展开 {full} 字节，压缩 {latent} 字节，{full / latent:.1f} 倍；24 层 {24 * latent} 字节")


def self_test():
    for page_size, pool in POOLS.items():
        rows = [pool["A"], pool["C"]]
        table, lens = page_table(rows, page_size)
        assert slots_from_pages(table, lens, page_size) == rows
    assert csr(list(POOLS[1].values())) == ([0, 7, 13], [1, 2, 3, 4, 5, 9, 6, 11, 12, 13, 14, 15, 16])
    assert page_table(list(POOLS[4].values()), 4) == ([[1, 2], [3, 4]], [7, 6])
    prefix, new = attend([0, math.log(3)], [10, 20]), attend([math.log(4)], [40])
    assert math.isclose(prefix[0], 17.5) and math.isclose(prefix[1], new[1])
    whole = attend([0, math.log(3), math.log(4)], [10, 20, 40])
    merged = merge_state(prefix, new)
    assert math.isclose(merged[0], 28.75) and math.isclose(merged[0], whole[0]) and math.isclose(merged[1], whole[1])
    assert num_kv_splits([4096, 512], 100) == [8, 1]
    assert num_kv_splits([4096] * 64, 100) == [5] * 64
    assert num_kv_splits([4096] * 256, 100) == [2] * 256
    assert split_ranges(4096, 5)[-1] == (3328, 4096)
    assert max(mla_check(seed) for seed in range(20)) < 1e-12
    assert kimi_k3_bytes() == (61440, 1152)
    print("21_attn_backend: ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    self_test() if parser.parse_args().self_test else main()
