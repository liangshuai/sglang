"""第 32 章的手算：把一次乘法拆到两张卡上，再算张量并行之后每张卡的 KV 与通信量。

对照 SGLang v1.0.0：
- python/sglang/srt/layers/linear.py 的 ColumnParallelLinear 与 RowParallelLinear；
- python/sglang/srt/layers/vocab_parallel_embedding.py 的 get_masked_input_and_mask；
- python/sglang/srt/configs/model_config.py 的 get_num_kv_heads；
- python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py 的默认缓冲上限。
矩阵是演示用的，规格取自 Qwen3.5-0.8B。只用 Python 标准库。
"""
import argparse

UP = [[1, 0], [0, 1], [1, 1], [2, -1]]  # 2 -> 4，每行算出一个输出
DOWN = [[1, 0, 1, 2], [0, 1, 1, 1]]     # 4 -> 2
X = [1, 2]
VOCAB, HIDDEN, KV_HEADS, HEAD_DIM, FULL_LAYERS, LINEAR_LAYERS = 248320, 1024, 2, 256, 6, 18
CAP = 16 * 1024 * 1024


def matvec(m, v):
    return [sum(a * b for a, b in zip(row, v)) for row in m]


def column_parallel(m, v, size):
    n = len(m) // size
    return [matvec(m[r * n:(r + 1) * n], v) for r in range(size)]


def row_parallel(m, parts):
    n = len(parts[0])
    return [matvec([row[r * n:(r + 1) * n] for row in m], p) for r, p in enumerate(parts)]


def all_reduce(parts):
    return [sum(c) for c in zip(*parts)]


def embed(ids, table, size):
    n = len(table) // size
    out = []
    for r in range(size):
        lo, hi = r * n, (r + 1) * n
        out.append([table[i] if lo <= i < hi else 0 for i in ids])
    return out


def kv_bytes_per_token(tp):
    heads = max(1, KV_HEADS // tp)
    return heads * (HEAD_DIM + HEAD_DIM) * FULL_LAYERS * 2


def state_bytes(tp):
    return LINEAR_LAYERS * (6144 // tp * 3 * 2 + 16 // tp * 128 * 128 * 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    mid = column_parallel(UP, X, 2)
    partial = row_parallel(DOWN, mid)
    ids = embed([0, 3, 2], [10, 11, 12, 13], 2)
    if args.self_test:
        assert mid == [[1, 2], [3, 0]] and partial == [[1, 2], [3, 3]]
        assert all_reduce(partial) == matvec(DOWN, matvec(UP, X)) == [4, 5]
        assert ids == [[10, 0, 0], [0, 13, 12]] and all_reduce(ids) == [10, 13, 12]
        assert [kv_bytes_per_token(t) for t in (1, 2, 4)] == [12288, 6144, 6144]
        assert [state_bytes(t) for t in (1, 2, 4)] == [19537920, 9768960, 4884480]
        assert CAP // (HIDDEN * 2) == 8192 and VOCAB // 2 == 124160
        print("32_tensor_parallel: ok")
        return
    print("列并行，两张卡各自的输出：", mid)
    print("行并行，两张卡各自的部分和：", partial, "相加：", all_reduce(partial))
    print("词表并行：", ids, "相加：", all_reduce(ids))
    for t in (1, 2, 4):
        print(f"tp={t}：每 token 的 KV {kv_bytes_per_token(t)} 字节/卡，线性层状态 {state_bytes(t)} 字节/请求/卡")
    print("16 MiB 可以装下的隐藏状态：", CAP // (HIDDEN * 2), "个 token")


if __name__ == "__main__":
    main()
