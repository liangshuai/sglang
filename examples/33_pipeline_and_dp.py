"""第 33 章的手算：层怎样分段、流水线要走几拍、数据并行选哪个副本、DP Attention 怎样拼行。

对照 SGLang v1.0.0：
- python/sglang/srt/distributed/utils.py 的 get_pp_indices；
- python/sglang/srt/managers/data_parallel_controller.py 的 DPBudget.dispatch；
- python/sglang/srt/layers/dp_attention.py 的 _dp_gather_via_all_reduce。
每拍的时长相同是演示用的假设。只用 Python 标准库。
"""
import argparse


def pp_indices(layers, rank, size):
    base, extra = divmod(layers, size)
    if rank >= size - extra:
        start = rank * (base + 1) - (size - extra)
        return start, start + base + 1
    return rank * base, (rank + 1) * base


def timeline(batches, stages):
    """第 b 批在第 s 段的时间是第 b+s 拍；返回每段每拍处理的批次。"""
    total = batches + stages - 1
    return [[t - s if 0 <= t - s < batches else None for t in range(total)] for s in range(stages)]


def dispatch(requests, tokens, method, estimate=0):
    if method == "total_requests":
        rank = requests.index(min(requests))
    else:
        rank = min(range(len(tokens)), key=lambda i: (tokens[i], requests[i]))
    requests[rank] += 1
    tokens[rank] += estimate
    return rank


def gather(rows):
    """每个 rank 把自己的行写进全零缓冲的对应位置，再逐位相加。"""
    total, start, buffers = sum(map(len, rows)), 0, []
    for r in rows:
        buffers.append([0] * start + r + [0] * (total - start - len(r)))
        start += len(r)
    return buffers, [sum(c) for c in zip(*buffers)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    split = [pp_indices(24, r, 5) for r in range(5)]
    lanes = timeline(4, 2)
    burst = ([0, 0], [0, 0])
    picks = [dispatch(*burst, "total_requests") for _ in range(4)]
    buffers, merged = gather([[11, 12, 13], [], [31]])
    if args.self_test:
        assert split == [(0, 4), (4, 9), (9, 14), (14, 19), (19, 24)]
        assert [pp_indices(24, r, 2) for r in range(2)] == [(0, 12), (12, 24)]
        assert lanes == [[0, 1, 2, 3, None], [None, 0, 1, 2, 3]]
        assert len(timeline(8, 4)[0]) == 11
        assert dispatch([3, 5], [9000, 2000], "total_requests") == 0
        assert dispatch([3, 5], [9000, 2000], "total_tokens", 100) == 1
        assert picks == [0, 1, 0, 1]
        assert buffers == [[11, 12, 13, 0], [0, 0, 0, 0], [0, 0, 0, 31]] and merged == [11, 12, 13, 31]
        print("33_pipeline_and_dp: ok")
        return
    print("24 层分给 5 段：", split)
    for s, lane in enumerate(lanes):
        print(f"第 {s} 段：", lane)
    print("8 块、4 段：", len(timeline(8, 4)[0]), "拍；不重叠要", 8 * 4, "拍")
    print("一阵 4 条请求依次派给：", picks)
    print("三个 rank 的缓冲：", buffers, "相加：", merged)


if __name__ == "__main__":
    main()
