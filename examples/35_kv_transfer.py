"""第 35 章的手算：把两边的页号配对，连续的合成一段，再算要传多少字节。

对照 SGLang v1.0.0：
- python/sglang/srt/disaggregation/common/utils.py 的 group_concurrent_contiguous；
- python/sglang/srt/disaggregation/mooncake/conn.py 的 set_transfer_blocks；
- python/sglang/srt/disaggregation/prefill.py 的 _send_kv_chunk 与 _num_pages_to_send。
页号与分块是演示用的，每 token 字节数取第 12 章的结果。只用 Python 标准库。
"""
import argparse

KV_PER_TOKEN = 12288
STATE = 19537920


def group(src, dst):
    """两边都连续才能合成一段，返回 [(源起点, 目的起点, 个数)]。"""
    runs = []
    for s, d in zip(src, dst):
        if runs and s == runs[-1][0] + runs[-1][2] and d == runs[-1][1] + runs[-1][2]:
            runs[-1][2] += 1
        else:
            runs.append([s, d, 1])
    return [tuple(r) for r in runs]


def chunk_sends(prompt, chunk, page):
    """每块算完发一次，非末块向下对齐到整页；返回每次发送的 [起, 止)。"""
    sends, start = [], 0
    for end in range(chunk, prompt + chunk, chunk):
        end = min(end, prompt)
        if end < prompt:
            end -= end % page
        if end > start:
            sends.append((start, end))
            start = end
    return sends


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    runs = group([10, 11, 12, 30, 31], [5, 6, 7, 8, 20])
    sends = chunk_sends(1000, 400, 64)
    total = 8192 * KV_PER_TOKEN + STATE
    if args.self_test:
        assert runs == [(10, 5, 3), (30, 8, 1), (31, 20, 1)]
        assert sends == [(0, 384), (384, 768), (768, 1000)]
        assert 8192 * KV_PER_TOKEN == 96 * 1024 * 1024 and total == 120201216
        print("35_kv_transfer: ok")
        return
    print("源页 10 11 12 30 31 到目的页 5 6 7 8 20：", runs)
    print("1000 个 token、每块 400、每页 64：", sends)
    print("8192 个 token：KV", 8192 * KV_PER_TOKEN, "字节，加线性层状态共", total, "字节")


if __name__ == "__main__":
    main()
