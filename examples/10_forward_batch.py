"""第 10 章的手算：一批三条请求在预填充和解码两轮里，ForwardBatch 的主要字段各是什么，
以及 LogitsProcessor 从展平的隐藏状态里取哪几行。

算法照抄 SGLang v1.0.0：
- python/sglang/srt/managers/schedule_batch.py 的 prepare_for_extend / prepare_for_decode；
- python/sglang/srt/model_executor/forward_batch_info.py 的 compute_position_torch；
- python/sglang/kernels/ops/attention/clamp_position.py 的 forward_native；
- python/sglang/srt/layers/logits_processor.py 的 _get_pruned_states。
请求的编号、前缀长度和槽位号都是演示用的。只用 Python 标准库。
"""
import argparse
from itertools import accumulate

# 每条请求：已有全部编号、已经算过的前缀长度、在 req_to_token 里的行号。
REQS = [
    {"name": "A", "ids": [11, 12, 13, 14, 15], "prefix": 2, "row": 1},
    {"name": "B", "ids": [21, 22, 23, 24, 25], "prefix": 0, "row": 2},
    {"name": "C", "ids": [31, 32, 33, 34, 35, 36], "prefix": 4, "row": 3},
]
FIRST_SLOT = 20
VOCAB_SIZE = 248320  # Qwen3.5-0.8B
FLOAT32_BYTES = 4


def extend_batch(reqs, first_slot):
    prefix_lens = [r["prefix"] for r in reqs]
    extend_lens = [len(r["ids"]) - r["prefix"] for r in reqs]
    positions = [p for pre, n in zip(prefix_lens, extend_lens) for p in range(pre, pre + n)]
    n = sum(extend_lens)
    return {
        "forward_mode": "EXTEND",
        "input_ids": [t for r in reqs for t in r["ids"][r["prefix"]:]],
        "positions": positions,
        "out_cache_loc": list(range(first_slot, first_slot + n)),
        "req_pool_indices": [r["row"] for r in reqs],
        "seq_lens": [len(r["ids"]) for r in reqs],
        "extend_prefix_lens": prefix_lens,
        "extend_seq_lens": extend_lens,
        "extend_start_loc": [0] + list(accumulate(extend_lens))[:-1],
    }


def decode_batch(prev, next_token_ids, first_slot):
    seq_lens = [n + 1 for n in prev["seq_lens"]]
    return {
        "forward_mode": "DECODE",
        "input_ids": list(next_token_ids),
        "positions": [max(n - 1, 0) for n in seq_lens],
        "out_cache_loc": list(range(first_slot, first_slot + len(seq_lens))),
        "req_pool_indices": prev["req_pool_indices"],
        "seq_lens": seq_lens,
    }


def last_index(extend_seq_lens):
    return [end - 1 for end in accumulate(extend_seq_lens)]


def prune_for_input_logprobs(extend_seq_lens, start_lens):
    """返回 (留下的行, 其中用来采样的下标, 其中用来算输入对数概率的下标)。"""
    rows, sample, inputs, pt, kept = [], [], [], 0, 0
    for n, start in zip(extend_seq_lens, start_lens):
        begin = start - 1 if n == start else start
        assert n > begin
        rows += range(pt + begin, pt + n)
        inputs += [kept + i for i in range(n - start)]
        kept += n - begin
        sample.append(kept - 1)
        pt += n
    return rows, sample, inputs


def logits_bytes(rows):
    return rows * VOCAB_SIZE * FLOAT32_BYTES


def report():
    ext = extend_batch(REQS, FIRST_SLOT)
    dec = decode_batch(ext, [16, 26, 37], FIRST_SLOT + len(ext["input_ids"]))
    for batch in (ext, dec):
        for key, value in batch.items():
            print(f"{key:20} {value}")
        print()
    print("只采样时取的行      ", last_index(ext["extend_seq_lens"]))
    rows, sample, inputs = prune_for_input_logprobs([4, 5, 6], [0, 5, 3])
    print("源码注释里的例子：长度 [4, 5, 6]，起点 [0, 5, 3]")
    print("  留下的行          ", rows)
    print("  sample_indices    ", sample)
    print("  input_logprob_idx ", inputs)
    for n in (1, 8192):
        print(f"{n} 行 float32 分数：{logits_bytes(n):,} 字节（{logits_bytes(n) / 2**30:.3f} GiB）")


def self_test():
    ext = extend_batch(REQS, FIRST_SLOT)
    assert ext["input_ids"] == [13, 14, 15, 21, 22, 23, 24, 25, 35, 36]
    assert ext["positions"] == [2, 3, 4, 0, 1, 2, 3, 4, 4, 5]
    assert ext["extend_seq_lens"] == [3, 5, 2] and ext["extend_start_loc"] == [0, 3, 8]
    assert len(ext["input_ids"]) == len(ext["positions"]) == len(ext["out_cache_loc"]) == 10
    assert last_index(ext["extend_seq_lens"]) == [2, 7, 9]
    dec = decode_batch(ext, [16, 26, 37], 30)
    assert dec["seq_lens"] == [6, 6, 7] and dec["positions"] == [5, 5, 6]
    # 预填充末尾位置的下一个，正是解码这一轮的位置。
    assert [ext["positions"][i] + 1 for i in last_index(ext["extend_seq_lens"])] == dec["positions"]
    # logits_processor.py 第 945–957 行的注释给出的例子。
    rows, sample, inputs = prune_for_input_logprobs([4, 5, 6], [0, 5, 3])
    assert rows == [0, 1, 2, 3, 8, 12, 13, 14]
    assert sample == [3, 4, 7] and inputs == [0, 1, 2, 3, 5, 6, 7]
    assert logits_bytes(1) == 993280 and logits_bytes(8192) == 8136949760
    print("OK: ForwardBatch fields for extend/decode, last rows and logprob pruning checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
