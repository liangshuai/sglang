"""第 11 章的手算：惩罚怎样改分数，温度、top-k、top-p、min-p 怎样留下候选，
对数概率怎样算，带种子的采样怎样得到确定的结果，以及重叠调度下惩罚晚一步计入。

算法照抄 SGLang v1.0.0：
- python/sglang/srt/layers/sampler.py 的 top_k_top_p_min_p_sampling_from_probs_torch
  与 multinomial_with_seed；
- python/sglang/kernels/ops/sampling/murmur_hash.py 的 murmur_hash32_kernel；
- python/sglang/srt/sampling/penaltylib/ 的频率、存在、重复惩罚；
- python/sglang/srt/managers/schedule_batch.py 的 cumulate_penalty_output_tokens。
词表和分数沿用第 2 章的演示数字，不是模型的真实输出。只用 Python 标准库。
"""
import argparse
import math
from collections import Counter

VOCAB = ["<结束>", "法国", "的", "首都", "是", "巴黎", "。", "里昂"]
LOGITS = [0.3, -1.5, -0.8, -2.0, -1.1, 3.2, 0.4, 2.9]
U32 = 0xFFFFFFFF


def softmax(logits, temperature=1.0):
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    e = [math.exp(x - m) for x in scaled]
    return [x / sum(e) for x in e]


def filter_probs(probs, top_k=1 << 30, top_p=1.0, min_p=0.0):
    """返回按概率从大到小排好的 (编号, 留下的权重)；权重不重新归一化。"""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    kept, before = [], 0.0
    for rank, i in enumerate(order):
        p = probs[i]
        kept.append(0.0 if rank >= top_k or before > top_p else p)
        before += p
    threshold = kept[0] * min_p
    return [(i, p if p >= threshold else 0.0) for i, p in zip(order, kept)]


def names(kept):
    return [VOCAB[i] for i, p in kept if p > 0]


def penalize(logits, output_ids, frequency=0.0, presence=0.0, repetition=1.0):
    """先减加法惩罚，再乘除重复惩罚：重叠模式下 _apply_pre_grammar_logits_transforms 的顺序。"""
    counts = Counter(output_ids)
    out = []
    for i, x in enumerate(logits):
        x -= frequency * counts[i] + (presence if counts[i] else 0.0)
        r = repetition if counts[i] else 1.0
        out.append(x * r if x < 0 else x / r)
    return out


def murmur_hash32(seed, position, col):
    def rotl(x, r):
        return ((x << r) | (x >> (32 - r))) & U32

    h = 0
    seed &= 0xFFFFFFFFFFFFFFFF
    for k in (seed & U32, seed >> 32, position & U32, col & U32):
        k = rotl((k * 0xCC9E2D51) & U32, 15)
        k = (k * 0x1B873593) & U32
        h = (rotl(h ^ k, 13) * 5 + 0xE6546B64) & U32
    h ^= 16
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & U32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & U32
    return h ^ (h >> 16)


def sample_with_seed(probs, seed, position):
    """对每个候选加上由 (种子, 位置, 列号) 决定的 Gumbel 噪声，取最大的一个。"""
    best, best_score = None, -math.inf
    for col, p in enumerate(probs):
        if p <= 0:
            continue
        x = murmur_hash32(seed, position, col) / U32
        log_x = max(math.log(x) if x > 0 else -1.7976931348623157e308, -1.7976931348623157e308)
        x = -min(log_x, -(2.0 ** -32))
        score = -math.log(x) + math.log(p)
        if score > best_score:
            best, best_score = col, score
    return best


def penalty_inputs(prompt_last, sampled, overlap):
    """第 n 轮解码之前，惩罚器这一次收到的 token。"""
    seen = []
    for step in range(len(sampled)):
        known = sampled[:step] if overlap else sampled[:step + 1]
        seen.append(known[-1] if known else prompt_last)
    return seen


def report():
    print("温度       " + "  ".join(VOCAB))
    for t in (0.5, 1.0, 2.0):
        print(f"T={t}:", " ".join(f"{p:.4f}" for p in softmax(LOGITS, t)),
              f"其余四个合计 {sum(softmax(LOGITS, t)[1:5]):.4f}")
    p = softmax(LOGITS)
    print("top_k=3  留下", names(filter_probs(p, top_k=3)))
    print("top_p=0.9 留下", names(filter_probs(p, top_p=0.9)))
    print("min_p=0.05 留下", names(filter_probs(p, min_p=0.05)))
    out = [5, 5]
    print("“巴黎”已出现两次：")
    print("  frequency 0.5  →", round(penalize(LOGITS, out, frequency=0.5)[5], 4))
    print("  presence 0.5   →", round(penalize(LOGITS, out, presence=0.5)[5], 4))
    print("  repetition 1.25 →", round(penalize(LOGITS, out, repetition=1.25)[5], 4),
          "；分数为 -1.5 时 →", penalize(LOGITS, [1], repetition=1.25)[1])
    for t in (1.0, 0.5):
        print(f"T={t} 时“巴黎”的对数概率", f"{math.log(softmax(LOGITS, t)[5]):.4f}")
    print("种子 42，位置 4–11：", [VOCAB[sample_with_seed(p, 42, i)] for i in range(4, 12)])
    n = 20000
    c = Counter(sample_with_seed(p, 42, i) for i in range(n))
    print(f"{n} 个位置里选中“巴黎”“里昂”的比例：{c[5] / n:.4f} {c[7] / n:.4f}")
    print("各轮解码前惩罚器收到的 token（prompt 末尾为 P，选出 t1 t2 t3）")
    print("  非重叠:", penalty_inputs("P", ["t1", "t2", "t3"], False))
    print("  重叠:  ", penalty_inputs("P", ["t1", "t2", "t3"], True))


def self_test():
    p = softmax(LOGITS)
    assert [round(x, 4) for x in (p[5], p[7], p[6], p[0])] == [0.5254, 0.3893, 0.0320, 0.0289]
    assert names(filter_probs(p, top_k=3)) == ["巴黎", "里昂", "。"]
    assert names(filter_probs(p, top_p=0.9)) == ["巴黎", "里昂"]
    assert names(filter_probs(p, min_p=0.05)) == ["巴黎", "里昂", "。", "<结束>"]
    assert names(filter_probs(p, top_k=1)) == ["巴黎"]
    assert abs(penalize(LOGITS, [5, 5], frequency=0.5)[5] - 2.2) < 1e-9
    assert abs(penalize(LOGITS, [5, 5], presence=0.5)[5] - 2.7) < 1e-9
    assert abs(penalize(LOGITS, [5, 5], repetition=1.25)[5] - 2.56) < 1e-9
    assert abs(penalize(LOGITS, [1], repetition=1.25)[1] + 1.875) < 1e-9
    # 期望值由 mmh3 库对同样的 16 个字节（小端的种子、位置、列号）算出。
    assert murmur_hash32(0, 0, 0) == 0x8134CDF8 and murmur_hash32(42, 4, 5) == 0x39819E6D
    assert [sample_with_seed(p, 42, i) for i in range(4, 12)] == [5, 7, 5, 7, 7, 7, 5, 5]
    c = Counter(sample_with_seed(p, 42, i) for i in range(20000))
    assert abs(c[5] / 20000 - p[5]) < 0.015 and abs(c[7] / 20000 - p[7]) < 0.015
    assert penalty_inputs("P", ["t1", "t2", "t3"], False) == ["t1", "t2", "t3"]
    assert penalty_inputs("P", ["t1", "t2", "t3"], True) == ["P", "t1", "t2"]
    print("OK: temperature, filters, penalties, seeded sampling and penalty lag checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
