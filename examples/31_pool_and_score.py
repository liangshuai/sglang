"""第 31 章的手算：从展平的隐藏状态取句向量、把候选 token 的对数概率变成分数、
以及一条请求跨过权重更新时每段输出属于哪个版本。

对照 SGLang v1.0.0：
- python/sglang/srt/layers/pooler.py 的 pool_hidden_states 与 Pooler；
- python/sglang/srt/managers/tokenizer_manager_score_mixin.py 的 _convert_logprobs_to_scores；
- python/sglang/srt/entrypoints/openai/serving_rerank.py 的 _qwen3_rerank_score。
数字是演示用的。只用 Python 标准库。
"""
import argparse
import math

HIDDEN = [[1.0, 0.0], [3.0, 4.0], [0.0, 2.0], [2.0, 2.0], [6.0, 8.0]]  # 两条请求，长度 2 和 3
LENS = [2, 3]


def pool(kind, hidden, lens):
    out, start = [], 0
    for n in lens:
        rows = hidden[start:start + n]
        if kind == "last":
            out.append(rows[-1])
        elif kind == "cls":
            out.append(rows[0])
        else:
            out.append([sum(c) / n for c in zip(*rows)])
        start += n
    return out


def normalize(v):
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def to_scores(logprobs, softmax, temperature=1.0):
    if not softmax:
        return [math.exp(x) for x in logprobs]
    top = max(logprobs)
    w = [math.exp((x - top) / temperature) for x in logprobs]
    return [x / sum(w) for x in w]


def version_spans(changes, current, length):
    """changes 是 [(更新时已写出的 token 数, 旧版本)]，返回左闭右开的区间。"""
    spans, start = [], 0
    for at, old in changes:
        if at > start:
            spans.append((old, start, at))
        start = at
    if length > start:
        spans.append((current, start, length))
    return spans


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    last = pool("last", HIDDEN, LENS)
    unit = [normalize(v) for v in last]
    raw = [math.log(0.3), math.log(0.1)]
    if args.self_test:
        assert last == [[3.0, 4.0], [6.0, 8.0]] and unit[0] == [0.6, 0.8]
        assert all(abs(a - b) < 1e-12 for a, b in zip(*unit))
        assert pool("mean", HIDDEN, LENS) == [[2.0, 2.0], [8 / 3, 4.0]] and pool("cls", HIDDEN, LENS)[1] == [0.0, 2.0]
        assert [round(x, 4) for x in to_scores(raw, False)] == [0.3, 0.1]
        assert [round(x, 4) for x in to_scores(raw, True)] == [0.75, 0.25]
        assert version_spans([(57, "41")], "42", 128) == [("41", 0, 57), ("42", 57, 128)]
        print("31_pool_and_score: ok")
        return
    for kind in ("last", "cls", "mean"):
        print(kind, pool(kind, HIDDEN, LENS))
    print("last 归一化后：", unit)
    print("P(yes)=0.3，P(no)=0.1：不归一", to_scores(raw, False), "归一", to_scores(raw, True))
    print("写到第 57 个 token 时换权重：", version_spans([(57, "41")], "42", 128))


if __name__ == "__main__":
    main()
