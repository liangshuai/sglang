"""第 23 章的手算：把正则 (巴黎|里昂)。 编译成 token 级的状态表，
算出每个状态允许哪些 token，打包成位掩码，再盖到分数上；
以及思考内容结束之后才启用语法的包装。

对照 SGLang v1.0.0：
- python/sglang/srt/constrained/outlines_backend.py 的 OutlinesGrammar（状态是一个整数）；
- python/sglang/kernels/ops/grammar/bitmask_ops.py（一位一个 token，1 允许，0 设为负无穷）；
- python/sglang/srt/constrained/reasoner_grammar_backend.py 的 transfer_state。
词表和分数是演示数字，前 8 项沿用第 2 章。默认只用 Python 标准库。

加上 --xgrammar，用 SGLang 固定的 xgrammar 0.2.7 重算同样的掩码并比较：
  pip install xgrammar==0.2.7
"""
import argparse
import json
import math

VOCAB = ["<结束>", "法国", "的", "首都", "是", "巴黎", "。", "里昂", "巴", "黎", "巴黎。"]
LOGITS = [0.3, -1.5, -0.8, -2.0, -1.1, 3.2, 0.4, 2.9, 0.1, -2.5, 1.0]
EOS = 0

# (巴黎|里昂)。 的字符级自动机：状态 -> {字符: 下一个状态}
# 0 什么都没写，1 写了“巴”，2 写完城市名，3 写完句号，4 写了“里”
CHARS = {0: {"巴": 1, "里": 4}, 1: {"黎": 2}, 2: {"。": 3}, 3: {}, 4: {"昂": 2}}
ACCEPT = {3}
DONE = -1


def walk(state, text):
    for ch in text:
        if ch not in CHARS[state]:
            return None
        state = CHARS[state][ch]
    return state


def compile_tokens():
    """每个状态上，把每个 token 的文字整段走一遍；走得通就是合法的。"""
    table = {}
    for state in CHARS:
        row = {}
        for tid, text in enumerate(VOCAB):
            if tid == EOS:
                if state in ACCEPT:
                    row[tid] = DONE
                continue
            nxt = walk(state, text)
            if nxt is not None:
                row[tid] = nxt
        table[state] = row
    # 只保留从状态 0 出发、按整个 token 能走到的状态。词表里没有单独的“里”，状态 4 到不了。
    reach, todo = set(), [0]
    while todo:
        s = todo.pop()
        if s != DONE and s not in reach:
            reach.add(s)
            todo.extend(table[s].values())
    return {s: table[s] for s in sorted(reach)}


def bitmask(allowed):
    return sum(1 << t for t in allowed)


def apply_mask(logits, mask):
    return [x if mask >> i & 1 else -math.inf for i, x in enumerate(logits)]


def softmax(xs):
    e = [math.exp(x) for x in xs]
    return [x / sum(e) for x in e]


def names(ids):
    return [VOCAB[i] for i in ids]


def reasoner(tokens, think_end="</think>"):
    """返回每一步采样之前语法是否生效，以及内层语法收到了哪些 token。"""
    tokens_in_think, tokens_after_end, active, inner = 0, -1, [], []
    for t in tokens:
        generation = tokens_after_end >= 0
        active.append(generation)
        if generation:
            inner.append(t)
            tokens_after_end += 1
        elif t == think_end:
            tokens_after_end = 0
        else:
            tokens_in_think += 1
    return active, inner, tokens_in_think


def run_xgrammar(table):
    import numpy as np
    import xgrammar as xg

    info = xg.TokenizerInfo(VOCAB, xg.VocabType.RAW, vocab_size=len(VOCAB), stop_token_ids=[EOS])
    compiler = xg.GrammarCompiler(tokenizer_info=info)
    ctx = compiler.compile_regex("(巴黎|里昂)。")

    def mask_of(matcher):
        buf = np.full((1, 1), -1, dtype=np.int32)
        matcher.fill_next_token_bitmask(buf, 0)
        return int(buf[0, 0]) & ((1 << len(VOCAB)) - 1)

    for path in (["巴", "黎", "。"], ["巴黎", "。"], ["里昂", "。"], ["巴黎。"]):
        matcher, state = xg.GrammarMatcher(ctx, max_rollback_tokens=200), 0
        for text in path + ["<结束>"]:
            assert mask_of(matcher) == bitmask(table[state]), (path, text)
            tid = VOCAB.index(text)
            assert matcher.accept_token(tid)
            state = table[state][tid]
        assert matcher.is_terminated() and state == DONE
    matcher = xg.GrammarMatcher(ctx)
    before = mask_of(matcher)
    assert not matcher.accept_token(VOCAB.index("法国")) and mask_of(matcher) == before
    print("xgrammar 的掩码与手算一致")
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"]}
    grammar = str(xg.Grammar.from_json_schema(json.dumps(schema)))
    root = next(line for line in grammar.splitlines() if line.startswith("root ::="))
    print(root)
    assert root == (
        r'root ::= (("{" [ \n\r\t]* "\"capital\"" [ \n\r\t]* ":" [ \n\r\t]* basic_string [ \n\r\t]* "}"))'
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--xgrammar", action="store_true")
    args = ap.parse_args()
    table = compile_tokens()
    thinking = ["嗯", "巴黎", "</think>", "巴黎", "。"]
    if args.self_test:
        assert table == {0: {5: 2, 7: 2, 8: 1, 10: 3}, 1: {9: 2}, 2: {6: 3}, 3: {0: DONE}}
        assert bitmask(table[0]) == 0b10110100000 == 1440
        probs = softmax(apply_mask(LOGITS, bitmask(table[0])))
        assert [round(p, 4) for p in probs if p] == [0.5272, 0.3906, 0.0238, 0.0584]
        assert reasoner(thinking) == ([False, False, False, True, True], ["巴黎", "。"], 2)
        if args.xgrammar:
            run_xgrammar(table)
        print("23_grammar: ok")
        return
    print("状态  允许的 token -> 下一个状态                          掩码")
    for state, row in table.items():
        moves = ", ".join(f"{VOCAB[t]}->{'终止' if n == DONE else n}" for t, n in row.items())
        print(f"{state}     {moves}    {bitmask(row):0{len(VOCAB)}b}")
    probs = softmax(apply_mask(LOGITS, bitmask(table[0])))
    print("状态 0 的概率：", {VOCAB[i]: round(p, 4) for i, p in enumerate(probs) if p})
    words = 248320 // 32
    print(f"词表 248320：位掩码每行 {words} 个 int32，{words * 4} 字节；布尔掩码 248320 字节")
    active, inner, n = reasoner(thinking)
    for t, a in zip(thinking, active):
        print(f"采样 {t} 之前，语法{'生效' if a else '不生效'}")
    print("内层语法收到：", inner, "；思考 token 数：", n)
    if args.xgrammar:
        run_xgrammar(table)


if __name__ == "__main__":
    main()
