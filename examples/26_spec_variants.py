"""第 26 章的演示：从写过的文字里找候选，按接受长度调整步数，以及在候选树上推进语法。

对照 SGLang v1.0.0：
- python/sglang/kernels/jit/csrc/ngram_corpus/trie.cpp 的 insert 与 buildRecency（没有写淘汰和增量匹配）；
- python/sglang/srt/speculative/adaptive_spec_params.py 的 AdaptiveStepSlot 与默认配置；
- python/sglang/srt/speculative/spec_utils.py 的 traverse_tree。
词表沿用第 2 章，接受长度是编造的输入。只用 Python 标准库。
"""
import argparse
from collections import deque

MAX_DEPTH, MIN_BREADTH, MAX_BREADTH = 18, 1, 10


class Node:
    def __init__(self):
        self.child = {}  # token -> Node，最近用过的排在最后

    def touch(self, tok):
        node = self.child.pop(tok, None) or Node()
        self.child[tok] = node
        return node


class Trie:
    def __init__(self):
        self.root = Node()

    def insert(self, tokens):
        for i in range(len(tokens)):
            cur = self.root
            for t in tokens[i:i + MAX_DEPTH]:
                cur = cur.touch(t)

    def find(self, tokens):
        cur = self.root
        for t in tokens:
            cur = cur.child.get(t)
            if cur is None:
                return None
        return cur

    def draft(self, context, num_draft_tokens):
        """返回从最后一个 token 出发的候选路径集合。最长的后缀先展开。"""
        scale = (MAX_BREADTH - MIN_BREADTH) / (MAX_DEPTH - 1)
        nodes = [()]  # 每个节点用它的路径表示
        for depth in range(min(len(context), MAX_DEPTH), 0, -1):
            hit = self.find(context[-depth:])
            if hit is None or not hit.child:
                continue
            queue = deque([((), (MAX_DEPTH - 1 - depth) * scale + MIN_BREADTH, hit)])
            while queue and len(nodes) < num_draft_tokens:
                path, breadth, node = queue.popleft()
                for tok, nxt in list(reversed(node.child.items()))[:max(1, int(breadth))]:
                    if len(nodes) >= num_draft_tokens:
                        break
                    if path + (tok,) not in nodes:
                        nodes.append(path + (tok,))
                    queue.append((path + (tok,), breadth - scale, nxt))
        return nodes[1:]


DEFAULT = {1: ([1, 3, 5, 7], -0.25), 8: ([0, 1, 3], 0.0), 32: ([0, 1], 0.0), 64: ([0], 0.0)}


class StepSlot:
    def __init__(self, candidates, down, initial=3):
        self.c, self.down = candidates, down
        self.steps = initial if initial in candidates else candidates[len(candidates) // 2]
        self.ema, self.count = float(self.steps - 1), 0

    def update(self, avg):
        if self.steps > 0:
            self.ema = 0.8 * self.ema + 0.2 * avg
        self.count += 1
        if self.count <= 10 or (self.count - 10) % 5:
            return
        i = old = self.c.index(self.steps)
        if self.steps == 0:
            self.steps = self.c[min(i + 1, len(self.c) - 1)]
            if self.steps > 0 and self.ema < 0:
                self.ema = float(self.steps - 1)
            return
        while i > 0:
            prev = self.c[i - 1]
            if self.ema <= (0.5 if prev == 0 else prev - 0.5) + self.down:
                i -= 1
            else:
                break
        if i == old:
            while i < len(self.c) - 1 and self.ema > self.c[i] - 0.5:
                i += 1
        self.steps = self.c[i]


def simulate(bs, quality, rounds):
    """quality: draft 连续猜中的长度。返回 [(第几批之后, 新步数)]。"""
    slot = StepSlot(*DEFAULT[max(k for k in DEFAULT if k <= bs)])
    log = [(0, slot.steps)]
    for n in range(1, rounds + 1):
        slot.update(min(quality(n), slot.steps))
        if slot.steps != log[-1][1]:
            log.append((n, slot.steps))
    return log


# 第 23 章的状态表：(巴黎|里昂)。
GRAMMAR = {0: {"巴黎": 2, "里昂": 2, "巴": 1, "巴黎。": 3}, 1: {"黎": 2}, 2: {"。": 3}, 3: {"<结束>": -1}}


def grammar_rows(tree):
    """tree: [(token, 父节点)]，节点 0 是已经写出的 token。深度优先，走完一支就退回。"""
    rows = {}

    def dfs(i, state):
        rows[i] = sorted(GRAMMAR[state])
        for j, (tok, parent) in enumerate(tree):
            if parent == i and tok in GRAMMAR[state]:
                nxt = GRAMMAR[state][tok]
                if nxt != -1:
                    dfs(j, nxt)
    dfs(0, 0)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    trie = Trie()
    paris = "法国 的 首都 是 巴黎 。 <结束>".split()
    lyon = "法国 的 首都 是 里昂 。 <结束>".split()
    for seq in (paris, lyon, paris):
        trie.insert(seq)
    hit = trie.draft("请问 法国 的 首都 是".split(), 8)
    short = trie.draft("它 的 首都".split(), 8)
    miss = trie.draft(["天气"], 8)
    good = simulate(1, lambda n: 7, 60)
    bad = simulate(1, lambda n: 0, 60)
    busy = simulate(40, lambda n: 0, 40)
    tree = [("是", -1), ("巴黎", 0), ("法国", 0), ("。", 1), ("的", 2)]
    rows = grammar_rows(tree)
    if args.self_test:
        # 与仓库里的 C++ 实现编译后跑出的候选集合一致
        assert set(hit) == {("巴黎",), ("里昂",), ("巴黎", "。"), ("里昂", "。"),
                            ("巴黎", "。", "<结束>"), ("里昂", "。", "<结束>")}
        assert set(short) == {("是",), ("是", "巴黎"), ("是", "里昂"), ("是", "巴黎", "。"), ("是", "里昂", "。"),
                              ("是", "巴黎", "。", "<结束>"), ("是", "里昂", "。", "<结束>")}
        assert miss == []
        assert good == [(0, 3), (15, 5), (25, 7)], good
        assert bad == [(0, 3), (15, 1)], bad
        assert busy == [(0, 1), (15, 0), (20, 1), (25, 0), (30, 1), (35, 0), (40, 1)], busy
        assert rows == {0: sorted(GRAMMAR[0]), 1: ["。"], 3: ["<结束>"]}
        print("26_spec_variants: ok")
        return
    print("上文“请问法国的首都是”：", ["".join(p) for p in hit])
    print("上文“它的首都”：", ["".join(p) for p in short])
    print("没见过的上文：", miss)
    print("1 条请求，draft 一直猜得准：", good)
    print("1 条请求，draft 一直猜不中：", bad)
    print("40 条请求，draft 一直猜不中：", busy)
    print("候选树上每个节点允许的下一个 token：", {tree[i][0]: r for i, r in rows.items()})


if __name__ == "__main__":
    main()
