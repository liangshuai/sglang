"""第 25 章的手算：一轮推测解码怎样选候选、怎样验收、KV 怎样整理，
接受长度的期望，以及“按目标概率接受”为什么不改变输出的分布。

对照 SGLang v1.0.0：
- python/sglang/srt/speculative/eagle_utils.py 的 organize_draft_results；
- python/sglang/srt/speculative/spec_utils.py 的 select_top_k_tokens、move_accept_tokens_to_target_kvcache；
- python/sglang/kernels/ops/speculative/spec_tree.py（贪心验收）、
  target_only_sampling.py（采样验收）。
词表沿用第 2 章，概率是演示数字。只用 Python 标准库。
"""
import argparse
import random

# draft 模型给出的下一个 token 的概率：上文最后一个 token -> 前两名
DRAFT = {"是": [("巴黎", 0.6), ("里昂", 0.3)],
         "巴黎": [("。", 0.7), ("<结束>", 0.1)],
         "里昂": [("。", 0.6), ("<结束>", 0.2)]}
# target 模型贪心时会写的下一个 token
TARGET = {"是": "巴黎", "巴黎": "。", "里昂": "。", "。": "<结束>"}


def draft_tree(root, topk, steps, num_draft_tokens):
    """每一步保留得分最高的 topk 条，最后从所有候选里取前 num_draft_tokens - 1 名。"""
    nodes, beam = [], [(1.0, root, 0)]  # nodes: (得分, token, 父节点在 nodes 里的位置 + 1)
    for _ in range(steps):
        new = []
        for score, tok, me in beam:
            for t, p in DRAFT.get(tok, [])[:topk]:
                nodes.append((score * p, t, me))
                new.append((score * p, t, len(nodes)))
        beam = sorted(new, key=lambda x: -x[0])[:topk]
    keep = sorted(sorted(range(len(nodes)), key=lambda i: -nodes[i][0])[:num_draft_tokens - 1])
    place = {0: 0, **{i + 1: j + 1 for j, i in enumerate(keep)}}
    tree = [(root, -1, 0)]  # (token, 父节点, 深度)
    for i in keep:
        parent = place[nodes[i][2]]
        tree.append((nodes[i][1], parent, tree[parent][2] + 1))
    return tree, nodes


def verify_greedy(tree):
    """沿着 target 的选择往下走，返回走过的节点和写出的 token。"""
    path, out, cur = [0], [], 0
    while True:
        want = TARGET[tree[cur][0]]
        out.append(want)
        child = next((i for i, (t, p, _) in enumerate(tree) if p == cur and t == want), None)
        if child is None:
            return path, out
        path.append(child)
        cur = child


def ancestors(tree, i):
    s = set()
    while i != -1:
        s.add(i)
        i = tree[i][1]
    return s


def expected_len(a, steps):
    return sum(a ** i for i in range(steps + 1))


def accept_or_resample(p, draft, rng):
    """p 是 target 的分布。以 p[draft] 的概率接受，否则在其余 token 里按比例重抽。"""
    if rng.random() < p[draft]:
        return draft
    rest = {t: v for t, v in p.items() if t != draft}
    u = rng.random() * sum(rest.values())
    for t, v in rest.items():
        u -= v
        if u <= 0:
            return t
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    tree, nodes = draft_tree("是", topk=2, steps=2, num_draft_tokens=4)
    path, out = verify_greedy(tree)
    base = 30  # 这一轮从槽位 30 开始写
    dst = [base + i for i in range(len(path))]
    src = [base + i for i in path]
    p = {"巴黎": 0.5254, "里昂": 0.3893, "其余": 0.0853}
    if args.self_test:
        assert [round(s, 2) for s, _, _ in nodes] == [0.6, 0.3, 0.42, 0.06, 0.18, 0.06]
        assert tree == [("是", -1, 0), ("巴黎", 0, 1), ("里昂", 0, 1), ("。", 1, 2)]
        assert (path, out) == ([0, 1, 3], ["巴黎", "。", "<结束>"])
        assert (src, dst) == ([30, 31, 33], [30, 31, 32])
        assert ancestors(tree, 3) == {0, 1, 3}
        assert [round(expected_len(a, 3), 3) for a in (0.5, 0.8, 0.9)] == [1.875, 2.952, 3.439]
        rng, n = random.Random(0), 200000
        got = [accept_or_resample(p, "巴黎", rng) for _ in range(n)]
        assert all(abs(got.count(t) / n - v) < 0.005 for t, v in p.items())
        got = [accept_or_resample(p, "里昂", rng) for _ in range(n)]
        assert all(abs(got.count(t) / n - v) < 0.005 for t, v in p.items())
        assert round(0.3893 / (1 - 0.5254), 4) == 0.8203
        print("25_speculative: ok")
        return
    print("全部候选：", [(t, round(s, 2)) for s, t, _ in nodes])
    for i, (t, parent, depth) in enumerate(tree):
        print(f"节点 {i}: {t}  父 {parent}  深度 {depth}  能看见 {sorted(ancestors(tree, i))}")
    print("走过的节点", path, " 写出", out)
    print("KV 从槽位", src, "整理到", dst)
    print("每步接受率相同时，3 步候选的平均接受长度：",
          {a: round(expected_len(a, 3), 3) for a in (0.5, 0.8, 0.9)})
    print("递推状态：每层 16×128×128 个 32 位浮点，18 层，每个候选位置一份：",
          16 * 128 * 128 * 4 * 18 * 4 // 2**20, "MiB（4 个位置）")


if __name__ == "__main__":
    main()
