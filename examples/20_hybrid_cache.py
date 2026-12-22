"""第 20 章的推演：状态检查点存在哪里、命中多长，以及滑动窗口的命中条件。

规则取自 SGLang v1.0.0：
- python/sglang/srt/managers/schedule_batch.py 的 prefill_checkpoint_boundary、branch_checkpoint；
- python/sglang/srt/mem_cache/unified_cache/components/mamba.py 的 branching_checkpoint_depth、
  _defers_checkpoint、_select_finished_checkpoint、_evict_excess_path_states；
- python/sglang/srt/mem_cache/unified_cache/components/swa.py 的 create_match_validator。
条件：页大小 1，检查点网格 64，解码中每 256 个 token 存一次，检查点级别 2（默认值）。
每条 prompt 在一次前向里预填充完，请求一条接一条，没有逐出。只用 Python 标准库。
"""
import argparse

GRID, TRACK = 64, 256


class Node:
    def __init__(self, key, parent=None):
        self.key, self.parent, self.children, self.state = key, parent, {}, False

    def depth(self):
        return len(self.key) + (self.parent.depth() if self.parent else 0)


class Tree:
    def __init__(self, cap=1):
        self.root, self.cap = Node(()), cap

    def split(self, node, n):
        top = Node(node.key[:n], node.parent)       # 状态留在下面的节点
        node.parent.children[top.key[0]] = top
        node.key, node.parent = node.key[n:], top
        top.children[node.key[0]] = node
        return top

    def match(self, tokens):
        """返回 (可用命中, KV 相同的长度, 命中的节点)。"""
        node, pos, best, best_node = self.root, 0, 0, self.root
        while pos < len(tokens) and tokens[pos] in node.children:
            child = node.children[tokens[pos]]
            n = 0
            while n < len(child.key) and pos + n < len(tokens) and child.key[n] == tokens[pos + n]:
                n += 1
            pos += n
            if n < len(child.key):
                self.split(child, n)
                break
            node = child
            if node.state:
                best, best_node = pos, node
        return best, pos, best_node

    def insert(self, tokens, locked):
        node, pos = self.root, 0
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                child = node.children[tokens[pos]] = Node(tuple(tokens[pos:]), node)
            n = 0
            while n < len(child.key) and pos + n < len(tokens) and child.key[n] == tokens[pos + n]:
                n += 1
            pos += n
            node = self.split(child, n) if n < len(child.key) else child
        node.state = True
        self.trim(node, locked)
        return node

    def trim(self, tail, locked):
        """一条路径最多留 cap 份状态；末端、分叉处和被锁住的节点除外。"""
        holders, node = [], tail
        while node is not self.root:
            if node.state:
                holders.append(node)
            node = node.parent
        excess = len(holders) - self.cap
        for node in reversed(holders):
            if excess <= 0 or node is tail:
                break
            if node is locked or len(node.children) != 1:
                continue
            node.state = False
            excess -= 1

    def states(self):
        out, stack = [], [self.root]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if node.state:
                out.append(node.depth())
        return sorted(out)

    def shape(self):
        """每个节点的 (起点, 终点, 有没有状态)。"""
        out, stack = [], list(self.root.children.values())
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            out.append((node.depth() - len(node.key), node.depth(), node.state))
        return sorted(out)


def run(tree, prompt, output):
    """prompt、output：token 序列。返回 (命中, KV 相同, 重新计算, 分叉处的检查点, 结束时的检查点)。"""
    hit, kv, locked = tree.match(prompt[:-1])
    branch = kv // GRID * GRID
    branch = branch if hit < branch < len(prompt) else None
    extend = len(prompt) - hit
    last = hit + extend // GRID * GRID if extend >= GRID else None
    if branch is not None and extend >= GRID:       # 这次前向改在分叉处存，算完就登记
        locked = tree.insert(prompt[:branch], locked)
        last = None
    total = len(prompt) + len(output) - 1           # 最后选出的 token 没有送进模型
    crossed = total // TRACK * TRACK
    if crossed > len(prompt):
        last = crossed
    if last:
        tree.insert((prompt + output)[:last], locked)
    return hit, kv, extend, branch, last


def seq(tag, n):
    return [(tag, i) for i in range(n)]


def demo(cap=1):
    tree = Tree(cap)
    a, ao = seq("a", 1000), seq("ao", 100)
    b, bo = a + ao + seq("b", 200), seq("bo", 50)
    c, co = a[:500] + seq("c", 300), seq("co", 100)
    d, do = a[:500] + seq("d", 300), seq("do", 100)
    e, eo = d + do + seq("e", 200), seq("eo", 50)       # D 的下一轮
    rows, shapes = [], []
    for name, p, o in (("A", a, ao), ("B", b, bo), ("C", c, co), ("D", d, do), ("E", e, eo)):
        rows.append((name, len(p), *run(tree, p, o), tree.states()))
        shapes.append(tree.shape())
    return rows, shapes


def window_match(segments, window):
    """segments：从根开始的 [(长度, 窗口 KV 是否还在)]。返回可以命中的长度。"""
    run_len, pos, best = float("inf"), 0, 0
    for length, alive in segments:
        pos += length
        run_len = run_len + length if alive else 0
        if alive and run_len >= window:
            best = pos
    return best


def report():
    print("请求 prompt 命中 KV相同 计算 分叉处 结束时 树上的状态")
    rows, shapes = demo()
    for row in rows:
        print(*row)
    print("D 之后的树（起点, 终点, 有状态）：", *shapes[3])
    print("一份状态相当于多少个 token 的 KV：", 19537920 // 12288)
    for segs in ([(12, False), (8, True)], [(12, False), (3, True)], [(5, True)]):
        print("窗口 8，各段", segs, "命中", window_match(segs, 8))


def self_test():
    rows, shapes = demo()
    assert rows[:4] == [
        ("A", 1000, 0, 0, 1000, None, 1024, [1024]),
        ("B", 1300, 1024, 1024, 276, None, 1280, [1024, 1280]),
        ("C", 800, 0, 500, 800, 448, None, [448, 1024, 1280]),
        ("D", 800, 448, 500, 352, None, 768, [448, 768, 1024, 1280]),
    ], rows
    assert shapes[3] == [(0, 448, True), (448, 500, False), (500, 768, True),
                         (500, 1024, True), (1024, 1280, True)], shapes[3]
    # D 的下一轮命中 768、锁住 768；448 没有人锁，又只有一个孩子，状态被清掉。
    assert rows[4][:4] == ("E", 1100, 768, 768) and 448 not in rows[4][-1], rows[4]
    assert 19537920 // 12288 == 1590
    assert window_match([(12, False), (8, True)], 8) == 20
    assert window_match([(12, False), (3, True)], 8) == 0
    assert window_match([(5, True)], 8) == 5
    print("OK: state checkpoints, branching point and sliding-window match checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
