"""第 15 章的推演：一棵小前缀树的匹配、分裂、登记、加锁和逐出。

规则照搬 SGLang v1.0.0 的 python/sglang/srt/mem_cache/radix_cache.py（RadixCache），
槽位的取还照搬 mem_cache/allocator/token.py（页大小 1 时先取列表开头，归还接到末尾）。
时间戳换成了递增的计数。编号是演示用的，不是分词结果。只用 Python 标准库。
"""
import argparse
import heapq

SYS = [10, 11, 12]                       # 三条请求共用的开头


class Node:
    def __init__(self, key, value, parent, now):
        self.key, self.value, self.parent = key, value, parent
        self.children, self.lock_ref, self.last_access, self.hits = {}, 0, now, 0


class Tree:
    def __init__(self, size, page_size=1):
        self.ps, self.now = page_size, 0
        self.free, self.size = list(range(1, size + 1)), size
        self.root = Node([], [], None, 0)
        self.root.lock_ref = 1

    # ---- 槽位 ----
    def alloc(self, n):
        assert n <= len(self.free)
        out, self.free = self.free[:n], self.free[n:]
        return out

    # ---- 树 ----
    def child_key(self, key):
        return tuple(key[:self.ps])

    def common(self, a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n // self.ps * self.ps

    def split(self, child, n):
        new = Node(child.key[:n], child.value[:n], child.parent, self.now)
        new.lock_ref, new.hits = child.lock_ref, child.hits
        child.parent.children[self.child_key(child.key)] = new
        child.key, child.value, child.parent = child.key[n:], child.value[n:], new
        new.children[self.child_key(child.key)] = child
        return new

    def walk(self, key):
        """沿树往下走，必要时分裂；返回最后的节点与走过的长度。"""
        self.now += 1
        node, done = self.root, 0
        while done < len(key) and self.child_key(key[done:]) in node.children:
            child = node.children[self.child_key(key[done:])]
            child.last_access = self.now
            n = self.common(child.key, key[done:])
            done += n
            if n < len(child.key):
                return self.split(child, n), done
            node = child
        return node, done

    def match(self, tokens):
        key = tokens[:len(tokens) - 1]           # 至少留一个 token 要算
        return self.walk(key[:len(key) // self.ps * self.ps])

    def insert(self, tokens, slots):
        tokens = tokens[:len(tokens) // self.ps * self.ps]
        node, done = self.walk(tokens)
        if done < len(tokens):
            new = Node(tokens[done:], slots[done:len(tokens)], node, self.now)
            node.children[self.child_key(new.key)] = new
            node = new
        return node, done

    def path(self, node):
        out = []
        while node is not self.root:
            out, node = node.value + out, node.parent
        return out

    def lock(self, node, step=1):
        while node is not self.root:
            node.lock_ref += step
            node = node.parent

    def nodes(self):
        stack, out = [self.root], []
        while stack:
            n = stack.pop()
            stack += list(n.children.values())
            if n is not self.root:
                out.append(n)
        return out

    def leaves(self):
        return [n for n in self.nodes() if not n.children and n.lock_ref == 0]

    def evict(self, n):
        heap = [(x.last_access, id(x), x) for x in self.leaves()]
        heapq.heapify(heap)
        gone = []
        while sum(len(x.key) for x in gone) < n and heap:
            _, _, x = heapq.heappop(heap)
            self.free += x.value
            del x.parent.children[self.child_key(x.key)]
            gone.append(x)
            p = x.parent
            if not p.children and p.lock_ref == 0:
                heapq.heappush(heap, (p.last_access, id(p), p))
        return gone

    def sizes(self):
        ev = sum(len(n.key) for n in self.nodes() if n.lock_ref == 0)
        return len(self.free), ev, sum(len(n.key) for n in self.nodes()) - ev


class Req:
    def __init__(self, tree, tokens):
        self.tree, self.tokens = tree, tokens
        self.node, hit = tree.match(tokens)
        self.protected = self.hit = hit
        tree.lock(self.node)
        self.row = tree.path(self.node) + tree.alloc(len(tokens) - hit)

    def checkpoint(self):
        t = self.tree
        node, matched = t.insert(self.tokens, self.row)
        dup = self.row[self.protected:matched]
        t.free += dup                            # 树里已有的那一份留下，自己的重复份归还
        path = t.path(node)
        self.row[:len(path)] = path
        t.lock(node)
        t.lock(self.node, -1)
        self.node, self.protected = node, len(path)
        return dup

    def finish(self, prompt_len):
        dup = self.checkpoint()
        self.tree.insert(self.tokens[:prompt_len], self.row)    # 在 prompt 末尾分裂
        self.tree.lock(self.node, -1)
        self.tree.free += self.row[self.protected:]
        return dup


def dump(tree):
    out = []

    def go(node, depth):
        for c in node.children.values():
            out.append("  " * depth + f"key={c.key} value={c.value} lock_ref={c.lock_ref}")
            go(c, depth + 1)
    go(tree.root, 1)
    return out


def run():
    tree, log = Tree(16), []

    def note(title):
        free, ev, prot = tree.sizes()
        assert free + ev + prot == tree.size or title.startswith("B、C 刚")
        log.append((title, dump(tree), free, ev, prot))
    a = Req(tree, SYS + [20, 21])
    a.checkpoint()
    a.tokens, a.row = a.tokens + [30], a.row + tree.alloc(1)
    a.finish(5)
    note("A 结束")
    b, c = Req(tree, SYS + [40, 41, 42]), Req(tree, SYS + [40, 41, 42])
    rows = (list(b.row), list(c.row))
    note("B、C 刚分到槽位")
    dup = (b.checkpoint(), c.checkpoint())
    note("B、C 预填充完成")
    gone = tree.evict(2)
    note("逐出 2 个 token")
    return tree, log, b, c, rows, dup, gone


def self_test():
    tree, log, b, c, rows, dup, gone = run()
    assert (b.hit, c.hit) == (3, 3)
    assert rows == ([1, 2, 3, 7, 8, 9], [1, 2, 3, 10, 11, 12]), rows
    assert dup == ([], [10, 11, 12]) and c.row == b.row == [1, 2, 3, 7, 8, 9]
    assert [n.key for n in gone] == [[30], [20, 21]]
    assert [x[2:] for x in log] == [(10, 6, 0), (4, 3, 3), (7, 3, 6), (10, 0, 6)], [x[2:] for x in log]
    # 页大小 4：公共前缀 6 个 token 只命中 4 个；不足一页的结尾不进树。
    t = Tree(16, 4)
    r = Req(t, list(range(1, 11)))
    r.checkpoint()
    assert r.protected == 8
    assert Req(t, [1, 2, 3, 4, 5, 6, 99, 98, 97]).hit == 4
    # 整条 prompt 都在树里时，仍留一个 token 要算。
    t = Tree(16)
    Req(t, [1, 2, 3]).checkpoint()
    assert Req(t, [1, 2, 3]).hit == 2
    print("OK: match, split, dedup, lock counts, eviction order and page alignment checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        for title, lines, free, ev, prot in run()[1]:
            print(f"{title}：空闲 {free}，可逐出 {ev}，被锁住 {prot}")
            print("\n".join(lines))
