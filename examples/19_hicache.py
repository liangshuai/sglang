"""第 19 章的推演：节点在 GPU 与主机内存之间的迁移、页哈希链、逐层装载的时间线。

规则取自 SGLang v1.0.0：
- python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py 的 evict_device_leaf、_is_device_leaf；
- python/sglang/srt/mem_cache/unified_radix_cache.py 的 _execute_and_commit_kv_backup、load_back；
- python/sglang/srt/mem_cache/cpp_utils/hash_binding.cpp 的 hash_page；
- python/sglang/srt/managers/cache_controller.py 的 LayerDoneCounter。
策略是 write_through，页大小 4，设备 16 个槽位，主机 36 个。长度和时间单位是演示用的。
没有搬动真正的 KV，也没有状态槽位和输出部分。只用 Python 标准库。
"""
import argparse
import hashlib
import struct

PAGE = 4


class Node:
    def __init__(self, name, length, parent):
        self.name, self.length, self.parent = name, length, parent
        self.device = self.host = False
        self.time = 0


class Cache:
    def __init__(self, device=16, host_ratio=2):
        self.device_free, self.clock, self.nodes = device, 0, {}
        self.host_free = (device * host_ratio // PAGE + 1) * PAGE   # 比例之外多一页

    def evict_device(self, need, keep):
        """从设备叶子开始降级；keep 是被锁住的路径。"""
        moved = []
        while self.device_free < need:
            leaves = [n for n in self.nodes.values() if n.device and n not in keep and not any(
                c.device for c in self.nodes.values() if c.parent is n)]
            n = min(leaves, key=lambda x: x.time)
            assert n.host                       # write_through：早已有备份，不用再拷
            n.device = False
            self.device_free += n.length
            moved.append(n.name)
        return moved

    def run(self, path):
        """path：[(节点名, 长度), ...]。返回 (设备命中, 主机命中, 重新计算, 被降级的节点)。"""
        self.clock += 1
        nodes, parent = [], None
        for name, length in path:
            parent = self.nodes.setdefault(name, Node(name, length, parent))
            parent.time = self.clock
            nodes.append(parent)
        on_device = [n for n in nodes if n.device]
        on_host = [n for n in nodes if not n.device and n.host]
        new = [n for n in nodes if not n.device and not n.host]
        size = lambda ns: sum(n.length for n in ns)
        moved = self.evict_device(size(on_host) + size(new), nodes)
        for n in on_host + new:
            n.device = True
            self.device_free -= n.length
        for n in new:                           # 算完登记进树，立即备份
            n.host = True
            self.host_free -= n.length
        return size(on_device), size(on_host), size(new), moved


def page_hashes(tokens, prior=None):
    out = []
    for i in range(0, len(tokens) // PAGE * PAGE, PAGE):
        page = struct.pack(f"<{PAGE}I", *tokens[i:i + PAGE])
        out.append(hashlib.sha256((bytes.fromhex(prior) if prior else b"") + page).hexdigest())
        prior = out[-1]
    return out


def layer_timeline(layers, load, compute, overlap):
    """返回每一层前向的 (开始, 结束)。"""
    done = [load * (i + 1) for i in range(layers)]
    t, spans = 0 if overlap else done[-1], []
    for i in range(layers):
        start = max(t, done[i])
        t = start + compute
        spans.append((start, t))
    return spans


STEPS = [("X", [("S", 4), ("x", 8)]), ("Y", [("S", 4), ("y", 8)]),
         ("X 再来", [("S", 4), ("x", 8), ("x2", 4)])]


def report():
    cache = Cache()
    print("主机池", cache.host_free, "个槽位")
    for name, path in STEPS:
        d, h, new, moved = cache.run(path)
        print(f"{name}：设备命中 {d}，主机命中 {h}，计算 {new}，降级 {moved or '无'}；"
              f"设备空闲 {cache.device_free}，主机空闲 {cache.host_free}")
    a, b = [10, 11, 12, 13, 20, 21, 22, 23], [10, 11, 12, 13, 30, 21, 22, 23]
    for t in (a, b):
        print(t, [h[:8] for h in page_hashes(t)])
    print("先装完再算", layer_timeline(4, 1, 2, False))
    print("逐层交错  ", layer_timeline(4, 1, 2, True))


def self_test():
    cache = Cache()
    assert cache.host_free == 36
    got = [cache.run(path) + (cache.device_free, cache.host_free) for _, path in STEPS]
    assert got == [(0, 0, 12, [], 4, 24), (4, 0, 8, ["x"], 4, 16), (4, 8, 4, ["y"], 0, 12)], got
    a = page_hashes([10, 11, 12, 13, 20, 21, 22, 23])
    b = page_hashes([10, 11, 12, 13, 30, 21, 22, 23])
    assert a[0] == b[0] and a[1] != b[1]
    assert page_hashes([20, 21, 22, 23], a[0]) == a[1:]
    assert page_hashes([20, 21, 22, 23]) != a[1:]
    assert layer_timeline(4, 1, 2, False)[-1][1] == 12
    assert layer_timeline(4, 1, 2, True)[-1][1] == 9
    assert layer_timeline(4, 3, 2, True)[-1][1] == 14
    print("OK: tier migration, page hash chain and layer-wise load timeline checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
