"""第 17 章的推演：解码要不到槽位时撤回谁，撤回以后各处的数量怎样变化。

规则照搬 SGLang v1.0.0：
- python/sglang/srt/managers/schedule_batch.py 的 retract_decode、
  _get_decode_retraction_order 与 release_req；
- python/sglang/srt/managers/scheduler_components/new_token_ratio_tracker.py；
- python/sglang/srt/mem_cache/allocator/base.py 的 evict_to_free_tokens、max_new_tokens_for_memory。
- python/sglang/srt/mem_cache/common.py 的 release_kv_cache。
页大小 1，各请求的 prompt 互不相同。默认情形是只有全注意力 KV 的模型：prompt 都已登记进前缀树
并各成一个节点。另一种情形是 Qwen3.5 的默认配置：运行中的请求没有登记 prompt，也没有命中前缀。
这里只数 KV 槽位，不数状态槽位。
长度是演示用的。只用 Python 标准库。
"""
import argparse

STEPS = 20                      # SGLANG_RETRACT_DECODE_STEPS 的默认值


class Req:
    def __init__(self, name, prompt, output, max_new=1000, last_access=0):
        self.name, self.prompt, self.output = name, prompt, output
        self.max_new, self.last_access = max_new, last_access

    def own_kv(self):
        return self.output - 1  # 最后选出的 token 还没有写入 KV


def keep_order(reqs):
    """最该留下的排在前面；撤回时从末尾取。"""
    return sorted(reqs, key=lambda r: (r.output, -r.prompt), reverse=True)


class Pool:
    def __init__(self, free, cached=()):
        self.free, self.cached = free, list(cached)     # cached：没有锁的节点 (名字, 长度, 时间)

    def make_room(self, need):
        gone = []
        while self.free < need and self.cached:
            node = min(self.cached, key=lambda n: n[2])
            self.cached.remove(node)
            self.free += node[1]
            gone.append(node[0])
        return gone

    def fits(self, n):
        self.make_room(n)
        return self.free >= n


def retract(reqs, pool, in_tree=True):
    kept, out, log = keep_order(reqs), [], []
    first = True
    while first or not pool.fits(len(kept)):
        if len(kept) == 1:
            break
        first = False
        r = kept.pop()
        own = r.own_kv() + (0 if in_tree else r.prompt)
        pool.free += own                                # 请求自己拥有的部分直接归还，不进树
        if in_tree:
            pool.cached.append((r.name + " 的 prompt", r.prompt, r.last_access))
        gone = pool.make_room(len(kept) * STEPS)
        out.append(r)
        log.append((r.name, own, gone, pool.free))
    done, limit = sum(r.output for r in kept), sum(r.max_new for r in kept)
    ratio = min(1.0, (done + STEPS * len(kept)) / (limit + 1))
    return kept, out, log, ratio


def demo_reqs():
    return [Req("A", 1000, 300, last_access=5), Req("B", 200, 300, last_access=4),
            Req("C", 2000, 50, last_access=9), Req("D", 500, 50, last_access=8),
            Req("E", 300, 600, last_access=1)]


def max_new_for_memory(input_len, max_new, capacity, page=1):
    paged = -(-input_len // page) * page
    return max(0, min(max_new, capacity - paged - page - 1))


def report():
    print("留下的先后：", " ".join(r.name for r in keep_order(demo_reqs())))
    for title, in_tree in (("prompt 已登记（只有全注意力）", True), ("prompt 未登记（Qwen3.5 默认）", False)):
        kept, out, log, ratio = retract(demo_reqs(), Pool(3), in_tree)
        for name, own, gone, free in log:
            print(f"{title}：撤回 {name}，直接归还 {own} 个；逐出 {gone or '无'}；空闲 {free}")
    print("继续解码：", [r.name for r in kept], f"新的比例 {ratio:.4f}")
    c = out[0]
    print(f"{c.name} 重新预填充最多 {c.prompt + c.output} 个 token")


def self_test():
    assert [r.name for r in keep_order(demo_reqs())] == ["E", "B", "A", "D", "C"]
    kept, out, log, ratio = retract(demo_reqs(), Pool(3))
    assert log == [("C", 49, ["C 的 prompt"], 2052)], log
    assert abs(ratio - 1330 / 4001) < 1e-12
    kept, out, log, same = retract(demo_reqs(), Pool(3), in_tree=False)
    assert log == [("C", 2049, [], 2052)] and same == ratio, log
    assert max_new_for_memory(3000, 8000, 10_000) == 6998
    assert max_new_for_memory(9999, 100, 10_000) == 0
    print("OK: retraction order, freed slots, ratio and memory-bound output length checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
