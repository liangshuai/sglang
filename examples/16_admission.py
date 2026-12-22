"""第 16 章的推演：一次预填充怎样按显存和 token 预算挑请求，长 prompt 怎样分块。

规则照搬 SGLang v1.0.0：
- python/sglang/srt/managers/schedule_policy.py 的 PrefillAdder（add_one_req、
  _select_prefill_admission、_add_chunked_req、_get_running_request_total_token_offset）；
- python/sglang/srt/mem_cache/prefill_budget.py 的 PrefillBudget；
- python/sglang/srt/managers/scheduler_components/new_token_ratio_tracker.py。
只算全注意力的 KV，页大小 1，不含状态槽位、撤回、抢占和推测解码。
请求的长度与池子的大小都是演示用的。只用 Python 标准库。
"""
import argparse

CLIP = 4096                       # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION 的默认值
INIT, MIN_FACTOR, STEPS, RETRACT_STEPS = 0.7, 0.14, 600, 20


class Req:
    def __init__(self, name, prompt, hit, max_new, output=0):
        self.name, self.prompt, self.prefix = name, prompt, hit
        self.max_new, self.output = max_new, output


def ratio_after(steps, conservativeness=1.0):
    init = min(INIT * conservativeness, 1.0)
    low = min(init * MIN_FACTOR, 1.0)
    return max(init - steps * (init - low) / STEPS, low)


def ratio_after_retract(reqs):
    done, limit = sum(r.output for r in reqs), sum(r.max_new for r in reqs)
    return min(1.0, (done + RETRACT_STEPS * len(reqs)) / (limit + 1))


def reserve_for_running(reqs, ratio):
    return sum(min(r.max_new - r.output, CLIP) * ratio for r in reqs)


def one_pass(room, running, ratio, waiting, chunk_size, chunked=None, page=1):
    """room 是空闲加可逐出的槽位数。返回 (本轮名单, 没算完的请求, 日志)。"""
    offset, rem, picked, log = reserve_for_running(running, ratio), chunk_size, [], []
    if chunked is not None:
        left = chunked.prompt - chunked.prefix
        n = min(left, rem, int(room - offset))
        picked.append((chunked.name, n))
        chunked.prefix += n
        done = n == left
        offset += n + page + (min(chunked.max_new, CLIP) if done else 0)
        rem -= n
        log.append(f"{chunked.name} 接着算 {n}")
        chunked = None if done else chunked
    for r in waiting:
        if rem <= 0:
            log.append(f"{r.name} 没有轮到：本轮 token 预算用完")
            break
        extend = r.prompt - r.prefix
        total = extend + min(r.max_new - r.output, CLIP) + page
        if not total < room - offset:
            log.append(f"{r.name} 放不下：要 {total}，剩 {room - offset:.0f}")
            break
        if extend > rem:
            if chunked is not None:
                log.append(f"{r.name} 没有轮到：已有一条没算完的请求")
                break
            n, chunked, new = rem, r, 0
        else:
            n, new = extend, min(r.max_new, CLIP)
        picked.append((r.name, n))
        r.prefix += n
        offset += n + page + new
        rem -= n
        log.append(f"{r.name} 收下：估计总共 {total}，本轮算 {n}")
        if room - offset <= 0:
            break
    return picked, chunked, log


def demo_running():
    return [Req(f"R{i}", 1000, 1000, 2000, output=500) for i in range(4)]


def demo():
    waiting = [Req("A", 3000, 0, 1000), Req("B", 6000, 2000, 500), Req("C", 800, 0, 200)]
    first, chunked, log1 = one_pass(20_000, demo_running(), 0.7, waiting, 4096)
    # 第二轮：A 已经在解码，等待队列里只剩 C；room 减去第一轮真正占用的槽位。
    room = 20_000 - sum(n for _, n in first)
    running = demo_running() + [Req("A", 3000, 3000, 1000, output=1)]
    second, left, log2 = one_pass(room, running, 0.7, [waiting[2]], 4096, chunked)
    return first, log1, second, left, log2


def demo_mixed():
    """--enable-mixed-chunk：解码行先占掉本轮的 token 预算，每条 1 个。"""
    waiting = [Req("A", 3000, 0, 1000), Req("B", 6000, 2000, 500), Req("C", 800, 0, 200)]
    first, chunked, _ = one_pass(20_000 - 4, demo_running(), 0.7, waiting, 4096 - 4)
    room = 20_000 - 4 - sum(n for _, n in first) - 5
    running = demo_running() + [Req("A", 3000, 3000, 1000, output=1)]
    second, left, _ = one_pass(room, running, 0.7, [], 4096 - 5, chunked)
    rest, _, _ = one_pass(room, running, 0.7, [waiting[2]], 4096 - 5 - second[0][1])
    return first, second + rest, left


def admitted(ratio):
    """同一个池子，比例不同时能收下几条 prompt 500、max_new_tokens 1000 的请求。"""
    waiting = [Req(f"W{i}", 500, 0, 1000) for i in range(20)]
    return len(one_pass(10_000, demo_running(), ratio, waiting, 8192)[0])


def self_test():
    assert abs(reserve_for_running(demo_running(), 0.7) - 4200) < 1e-6
    first, log1, second, left, _ = demo()
    assert first == [("A", 3000), ("B", 1096)] and second == [("B", 2904), ("C", 800)], (first, second)
    assert left is None and "C 没有轮到" in log1[-1]
    assert demo_mixed() == ([("A", 3000), ("B", 1092)], [("B", 2908), ("C", 800)], None), demo_mixed()
    assert abs(ratio_after(0) - 0.7) < 1e-9 and abs(ratio_after(600) - 0.098) < 1e-9
    assert abs(ratio_after(300) - 0.399) < 1e-9 and ratio_after(5000) == ratio_after(600)
    assert abs(ratio_after(0, 1.3) - 0.91) < 1e-9
    assert abs(ratio_after_retract(demo_running()) - 2080 / 8001) < 1e-9
    assert (admitted(1.0), admitted(0.7), admitted(0.098)) == (2, 3, 6), [admitted(x) for x in (1.0, 0.7, 0.098)]
    print("OK: admission budget, chunk continuation and new token ratio checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        first, log1, second, _, log2 = demo()
        print("第一轮", first, *log1, sep="\n  ")
        print("第二轮", second, *log2, sep="\n  ")
        print("混合批次", *demo_mixed()[:2], sep="\n  ")
        print("比例：", {s: round(ratio_after(s), 3) for s in (0, 300, 600)})
        print("4 条运行中的请求撤回时重新估计的比例：", round(ratio_after_retract(demo_running()), 3))
        print("能收下的条数：", {r: admitted(r) for r in (1.0, 0.7, 0.098)})
