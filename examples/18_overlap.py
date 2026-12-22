"""第 18 章的推演：普通循环与重叠循环的时间线，以及重叠时请求结束前后的几轮。

顺序照搬 SGLang v1.0.0 的 python/sglang/srt/managers/scheduler.py：
event_loop_normal、event_loop_overlap、_reqs_finishing_inflight、still_in_batch。
时间单位和 token 都是演示用的，没有运行模型。只用 Python 标准库。
"""
import argparse


def timeline(steps, sched, gpu, proc, overlap):
    """返回每次前向在 GPU 上的 (开始, 结束)。sched：收请求、组批、提交；proc：处理结果。"""
    cpu, spans = 0, []
    for i in range(steps):
        cpu += sched
        start = max(cpu, spans[-1][1]) if spans else cpu
        spans.append((start, start + gpu))
        if not overlap:
            cpu = spans[-1][1] + proc           # 等本轮算完，立即处理
        elif i > 0:
            cpu = max(cpu, spans[-2][1]) + proc  # 等上一轮算完，处理上一轮
    return spans


class Req:
    def __init__(self, name, prompt, tokens, max_new):
        self.name, self.prompt, self.tokens, self.max_new = name, prompt, tokens, max_new
        self.output, self.inflight, self.launched, self.slots = [], 0, 0, prompt
        self.done = False


def rounds(reqs, overlap):
    """每轮返回 (启动的请求, 处理结果时追加的 token, 丢弃的请求)。"""
    log, queue = [], []
    while True:
        batch = [r for r in reqs if not r.done and not (
            overlap and r.inflight > 0 and len(r.output) + 1 >= r.max_new)]
        if not batch and not queue:
            return log
        for r in batch:
            r.slots += 1 if r.launched else 0    # 预填充占 prompt 的槽位，解码每步再要一个
            r.launched += 1
            r.inflight += 1
        had_last = bool(queue)
        if batch:
            queue.append([(r, r.launched - 1) for r in batch])
        added, dropped = [], []
        if queue and (had_last or not overlap):
            for r, i in queue.pop(0):
                r.inflight -= 1
                if r.done:
                    dropped.append(r.name)
                    continue
                token = r.tokens[i]
                r.output.append(token)
                added.append(token)
                r.done = token == "<结束>" or len(r.output) >= r.max_new
        log.append(([r.name for r in batch], added, dropped))


def demo():
    return [Req("A", 3, ["a1", "a2", "a3"], 3), Req("B", 2, ["b1", "<结束>"], 10)]


def report():
    for gpu in (10, 2):
        for overlap in (False, True):
            spans = timeline(50, 2, gpu, 1, overlap)
            print(f"前向 {gpu}，{'重叠' if overlap else '普通'}：前三次 {spans[:3]}，"
                  f"稳定后每步 {spans[-1][0] - spans[-2][0]}")
    for overlap in (False, True):
        reqs = demo()
        print("重叠循环" if overlap else "普通循环")
        for i, (batch, added, dropped) in enumerate(rounds(reqs, overlap), 1):
            print(f"  第 {i} 轮 启动 {batch} 追加 {added} 丢弃 {dropped}")
        print("  槽位", {r.name: r.slots for r in reqs})


def self_test():
    assert timeline(3, 2, 10, 1, False) == [(2, 12), (15, 25), (28, 38)]
    assert timeline(3, 2, 10, 1, True) == [(2, 12), (12, 22), (22, 32)]
    for gpu in (1, 2, 3, 10):
        s = timeline(50, 2, gpu, 1, True)
        assert s[-1][0] - s[-2][0] == max(gpu, 3)
    reqs = demo()
    assert rounds(reqs, True) == [
        (["A", "B"], [], []),
        (["A", "B"], ["a1", "b1"], []),
        (["A", "B"], ["a2", "<结束>"], []),
        ([], ["a3"], ["B"]),
    ]
    assert {r.name: r.slots for r in reqs} == {"A": 5, "B": 4}
    reqs = demo()
    assert len(rounds(reqs, False)) == 3
    assert {r.name: r.slots for r in reqs} == {"A": 5, "B": 3}
    print("OK: overlap timeline, stale rows and finish-by-length skipping checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
