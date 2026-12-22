"""第 13 章的推演：把 event_loop_normal 的组批规则搬到普通 Python 列表上，逐轮打印状态。

规则取自 SGLang v1.0.0 的 python/sglang/srt/managers/scheduler.py：
- get_next_batch_to_run：先并入上一轮的预填充批次，再过滤已结束的请求，
  能预填充就预填充，否则解码；
- _get_new_batch_prefill_raw：batch_is_full 与“还能再收几条”的判断；
- process_batch_result：追加输出、判断结束、释放。
简化：没有前缀缓存、分块、撤回和重叠调度，请求只因长度用尽而结束；token 用计数代替。
只用 Python 标准库。
"""
import argparse


class Req:
    def __init__(self, name, prompt, max_new, arrive):
        self.name, self.prompt, self.max_new, self.arrive = name, prompt, max_new, arrive
        self.output = 0        # 已经选出的 token 数
        self.kv = 0            # 占用的 KV 槽位数
        self.owner = None      # 所在的列表名，对应 owner_list

    def finished(self):
        return self.output >= self.max_new

    def __repr__(self):
        return self.name


class Batch:
    def __init__(self, reqs, mode=None):
        self.reqs, self.mode, self.full = reqs, mode, False


class Loop:
    def __init__(self, reqs, max_running):
        self.arrivals, self.max_running = reqs, max_running
        self.waiting, self.running, self.last = [], Batch([]), None

    def next_batch(self):
        running, last = self.running, self.last
        if last is not None and last.mode == "预填充":
            before = len(last.reqs)
            last.reqs = [r for r in last.reqs if not r.finished()]
            if len(last.reqs) < before:
                running.full = False
            for r in last.reqs:
                r.owner = "running_reqs"
            if last.reqs:
                if running.reqs:
                    running.reqs = running.reqs + last.reqs
                else:
                    running = last
        before = len(running.reqs)
        running.reqs = [r for r in running.reqs if not r.finished()]
        if len(running.reqs) < before:
            running.full = False
        self.running = running

        new = self.new_prefill(running)
        if new is not None:
            return new
        if running.reqs:
            running.mode = "解码"
            for r in running.reqs:
                r.kv += 1
            return running
        return None

    def new_prefill(self, running):
        if not running.reqs:
            running.full = False
        if running.full or not self.waiting:
            return None
        room = self.max_running - len(running.reqs)
        if room <= 0:
            running.full = True
            return None
        picked, self.waiting = self.waiting[:room], self.waiting[room:]
        if self.waiting:
            running.full = True
        for r in picked:
            r.owner, r.kv = "prefill_launched_reqs", r.prompt
        return Batch(picked, "预填充")

    def step(self, t):
        for r in self.arrivals:
            if r.arrive == t:
                r.owner = "waiting_queue"
                self.waiting.append(r)
        batch = self.next_batch()
        row = {"轮": t, "模式": "空闲", "批次": [], "等待": list(self.waiting),
               "running_batch": list(self.running.reqs), "已满": self.running.full,
               "结束": [], "KV": 0}
        if batch is not None:
            row.update({"模式": batch.mode, "批次": list(batch.reqs)})
            for r in batch.reqs:
                r.output += 1
                if r.finished():
                    r.owner, r.kv = None, 0
                    row["结束"].append(r)
        row["KV"] = sum(r.kv for r in self.arrivals)
        self.last = batch
        self.check()
        return row

    def check(self):
        """每条未结束的已到达请求恰好属于一个列表；结束的请求不占槽位。"""
        for r in self.waiting:
            assert r.owner == "waiting_queue"
        for r in self.running.reqs:
            assert r.finished() or r.owner == "running_reqs"
        for r in self.arrivals:
            if r.finished():
                assert r.owner is None and r.kv == 0


def trace():
    reqs = [Req("A", 3, 3, 1), Req("B", 2, 2, 1), Req("C", 4, 2, 2)]
    loop = Loop(reqs, max_running=2)
    return [loop.step(t) for t in range(1, 6)]


def show(rows):
    for r in rows:
        print(f"第 {r['轮']} 轮 {r['模式']} {r['批次']}  running_batch={r['running_batch']} "
              f"等待={r['等待']} 已满={r['已满']} 结束={r['结束']} 轮末 KV={r['KV']}")


def self_test():
    rows = trace()
    got = [(r["模式"], "".join(map(str, r["批次"])), "".join(map(str, r["running_batch"])),
            "".join(map(str, r["等待"])), r["已满"], "".join(map(str, r["结束"])), r["KV"])
           for r in rows]
    assert got == [
        ("预填充", "AB", "", "", False, "", 5),
        ("解码", "AB", "AB", "C", True, "B", 4),
        ("预填充", "C", "A", "", False, "", 8),
        ("解码", "AC", "AC", "", False, "AC", 0),
        ("空闲", "", "", "", False, "", 0),
    ], got
    print("OK: event loop trace, membership and release checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        show(trace())
