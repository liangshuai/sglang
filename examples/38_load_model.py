"""第 38 章的演示：一个极简的服务模型，看到达速率越过容量时首字时间与吞吐怎样变化。

这不是对 SGLang 的性能预测。模型只有三条规则：同时最多运行 8 条请求；每一步 20 毫秒，
每条运行中的请求得到 1 个 token；每条请求要 50 个 token。容量因此是 8 / (50 × 0.02) = 8 条/秒。

对照 SGLang v1.0.0：
- python/sglang/benchmark/serving.py 的 get_request（泊松到达）与 --max-concurrency；
- python/sglang/benchmark/goodput.py 的 calculate_goodput。
只用 Python 标准库。
"""
import argparse
import random

SLOTS, STEP, TOKENS = 8, 0.02, 50


def simulate(arrivals, limit=None):
    """返回每条请求的 (到达, 首字, 结束)，被拒绝的是 None。limit 是等待队列上限。"""
    t, i, queue, running, done = 0.0, 0, [], {}, [None] * len(arrivals)
    while i < len(arrivals) or queue or running:
        if not queue and not running and i < len(arrivals):
            t = max(t, arrivals[i])
        while i < len(arrivals) and arrivals[i] <= t:
            if limit is None or len(queue) < limit:
                queue.append(i)
            i += 1
        while queue and len(running) < SLOTS:
            running[queue.pop(0)] = [0, 0.0]
        t += STEP
        for r in list(running):
            state = running[r]
            state[0] += 1
            if state[0] == 1:
                state[1] = t
            if state[0] == TOKENS:
                done[r] = (arrivals[r], state[1], t)
                del running[r]
    return done


def poisson(rate, n, seed=0):
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate)
    return out


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def report(done, slo=0.5):
    ok = [d for d in done if d]
    ttft = [d[1] - d[0] for d in ok]
    span = max(d[2] for d in ok) - min(d[0] for d in ok)
    return {"p50": round(percentile(ttft, 0.5), 2), "p99": round(percentile(ttft, 0.99), 2),
            "throughput": round(len(ok) / span, 2),
            "goodput": round(sum(x <= slo for x in ttft) / span, 2),
            "failed": len(done) - len(ok)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    rows = {rate: report(simulate(poisson(rate, 1000))) for rate in (4, 6, 7, 8, 10)}
    capped = report(simulate(poisson(10, 1000), limit=4))
    if args.self_test:
        assert SLOTS / (TOKENS * STEP) == 8
        assert rows[4]["p99"] < 0.5 < rows[8]["p99"] < rows[10]["p99"]
        assert rows[10]["throughput"] <= 8 and rows[10]["goodput"] < rows[6]["goodput"]
        assert capped["goodput"] > rows[10]["goodput"] and capped["failed"] > 0
        assert report(simulate([0.0] * 1000))["throughput"] == 8.0
        print("38_load_model: ok")
        return
    for rate, row in rows.items():
        print(f"到达 {rate} 条/秒：", row)
    print("到达 10 条/秒，排队上限 4：", capped)
    print("1000 条同时到达：", report(simulate([0.0] * 1000)))


if __name__ == "__main__":
    main()
