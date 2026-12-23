"""第 37 章的手算：从时间戳拆出首字时间、从直方图读分位数、从计数器算一段时间内的命中率。

对照 SGLang v1.0.0：
- python/sglang/srt/observability/req_time_stats.py 的 compute_ttft_breakdown 与 get_time_per_output_token；
- python/sglang/srt/observability/metrics_collector.py 的 time_to_first_token_seconds、
  prefill_effective_tokens_total。
时间与计数是演示用的。只用 Python 标准库。
"""
import argparse


def ttft_phases(received, forward_entry, prefill_finished, queue_time, ttft):
    before = forward_entry - received - queue_time
    prefill = prefill_finished - forward_entry
    return {"before_queue": before, "queue_time": queue_time, "prefill_latency": prefill,
            "after_prefill": ttft - (prefill_finished - received)}


def tpot(first, finished, tokens):
    return (finished - first) / (tokens - 1) if tokens > 1 else None


def quantile_bucket(buckets, q):
    """buckets 是 [(上界, 累计个数)]，返回分位数落在哪个区间。"""
    need, low = q * buckets[-1][1], 0.0
    for bound, count in buckets:
        if count >= need:
            return low, bound
        low = bound


def window_hit_rate(before, after):
    d = {k: after[k] - before[k] for k in after}
    return sum(v for k, v in d.items() if k.endswith("_hit")) / sum(d.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    ms = ttft_phases(0, 412, 492, 400, 500)
    hist = [(0.1, 20), (0.2, 60), (0.4, 85), (0.6, 92), (0.8, 98), (1, 100)]
    t0 = {"input": 100000, "device_hit": 300000}
    t1 = {"input": 190000, "device_hit": 310000}
    if args.self_test:
        assert ms == {"before_queue": 12, "queue_time": 400, "prefill_latency": 80, "after_prefill": 8}
        assert sum(ms.values()) == 500
        assert quantile_bucket(hist, 0.5) == (0.1, 0.2) and quantile_bucket(hist, 0.9) == (0.4, 0.6)
        assert round(window_hit_rate(t0, t1), 2) == 0.1 and round(310000 / 500000, 2) == 0.62
        assert tpot(0.5, 2.5, 101) == 0.02
        print("37_read_metrics: ok")
        return
    print("首字 500 毫秒拆成：", ms)
    print("中位数在", quantile_bucket(hist, 0.5), "秒，90 分位在", quantile_bucket(hist, 0.9), "秒")
    print("启动以来的命中率 0.62，最近一段：", window_hit_rate(t0, t1))
    print("101 个 token、首字 0.5 秒、结束 2.5 秒：每 token", tpot(0.5, 2.5, 101), "秒")


if __name__ == "__main__":
    main()
