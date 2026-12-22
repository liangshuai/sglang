"""第 22 章的推演：录制与重放、批大小的分档与填充，以及可断开的图。

规则取自 SGLang v1.0.0：
- python/sglang/srt/arg_groups/cuda_graph_hook.py 的两个 generate_*_cuda_graph_batch_sizes；
- python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py 的 _pad_to_bucket；
- python/sglang/srt/model_executor/cuda_graph_buffer_registry.py 的填充规则；
- python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py 的两倍上限；
- python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/ 的分段录制。
录制用普通 Python 函数和列表模拟，只说明“记住的是地址”这件事，不涉及显卡。只用标准库。
"""
import argparse
import bisect


def decode_buckets(max_bs):
    """没有推测解码、允许填充时的解码档位。"""
    sizes = [1, 2, 4, 8, 12, *range(16, 257, 8), *range(272, 512, 16), *range(512, max_bs + 1, 32)]
    sizes = [n for n in sizes if n <= max_bs]
    return sizes if max_bs in sizes else sizes + [max_bs]


def prefill_buckets(max_tokens):
    sizes = [*range(4, 33, 4), *range(48, 257, 16), *range(288, 513, 32), *range(576, 1025, 64),
             *range(1280, 4097, 256), *range(4608, max_tokens + 1, 512)]
    return [n for n in sizes if n <= max_tokens]


def pad_to_bucket(size, buckets):
    assert size <= buckets[-1]
    return buckets[bisect.bisect_left(buckets, size)]


def prefill_bucket_or_eager(num_tokens, buckets, factor=2):
    """返回档位；超过最大档或填充超过两倍时返回 None，走逐个启动的路径。"""
    if num_tokens > buckets[-1]:
        return None
    bucket = pad_to_bucket(num_tokens, buckets)
    return None if bucket > num_tokens * factor else bucket


# 字段 -> 尾部的填充值；None 表示不重置（input_ids 的尾部留着上一次的内容）
PAD = {"input_ids": None, "positions": 0, "out_cache_loc": 0, "req_pool_indices": 0, "seq_lens": 1}


def fill(buffers, batch, raw, padded):
    for name, value in PAD.items():
        if value is not None:
            buffers[name][raw:padded] = [value] * (padded - raw)
        buffers[name][:raw] = batch[name]
    return {name: buffers[name][:padded] for name in PAD}


class Graph:
    """录制：执行一遍，同时记下每次启动的函数和它读写的列表对象。"""

    def __init__(self):
        self.segments, self.breaks = [[]], []

    def launch(self, kernel, *args):
        self.segments[-1].append((kernel, args))
        kernel(*args)

    def eager(self, fn, *args):
        """断点：结束这一段，记下函数但不执行，再开始新的一段。"""
        self.breaks.append((fn, args))
        self.segments.append([])

    def replay(self):
        """返回 CPU 发起的次数：每段一次，每个断点一次。"""
        calls = 0
        for i, segment in enumerate(self.segments):
            calls += 1
            for kernel, args in segment:
                kernel(*args)
            if i < len(self.breaks):
                fn, args = self.breaks[i]
                fn(*args)
                calls += 1
        return calls


def add_one(src, dst):
    dst[:] = [x + 1 for x in src]


def double(src, dst):
    dst[:] = [x * 2 for x in src]


def address_demo():
    x, mid, out = [1, 2], [0, 0], [0, 0]
    graph = Graph()
    graph.launch(add_one, x, mid)
    graph.launch(double, mid, out)
    recorded = list(out)
    x[:] = [10, 20]             # 改内容：重放看得到
    graph.replay()
    in_place = list(out)
    x = [100, 200]              # 换一个列表：图里记的还是原来那个
    graph.replay()
    return recorded, in_place, list(out)


def breakable_demo(layers=24):
    """每层：图里的一段（归一化与投影）、断点处的注意力、图里的一段（MLP）。"""
    graph, state, length = Graph(), [1], {"n": 1}

    def attention(buf):
        buf[0] += length["n"]   # 断点里能读到这一批真实的长度

    for _ in range(layers):
        graph.launch(double, state, state)
        graph.eager(attention, state)
        graph.launch(add_one, state, state)
    return len(graph.segments), len(graph.breaks), graph.replay()


BATCH = {"input_ids": [16, 26, 37], "positions": [5, 5, 6], "out_cache_loc": [30, 31, 32],
         "req_pool_indices": [1, 2, 3], "seq_lens": [6, 6, 7]}


def main():
    decode, prefill = decode_buckets(256), prefill_buckets(8192)
    print("解码档位，上限 256：", len(decode), "档", decode[:8], "…", decode[-3:])
    print("预填充档位，上限 8192：", len(prefill), "档", prefill[:10], "…", prefill[-3:])
    bs = pad_to_bucket(3, decode)
    buffers = {name: [9] * 8 for name in PAD}   # 9 代表上一次重放留下的内容
    print(f"3 条请求填到 {bs}：")
    for name, value in fill(buffers, BATCH, 3, bs).items():
        print(f"  {name:<17}{value}")
    for n in (1, 2, 10, 33, 4100, 9000):
        got = prefill_bucket_or_eager(n, prefill)
        print(f"预填充 {n} 个 token：", f"用 {got} 这一档" if got else "不重放")
    print("录制时、改内容后重放、换对象后重放：", *address_demo())
    print("24 个断点的图：段数、断点数、发起次数", breakable_demo())


def self_test():
    decode, prefill = decode_buckets(256), prefill_buckets(8192)
    assert len(decode) == 36 and decode[:6] == [1, 2, 4, 8, 12, 16] and decode[-1] == 256
    assert decode_buckets(100)[-3:] == [88, 96, 100]
    assert len(prefill) == 58 and prefill[-1] == 8192
    assert pad_to_bucket(3, decode) == 4 and pad_to_bucket(17, decode) == 24
    assert prefill_bucket_or_eager(10, prefill) == 12
    assert [n for n in range(1, 8193) if prefill_bucket_or_eager(n, prefill) is None] == [1]
    assert prefill_bucket_or_eager(9000, prefill) is None
    buffers = {name: [9] * 8 for name in PAD}
    view = fill(buffers, BATCH, 3, 4)
    assert view["seq_lens"] == [6, 6, 7, 1] and view["req_pool_indices"] == [1, 2, 3, 0]
    assert view["out_cache_loc"] == [30, 31, 32, 0] and view["input_ids"] == [16, 26, 37, 9]
    assert address_demo() == ([4, 6], [22, 42], [22, 42])
    assert breakable_demo() == (25, 24, 49)
    print("22_cuda_graph: ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    self_test() if parser.parse_args().self_test else main()
