"""第 8 章的手算：注意力的打分、softmax、因果遮罩、分组查询、分段 softmax 的合并，
以及 KV 池按槽位号读写的样子。

公式照抄 SGLang v1.0.0 里两处实现：
- python/sglang/kernels/ops/attention/decode_attention.py 的 _fwd_kernel_stage1 与
  _fwd_kernel_stage2（逐块更新最大值和分母，再按对数分母合并各段）；
- python/sglang/srt/layers/attention/torch_native_backend.py（按 req_to_token 取出一条
  请求的 K、V，有前缀时把查询放到前缀之后再用因果遮罩）。
只用 Python 标准库，不需要 GPU 或下载模型。
"""
import argparse
import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def attend(q, keys, values, scale):
    """一个查询对一组键值做注意力：先打分，再 softmax，再按权重加权求和。"""
    scores = [dot(q, k) * scale for k in keys]
    m = max(scores)
    p = [math.exp(s - m) for s in scores]
    total = sum(p)
    weights = [x / total for x in p]
    out = [sum(w * v[d] for w, v in zip(weights, values)) for d in range(len(values[0]))]
    return out, weights


def attend_online(q, keys, values, scale, block):
    """_fwd_kernel_stage1 的做法：按块读键值，边读边更新最大值 e_max 与分母 e_sum。"""
    e_max, e_sum = -math.inf, 0.0
    acc = [0.0] * len(values[0])
    for start in range(0, len(keys), block):
        ks, vs = keys[start:start + block], values[start:start + block]
        qk = [dot(q, k) * scale for k in ks]
        n_e_max = max(max(qk), e_max)
        re_scale = math.exp(e_max - n_e_max)
        p = [math.exp(s - n_e_max) for s in qk]
        acc = [a * re_scale + sum(pi * v[d] for pi, v in zip(p, vs)) for d, a in enumerate(acc)]
        e_sum = e_sum * re_scale + sum(p)
        e_max = n_e_max
    return [a / e_sum for a in acc], e_max + math.log(e_sum)


def merge_splits(parts):
    """_fwd_kernel_stage2 的做法：每段给出 (该段输出, 该段的对数分母)，按对数分母加权合并。"""
    e_max, e_sum = -math.inf, 0.0
    acc = [0.0] * len(parts[0][0])
    for out, lse in parts:
        n_e_max = max(lse, e_max)
        old_scale = math.exp(e_max - n_e_max)
        w = math.exp(lse - n_e_max)
        acc = [a * old_scale + w * o for a, o in zip(acc, out)]
        e_sum = e_sum * old_scale + w
        e_max = n_e_max
    return [a / e_sum for a in acc]


def causal_allowed(q_pos, k_pos):
    """torch_native_backend._make_sliding_window_mask 去掉窗口条件后剩下的那一半。"""
    return k_pos <= q_pos


def kv_head_of(q_head, num_q_heads=8, num_kv_heads=2):
    """decode_attention.py：cur_kv_head = cur_head // kv_group_num。"""
    return q_head // (num_q_heads // num_kv_heads)


def report():
    q = [1.0, 0.0]
    keys = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    values = [[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]
    out, w = attend(q, keys, values, scale=1.0)
    print("权重", [round(x, 4) for x in w], "输出", [round(x, 4) for x in out])
    print("Qwen3.5-0.8B 全注意力层：缩放", 256 ** -0.5, "；查询头 0..7 对应键值头",
          [kv_head_of(h) for h in range(8)])


def self_test():
    q = [1.0, 0.0]
    keys = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    values = [[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]
    out, w = attend(q, keys, values, scale=1.0)
    assert [round(x, 4) for x in w] == [0.4223, 0.1554, 0.4223]
    assert [round(x, 4) for x in out] == [6.3348, 3.6652]
    assert abs(sum(w) - 1) < 1e-12

    # 逐块更新与一次性 softmax 结果相同。
    import random
    rnd = random.Random(0)
    keys = [[rnd.uniform(-3, 3) for _ in range(4)] for _ in range(11)]
    values = [[rnd.uniform(-3, 3) for _ in range(4)] for _ in range(11)]
    q = [rnd.uniform(-3, 3) for _ in range(4)]
    ref, _ = attend(q, keys, values, scale=0.5)
    online, _ = attend_online(q, keys, values, scale=0.5, block=3)
    assert all(abs(a - b) < 1e-12 for a, b in zip(ref, online))

    # 把键值分成三段各算一遍，再按对数分母合并，结果仍相同。
    parts = [attend_online(q, keys[s:e], values[s:e], 0.5, block=2) for s, e in [(0, 4), (4, 8), (8, 11)]]
    merged = merge_splits(parts)
    assert all(abs(a - b) < 1e-12 for a, b in zip(ref, merged))

    # 因果遮罩：位置 2 的查询只看位置 0、1、2。
    assert [k for k in range(5) if causal_allowed(2, k)] == [0, 1, 2]

    # 有前缀时，把 3 个新查询放在长度 5 的序列的位置 2、3、4 上，再用因果遮罩，
    # 等于每个新 token 只看自己和它之前的全部 token。
    prefix, seq_len = 2, 5
    for i in range(seq_len - prefix):
        pos = prefix + i
        assert [k for k in range(seq_len) if causal_allowed(pos, k)] == list(range(pos + 1))

    # 分组查询：8 个查询头，每 4 个共用一个键值头。
    assert [kv_head_of(h) for h in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert 256 ** -0.5 == 0.0625

    # KV 池按槽位号读写：一条请求的 token 可以落在不连续的槽位上。
    pool_k = [None] * 16
    req_to_token = [[0] * 8 for _ in range(3)]
    out_cache_loc = [9, 3, 12]           # 这一轮分给 3 个新 token 的槽位
    for loc, kvec in zip(out_cache_loc, ["k0", "k1", "k2"]):
        pool_k[loc] = kvec               # set_kv_buffer：k_cache[loc] = k
    req_to_token[1][:3] = out_cache_loc  # 这条请求占第 1 行
    seq_len = 3
    assert [pool_k[s] for s in req_to_token[1][:seq_len]] == ["k0", "k1", "k2"]
    print("OK: softmax, online softmax, split merge, causal mask, prefix, GQA and KV slots checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
