"""第 36 章的手算：把 prompt 切块算链式哈希，看各个引擎命中多少，再按负载决定去哪里。

对照 SGLang v1.0.0：
- sgl-router/src/state/kv_events/hash.rs 的 compute_block_hashes；
- sgl-router/src/policies_reorg/cache_aware.rs 的 uncached_by_url；
- sgl-router/src/policies_reorg/affinity.rs 的 prefer_alternative。
token 编号与负载是演示用的。只用 Python 标准库。
"""
import argparse
import hashlib


def block_hashes(tokens, size):
    out, prior = [], b""
    for i in range(0, len(tokens), size):
        prior = hashlib.sha256(prior + b"".join(t.to_bytes(4, "little") for t in tokens[i:i + size])).digest()
        out.append(int.from_bytes(prior[:8], "big", signed=True))
    return out


def matched_blocks(query, held):
    n = 0
    while n < len(query) and query[n] in held:
        n += 1
    return n


def uncached(input_tokens, matched, query_blocks):
    return input_tokens - input_tokens * min(matched, query_blocks) // query_blocks


def take_alternative(a, b, factor=2.0, gap=1024):
    return max(a - b, 0) > gap and a > b * factor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    ask = block_hashes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4)
    a = set(block_hashes([1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23], 4))
    b = set(block_hashes([9, 9, 9, 9, 5, 6, 7, 8, 9, 10, 11, 12], 4))
    ua, ub = uncached(8000, 6, 8), uncached(8000, 1, 8)
    if args.self_test:
        assert [matched_blocks(ask, x) for x in (a, b)] == [2, 0]
        assert (ua, ub) == (2000, 7000)
        assert not take_alternative(5000 + ua, 0 + ub)
        assert take_alternative(20000 + ua, 0 + ub)
        # hash.rs 自己的测试里给出的值
        assert block_hashes([1, 2, 3, 4], 4) == [-3488128144981237669] and ask[0] == -3488128144981237669
        print("36_route: ok")
        return
    print("请求的块哈希：", ask)
    print("引擎 A、B 命中的块数：", [matched_blocks(ask, x) for x in (a, b)])
    print("8000 个 token，A 命中 6/8 块、B 命中 1/8 块，还要算：", ua, ub)
    for wait in (5000, 20000):
        go = "B" if take_alternative(wait + ua, ub) else "A"
        print(f"A 排队 {wait}、B 空闲：{wait + ua} 比 {ub}，选 {go}")


if __name__ == "__main__":
    main()
