"""第 34 章的手算：按专家归组并补齐，专家放到两张卡后的负载，以及加冗余副本之后的摆放。

对照 SGLang v1.0.0：
- python/sglang/srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py；
- python/sglang/srt/layers/moe/token_dispatcher/standard.py 的 _map_topk_ids_to_local_experts；
- python/sglang/srt/eplb/eplb_algorithms/deepseek.py 的 replicate_experts 与 balanced_packing。
4 个 token、4 个专家、每个 token 选 2 个，是演示用的。规格取自 Qwen3.5-35B-A3B 的配置文件。
只用 Python 标准库。
"""
import argparse

TOPK = [[2, 3], [0, 2], [2, 1], [3, 2]]
HIDDEN, INTER, EXPERTS, PER_TOK, LAYERS = 2048, 512, 256, 8, 40


def align(topk, experts, block):
    flat = [e for row in topk for e in row]
    pad, ids, blocks = len(flat), [], []
    for e in range(experts):
        mine = [i for i, x in enumerate(flat) if x == e]
        mine += [pad] * (-len(mine) % block)
        ids += mine
        blocks += [e] * (len(mine) // block)
    return ids, blocks


def local_ids(topk, rank, per_rank):
    return [[e - rank * per_rank if e // per_rank == rank else -1 for e in row] for row in topk]


def counts(topk, experts):
    return [sum(row.count(e) for row in topk) for e in range(experts)]


def replicate(weight, physical):
    phy, copies = list(range(len(weight))), [1] * len(weight)
    for _ in range(physical - len(weight)):
        share = [w / c for w, c in zip(weight, copies)]
        hot = share.index(max(share))
        phy.append(hot)
        copies[hot] += 1
    return phy, copies


def pack(loads, packs):
    room, total, items = len(loads) // packs, [0] * packs, [[] for _ in range(packs)]
    for i in sorted(range(len(loads)), key=lambda i: -loads[i]):
        p = min((j for j in range(packs) if len(items[j]) < room), key=lambda j: total[j])
        items[p].append(i)
        total[p] += loads[i]
    return items, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    ids, blocks = align(TOPK, 4, 4)
    c = counts(TOPK, 4)
    phy, copies = replicate(c, 6)
    items, total = pack([c[e] / copies[e] for e in phy], 2)
    place = [sorted(phy[i] for i in card) for card in items]
    expert = 3 * HIDDEN * INTER
    if args.self_test:
        assert ids == [2, 8, 8, 8, 5, 8, 8, 8, 0, 3, 4, 7, 1, 6, 8, 8] and blocks == [0, 1, 2, 3]
        assert local_ids(TOPK, 1, 2) == [[0, 1], [-1, 0], [0, -1], [1, 0]]
        assert c == [1, 1, 4, 2] and phy == [0, 1, 2, 3, 2, 2] and copies == [1, 1, 3, 1]
        assert sorted(place) == [[0, 2, 2], [1, 2, 3]] and [round(t, 2) for t in total] == [4.33, 3.67]
        assert expert == 3145728 and expert * EXPERTS == 805306368 and expert * (PER_TOK + 1) == 28311552
        print("34_moe_balance: ok")
        return
    print("归组补齐：", ids, "每块的专家：", blocks)
    for r in range(2):
        print(f"卡 {r} 看到的本地编号：", local_ids(TOPK, r, 2))
    print("每个专家的 token 数：", c, "两张卡：", c[0] + c[1], c[2] + c[3])
    print("6 个物理专家：", phy, "摆放：", place, "负载：", [round(t, 2) for t in total])
    print("一个专家的参数：", expert, "一层 256 个：", expert * EXPERTS, "一个 token 用到：", expert * (PER_TOK + 1))


if __name__ == "__main__":
    main()
