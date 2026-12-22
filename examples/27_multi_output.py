"""第 27 章的手算：并行采样省下多少 KV、每条样本用什么种子，
以及一次宽度为 2 的 beam search 怎样挑选、怎样只改映射不搬 KV。

对照 SGLang v1.0.0：
- python/sglang/srt/sampling/sampling_params.py 的 for_sample；
- python/sglang/srt/beam_search/ 的 joint_select、remap_kv_mapping、collect_orphan_slots、beam_score。
词表沿用第 2 章，概率是演示数字。只用 Python 标准库。
"""
import argparse
import math

# 上文最后一个 token -> 下一个 token 的概率（只列出不为 0 的）
PROBS = {"是": {"巴黎": 0.5, "里昂": 0.4, "的": 0.1},
         "巴黎": {"。": 0.3, "的": 0.25, "是": 0.25, "首都": 0.2},
         "里昂": {"。": 0.5, "的": 0.45, "是": 0.05},
         "。": {"<结束>": 1.0},
         "的": {"首都": 1.0}}
STRIDE = 0x9E3779B97F4A7C15


def sample_seed(seed, i):
    if seed is None or i == 0:
        return seed
    s = (seed + i * STRIDE) % (1 << 64)
    return s - (1 << 64) if s >= 1 << 63 else s


def kv_slots(n, prompt, out, hit):
    """最后写出的 token 不占槽位；命中的部分只有一份。返回槽位总数、样本要预填充的 token 数。"""
    return hit + n * (prompt + out - 1 - hit), n * (prompt - hit)


def greedy(steps):
    out, p, last = [], 1.0, "是"
    for _ in range(steps):
        last, q = max(PROBS[last].items(), key=lambda x: x[1])
        out.append(last)
        p *= q
    return out, p


def beam(width, steps, prompt_slots=(1, 2, 3, 4)):
    """每一行是一条候选。返回每一步的记录和最后的结果。"""
    beams, log = [(1.0, ["是"])], []       # (概率, 写出的 token)
    rows, free = [list(prompt_slots)] * width, 5
    for step in range(steps):
        cand = [(p * q, i, t) for i, (p, toks) in enumerate(beams) for t, q in PROBS[toks[-1]].items()]
        cand.sort(key=lambda c: -c[0])
        top = cand[:width]
        parents = [i for _, i, _ in top]
        beams = [(p, beams[i][1] + [t]) for p, i, t in top]
        before = {s for r in rows for s in r}
        if step > 0:                        # 第一步从 prompt 选出，各行都还只有 prompt
            rows = [rows[i] for i in parents]
        after = {s for r in rows for s in r}
        orphans = sorted(before - after)
        log.append(dict(scores=[round(p, 4) for p, _ in beams], tokens=[t[-1] for _, t in beams],
                        parents=parents, rows=[r[len(prompt_slots):] for r in rows], freed=orphans))
        if step < steps - 1:                # 下一次前向为每行写入刚选出的 token
            rows = [r + [free + i] for i, r in enumerate(rows)]
            free += width
    return log, [("".join(t[1:]), p, math.log(p) / steps) for p, t in beams]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    log, result = beam(2, 3)
    g, gp = greedy(3)
    if args.self_test:
        assert ("".join(g), round(gp, 4)) == ("巴黎。<结束>", 0.15)
        assert log[0]["tokens"] == ["巴黎", "里昂"] and log[0]["scores"] == [0.5, 0.4]
        assert log[1] == dict(scores=[0.2, 0.18], tokens=["。", "的"], parents=[1, 1],
                              rows=[[6], [6]], freed=[5]), log[1]
        assert [(t, round(p, 4), round(s, 4)) for t, p, s in result] == [
            ("里昂。<结束>", 0.2, -0.5365), ("里昂的首都", 0.18, -0.5716)]
        assert round(math.log(gp) / 3, 4) == -0.6324
        assert [sample_seed(42, i) for i in range(3)][0] == 42 and len({sample_seed(42, i) for i in range(4)}) == 4
        assert kv_slots(4, 100, 50, 0) == (596, 400) and kv_slots(4, 100, 50, 99) == (299, 4)
        assert kv_slots(4, 100, 50, 64) == (404, 144)
        print("27_multi_output: ok")
        return
    print("贪心：", "".join(g), round(gp, 4))
    for i, row in enumerate(log, 1):
        print(f"第 {i} 步", row)
    for t, p, s in result:
        print(f"beam：{t}  概率 {p:.2f}  按长度平均的得分 {s:.4f}")
    n, prompt, out = 4, 100, 50
    for name, hit in (("纯注意力", prompt - 1), ("状态按 64 存档", (prompt - 1) // 64 * 64)):
        total, computed = kv_slots(n, prompt, out, hit)
        print(f"{name}：命中 {hit}，n={n} 共占 {total} 个槽位，样本预填充 {computed} 个 token")
    print("种子 42 的 4 条样本：", [sample_seed(42, i) for i in range(4)])


if __name__ == "__main__":
    main()
