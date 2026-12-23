"""第 29 章的手算：一批里混着几个适配器时怎样分段、怎样算增量，以及显存池的槽位怎样换。

对照 SGLang v1.0.0：
- python/sglang/srt/lora/backend/chunked_backend.py 的 _get_permutation、_get_segments_info；
- python/sglang/srt/lora/torch_ops/lora_ops.py 的参考实现；
- python/sglang/srt/lora/mem_pool.py 的 prepare_lora_batch（LRU，先换适配器，最后才换基座）。
数字是演示用的。只用 Python 标准库。
"""
import argparse

LENS, SLOTS = [2, 1, 3, 2], [1, 0, 1, 2]        # 四条请求的 token 数与槽位；0 号槽位是基座
A = {1: [[1.0, 1.0]], 2: [[1.0, 0.0], [0.0, 1.0]]}      # 槽位 -> [秩, 输入宽度]
B = {1: [[0.5], [0.0]], 2: [[0.0, 1.0], [1.0, 0.0]]}    # 槽位 -> [输出宽度, 秩]
RANK, SCALE = {0: 0, 1: 1, 2: 2}, {0: 0.0, 1: 2.0, 2: 0.5}


def segments(lens, slots, chunk):
    """按槽位稳定排序 token，再切成不超过 chunk 的段。"""
    row = [s for s, n in zip(slots, lens) for _ in range(n)]
    perm = sorted(range(len(row)), key=lambda i: row[i])
    segs = []
    for i in perm:
        if segs and segs[-1][0] == row[i] and segs[-1][1] < chunk:
            segs[-1][1] += 1
        else:
            segs.append([row[i], 1])
    return perm, segs


def lora_delta(x, slot):
    """一个 token 的增量：scaling * B @ (A @ x)。"""
    if RANK[slot] == 0:
        return [0.0] * len(x)
    low = [sum(a * v for a, v in zip(r, x)) for r in A[slot]]
    return [SCALE[slot] * sum(b * v for b, v in zip(r, low)) for r in B[slot]]


class Pool:
    def __init__(self, n):
        self.slots, self.order, self.log = ["空"] * n, [], []

    def batch(self, uids):
        uids = sorted(uids, key=lambda u: (u is not None, u or ""))
        for u in uids:
            if u is not None:
                self.order = [o for o in self.order if o != u] + [u]
        for u in uids:
            if u in self.slots:
                continue
            if "空" in self.slots:
                i = self.slots.index("空")
            else:
                cand = [s for s in self.slots if s not in uids]
                if not cand:
                    raise ValueError("No available buffer slots found")
                real = [o for o in self.order if o in cand]
                victim = real[0] if real else None
                i = self.slots.index(victim)
                self.order = [o for o in self.order if o != victim]
                self.log.append(f"{victim} -> {u}（槽位 {i}）")
            self.slots[i] = u
        return list(self.slots)


def slot_bytes(rank, layers=24):
    """Qwen3.5-0.8B 一个槽位里 MLP 两个模块的 A、B，bf16。"""
    return layers * rank * (2 * 1024 + 7168 + 3584 + 1024) * 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    perm, segs = segments(LENS, SLOTS, 4)
    x = [1.0, 2.0]
    delta = {s: lora_delta(x, s) for s in (0, 1, 2)}
    pool = Pool(3)
    steps = [pool.batch(u) for u in ({None}, {None, "x"}, {"x", "y"}, {"z"}, {"x", "y", "z"})] 
    if args.self_test:
        assert perm == [2, 0, 1, 3, 4, 5, 6, 7] and segs == [[0, 1], [1, 4], [1, 1], [2, 2]]
        assert delta == {0: [0.0, 0.0], 1: [3.0, 0.0], 2: [1.0, 0.5]}
        assert steps == [[None, "空", "空"], [None, "x", "空"], [None, "x", "y"], [None, "z", "y"], ["x", "z", "y"]]
        assert slot_bytes(16) == 10_616_832 and slot_bytes(16) * 8 == 81 * 2**20
        print("29_lora_batch: ok")
        return
    print("排序后的 token：", perm)
    print("分段（槽位，长度）：", segs)
    for s, d in delta.items():
        print(f"输入 {x}，槽位 {s} 的增量：{d}")
    for s in steps:
        print("槽位：", s)
    print("替换：", pool.log)
    print(f"秩 16，MLP 两个模块：每个槽位 {slot_bytes(16)} 字节，8 个槽位 {slot_bytes(16) * 8 / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
