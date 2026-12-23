"""第 30 章的手算：一张图占几个 token、占位编号怎样由内容得出、三维位置怎样排、嵌入怎样按分块取出。

对照 SGLang v1.0.0：
- python/sglang/srt/multimodal/qwen_vl_media_processing.py 的 smart_resize；
- python/sglang/srt/managers/req_types.py 的 _compute_pad_values、padding_sequence；
- python/sglang/srt/multimodal/processors/qwen_vl.py 的 _compute_image_only_mrope_positions_from_offsets；
- python/sglang/srt/managers/mm_schedule.py 的 get_embedding_chunk。
patch 16、合并 2、像素上下限来自 Qwen3.5-0.8B 的 preprocessor_config.json。只用 Python 标准库。
"""
import argparse
import hashlib
import math

PATCH, MERGE, MIN_PIXELS, MAX_PIXELS = 16, 2, 65536, 16777216


def smart_resize(h, w, factor=PATCH * MERGE):
    hb, wb = (max(factor, round(x / factor) * factor) for x in (h, w))
    if hb * wb > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        hb, wb = (math.floor(x / beta / factor) * factor for x in (h, w))
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb, wb = (math.ceil(x * beta / factor) * factor for x in (h, w))
    return hb, wb


def image_grid(h, w):
    hb, wb = smart_resize(h, w)
    grid = (1, hb // PATCH, wb // PATCH)
    return (hb, wb), grid, grid[1] * grid[2] // MERGE**2


def pad_values(identity):
    d = hashlib.sha256(b"sglang-mm-wide-pad-v1" + identity).digest()
    return [1_000_000 + (int.from_bytes(d[i:i + 8], "big") & ((1 << 62) - 1)) for i in range(0, 32, 8)]


def positions(before, grid, after):
    """before 个文本 token、一张图、after 个文本 token。返回每个 token 的 (t, h, w) 和 delta。"""
    pos = [(i, i, i) for i in range(before)]
    t, h, w = grid[0], grid[1] // MERGE, grid[2] // MERGE
    pos += [(before + a, before + b, before + c) for a in range(t) for b in range(h) for c in range(w)]
    nxt = before + max(t, h, w)
    pos += [(nxt + i,) * 3 for i in range(after)]
    return pos, max(max(p) for p in pos) + 1 - len(pos)


def chunk_rows(offset, prefix, length):
    """这一块 prefill 用到图像嵌入的哪几行（左闭右开）。"""
    s, e = offset
    lo, hi = max(s, prefix) - s, min(e + 1, prefix + length) - s
    return (lo, hi) if lo < hi else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    size, grid, n = image_grid(256, 320)
    pos, delta = positions(4, grid, 5)
    pads = pad_values(bytes(32))
    if args.self_test:
        assert (size, grid, n) == ((256, 320), (1, 16, 20), 80)
        assert image_grid(700, 1000) == ((704, 992), (1, 44, 62), 682)
        assert image_grid(50, 50)[0] == (256, 256)
        assert (len(pos), delta) == (89, -70) and pos[4] == (4, 4, 4) and pos[83] == (4, 11, 13) and pos[84] == (14,) * 3
        assert chunk_rows((4, 83), 0, 64) == (0, 60) and chunk_rows((4, 83), 64, 25) == (60, 80)
        assert len(set(pads)) == 4 and min(pads) >= 1_000_000
        print("30_image_tokens: ok")
        return
    for h, w in ((256, 320), (700, 1000), (50, 50)):
        s, g, k = image_grid(h, w)
        print(f"高 {h} 宽 {w}：缩放到 {s}，patch 网格 {g}，{g[1] * g[2]} 个 patch，{k} 个 token")
    print("全零身份的四个占位编号：", pads)
    print(f"4 个文本 token + 图像 + 5 个文本 token，共 {len(pos)} 个，delta = {delta}")
    for i in (0, 3, 4, 13, 14, 83, 84, 88):
        print(f"  第 {i} 个 token 的位置 (t, h, w) = {pos[i]}")
    print("第一个输出 token 的位置：", len(pos) + 1 - 1 + delta)
    print("每块 64 个 token：第一块取嵌入的行", chunk_rows((4, 83), 0, 64), "第二块", chunk_rows((4, 83), 64, 25))


if __name__ == "__main__":
    main()
