"""第 28 章的手算：FP8 E4M3 的取整、缩放因子的粒度，以及 Qwen3.5-0.8B 量化前后的字节数。

对照 SGLang v1.0.0：
- python/sglang/kernels/ops/quantization/fp8_kernel.py 的 _per_token_group_quant_8bit；
- python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py 建的三个参数；
- 形状来自 examples/07_qwen35_shapes.py。
只用 Python 标准库。
"""
import argparse
import math

FP8_MAX = 448.0
ROWS = [[0.5, -1.2, 0.03, 3.5], [0.02, -0.011, 0.0007, 0.014]]
# 每层参与矩阵乘的线性层：（输出宽度，输入宽度）
LINEAR = {"线性注意力层": (18, [(8192, 1024), (32, 1024), (1024, 2048), (7168, 1024), (1024, 3584)]),
          "全注意力层": (6, [(5120, 1024), (1024, 2048), (7168, 1024), (1024, 3584)])}
TOTAL = 752_393_024


def e4m3(x):
    """取整到最近的 E4M3 数：3 位尾数，最小的正规数是 2**-6，超出范围取 448。"""
    a = min(abs(x), FP8_MAX)
    if a == 0:
        return 0.0
    step = 2.0 ** (max(math.floor(math.log2(a)), -6) - 3)
    return math.copysign(min(round(a / step) * step, FP8_MAX), x)


def int8(x):
    return float(max(-127, min(127, round(x))))


def quantize(row, scale, cast):
    q = [cast(v / scale) for v in row]
    return q, [v * scale for v in q]


def sizes(n, k, group=128):
    """一个 [n, k] 权重矩阵的字节数。"""
    return {"bf16": 2 * n * k,
            "fp8 每行一个 scale": n * k + 4 * n,
            "fp8 128x128 分块": n * k + 4 * math.ceil(n / 128) * math.ceil(k / 128),
            "awq 4 位，每组 128": n * k // 2 + 2 * n * (k // group) + n * (k // group) // 2}


def model_bytes():
    params = sum(c * n * k for c, ls in LINEAR.values() for n, k in ls)
    rows = sum(c * n for c, ls in LINEAR.values() for n, _ in ls)
    return params, 2 * TOTAL, 2 * (TOTAL - params) + params + 4 * rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    s0, s1 = (max(map(abs, r)) / FP8_MAX for r in ROWS)
    t = max(abs(v) for r in ROWS for v in r) / 127
    if args.self_test:
        assert s0 == 0.0078125
        assert quantize(ROWS[0], s0, e4m3) == ([64.0, -160.0, 3.75, 448.0], [0.5, -1.25, 0.029296875, 3.5])
        assert quantize(ROWS[1], s1, e4m3)[0] == [448.0, -240.0, 16.0, 320.0]
        assert quantize(ROWS[1], s0, e4m3)[0] == [2.5, -1.375, 0.0859375, 1.75]
        assert quantize(ROWS[1], t, int8)[0] == [1.0, 0.0, 0.0, 1.0]
        assert e4m3(500) == 448 and e4m3(0.0001) == 0
        assert list(sizes(1024, 1024).values()) == [2097152, 1052672, 1048832, 544768]
        assert model_bytes() == (497614848, 1504786048, 1008770944)
        print("28_quantize: ok")
        return
    for name, row, s, cast in (("第 0 行，FP8，自己的 scale", ROWS[0], s0, e4m3),
                               ("第 1 行，FP8，自己的 scale", ROWS[1], s1, e4m3),
                               ("第 1 行，FP8，用第 0 行的 scale", ROWS[1], s0, e4m3),
                               ("第 1 行，INT8，整个矩阵一个 scale", ROWS[1], t, int8)):
        q, back = quantize(row, s, cast)
        print(name, f"scale={s:.6g}", "存", q, "还原", [float(f"{v:.4g}") for v in back])
    for name, b in sizes(1024, 1024).items():
        print(f"[1024, 1024]  {name}: {b} 字节")
    p, before, after = model_bytes()
    print(f"Qwen3.5-0.8B：可量化的线性层 {p} 个参数；整体 {before} -> {after} 字节，省 {1 - after / before:.1%}")


if __name__ == "__main__":
    main()
