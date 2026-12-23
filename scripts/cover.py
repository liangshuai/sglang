#!/usr/bin/env python3
"""画首页背景图，写到 assets/web/cover.svg。

等距视角的一条流水线：请求从左上进来，经分词变成 token，调度器排队、组批，
查前缀缓存、领 KV 槽位，把批次送进模型；模型每轮给每条请求返回一个 token，
最后经反分词变回文字，从左下出去。颜色全部用 book.scss 里的 --c-* 变量，深浅两套共用一张图。

用法：python3 scripts/cover.py
"""
import math
import pathlib

U = 44  # 一个平面单位对应的像素
CX, CY = math.cos(math.pi / 6), 0.5
out = []
defs = []
shadows = []


def proj(x, y, z=0.0):
    return (x - y) * CX * U, (x + y) * CY * U - z * U


def path(points):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + "Z"


def rounded(x0, y0, x1, y1, r, steps=5):
    """平面上的圆角矩形，按顺时针返回各点。"""
    pts = []
    for cx, cy, a0 in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        for i in range(steps + 1):
            a = math.radians(a0 + 90 * i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def hull(points):
    pts = sorted(set((round(x, 2), round(y, 2)) for x, y in points))

    def half(seq):
        h = []
        for p in seq:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]):
                h.pop()
            h.append(p)
        return h[:-1]

    return half(pts) + half(reversed(pts))


def solid(x0, y0, x1, y1, z, h, r, steps=5):
    """圆角柱体：侧面轮廓和顶面。"""
    plan = rounded(x0, y0, x1, y1, r, steps)
    top = [proj(x, y, z + h) for x, y in plan]
    return hull(top + [proj(x, y, z) for x, y in plan]), top


def slab(x0, y0, x1, y1, z, h, r=0.34, cls="body", shadow=True):
    """模块的机身。侧面用一道横向渐变区分左右两个面，棱角处过渡得柔和。"""
    side, top = solid(x0, y0, x1, y1, z, h, r)
    left, right = min(p[0] for p in side), max(p[0] for p in side)
    corner = (proj(x1, y1)[0] - left) / (right - left)
    soft = r * U * 0.9 / (right - left)
    gid = f"g{len(defs)}"
    defs.append(
        f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{left:.1f}" x2="{right:.1f}" y1="0" y2="0">'
        f'<stop offset="{max(corner - soft, 0):.3f}" class="{cls}-l"/><stop offset="{min(corner + soft, 1):.3f}" class="{cls}-r"/></linearGradient>'
    )
    if shadow:
        plan = rounded(x0 + 0.1, y0 + 0.1, x1 + 0.35, y1 + 0.35, r)
        shadows.append(path([proj(x, y, 0) for x, y in plan]))
    out.append(f'<path d="{path(side)}" fill="url(#{gid})"/><path d="{path(top)}" class="{cls}-t"/>')


def plate(x0, y0, x1, y1, z, r, cls):
    """贴在某个高度上的平面，例如托盘和传送带。"""
    out.append(f'<path d="{path([proj(x, y, z) for x, y in rounded(x0, y0, x1, y1, r)])}" class="{cls}"/>')


def symbol(name, w, d, h, r):
    side, top = solid(0, 0, w, d, 0, h, r, 2)
    defs.append(f'<g id="{name}"><path d="{path(side)}" style="fill:var(--b)"/><path d="{path(top)}" style="fill:var(--a)"/></g>')


def put(name, x, y, z, cls):
    px, py = proj(x, y, z)
    return f'<use href="#{name}" x="{px:.1f}" y="{py:.1f}" class="{cls}"/>'


def label(text, x, y, z):
    """写在模块左前方的立面上。"""
    px, py = proj(x, y, z)
    out.append(f'<text transform="matrix({CX:.4f} .5 0 1 {px:.1f} {py:.1f})">{text}</text>')


def flow(items, axis, pitch, seconds):
    """一组同类物件沿传送带走一个间距后回到起点，首尾藏在模块下面，看起来是连续的。"""
    dx, dy = proj(*((pitch, 0) if axis == "x" else (0, pitch)))
    out.append(f'<g class="flow" style="--dx:{dx:.2f}px;--dy:{dy:.2f}px;--t:{seconds}s">{"".join(items)}</g>')


symbol("k", 0.46, 0.46, 0.16, 0.09)   # 一个 token
symbol("c", 0.52, 0.52, 0.10, 0.08)   # 一个 KV 槽位
symbol("b", 1.9, 0.46, 0.16, 0.14)    # 一段文字
symbol("w", 1.2, 0.46, 0.16, 0.14)
H = 0.78  # 模块高度

# ---- 传送带 ----
plate(-15, 0.95, -5, 2.15, 0, 0.3, "belt")          # 请求进来
flow([put("b", -15.4 + i * 2.6, 1.32, 0, "in") for i in range(5)], "x", 2.6, 7)
plate(-4.4, 0.95, 1, 2.15, 0, 0.3, "belt")          # token 进调度器
flow([put("k", -5.2 + i * 0.62, 1.32, 0, "in") for i in range(10)], "x", 0.62, 1.7)
plate(0.2, -4, 1.4, 1, 0, 0.3, "belt")              # 查前缀缓存
flow([put("k", 0.57, -4.2 + i * 1.24, 0, "hit") for i in range(5)], "y", 1.24, 4.2)
plate(3.9, -4, 5.1, 1, 0, 0.3, "belt")              # 领 KV 槽位
flow([put("k", 4.27, -4.2 + i * 1.24, 0, "soft") for i in range(5)], "y", 1.24, 4.2)

plate(5, 3.0, 13, 4.75, 0, 0.3, "belt")             # 批次进模型
flow([put("k", 4.4 + i * 0.62, y, 0, "soft") for y in (3.27, 4.02) for i in range(13)], "x", 0.62, 1.7)
plate(5, -0.1, 13, 1.1, 0, 0.3, "belt")              # 新 token 回来
flow([put("k", 13.2 - i * 1.55, 0.27, 0, "on") for i in range(6)], "x", -1.55, 3.4)
plate(2.3, 5, 3.5, 11, 0, 0.3, "belt")              # 新 token 去反分词
flow([put("k", 2.67, 4.2 + i * 0.93, 0, "on") for i in range(7)], "y", 0.93, 3.2)
plate(-14, 10.8, 3, 12, 0, 0.3, "belt")             # 文字返回
flow([put("b", 2.0 - i * 2.6, 11.17, 0, "on") for i in range(7)], "x", -2.6, 7)

# ---- 前缀缓存 ----
slab(-1, -8, 2.35, -3.4, 0, H)
for i in range(3):                                   # 公共前缀在上，往下分成两支
    out.append(put("k", 0.45, -7.45 + i * 0.6, H, "hit"))
for i in range(3):
    out.append(put("k", 0.08, -5.6 + i * 0.6, H, "soft"))
    out.append(put("k", 0.82, -5.6 + i * 0.6, H, "in"))
label("前缀缓存", -0.72, -3.4, 0.2)

# ---- KV 显存池 ----
slab(2.9, -8, 6.9, -3.4, 0, H)
used = {(0, 0): "hit", (1, 0): "hit", (2, 0): "hit", (3, 0): "soft", (4, 0): "soft",
        (0, 1): "soft", (1, 1): "soft", (2, 1): "on", (3, 1): "soft", (0, 2): "soft", (1, 2): "on", (0, 3): "soft"}
for row in range(6):
    for col in range(5):
        out.append(put("c", 3.28 + col * 0.67, -7.62 + row * 0.67, H, used.get((col, row), "free")))
label("KV 显存池", 3.2, -3.4, 0.2)

# ---- 分词 ----
slab(-7.6, -0.2, -4.2, 3.3, 0, H)
out.append(put("w", -7.2, 0.35, H, "in"))
out.append(put("w", -7.2, 1.35, H, "in"))
out.append(put("w", -7.2, 2.35, H, "in"))
for row in (0.35, 1.35, 2.35):
    for i in range(2):
        out.append(put("k", -5.75 + i * 0.6, row, H, "in"))
label("分词", -7.28, 3.3, 0.2)

# ---- 调度器 ----
slab(-0.6, -0.6, 6.2, 5.9, 0, H)
for row, n in ((0.0, 7), (0.75, 5)):                 # 等待队列
    for i in range(n):
        out.append(put("k", 0.0 + i * 0.6, row, H, "in"))
plate(-0.1, 1.85, 5.7, 5.3, H, 0.3, "tray")          # 这一轮的批次
for row, n in ((2.25, 8), (3.25, 6), (4.25, 7)):
    for i in range(n):
        out.append(put("k", 0.3 + i * 0.62, row, H, "on" if i == n - 1 else ("hit" if i < 3 else "soft")))
label("调度器", -0.2, 5.9, 0.2)

# ---- 模型：一层一层往上 ----
slab(11.2, 0, 15.6, 5.6, 0, H)
for i in range(5):
    slab(11.55, 0.4, 15.25, 5.2, H + 0.28 + i * 0.52, 0.2, 0.3, f"layer{i}", shadow=False)
top = H + 0.28 + 4 * 0.52 + 0.2
for row in (1.1, 2.5, 3.9):
    out.append(put("k", 13.15, row, top, "on"))
label("模型前向", 11.55, 5.6, 0.2)

# ---- 反分词 ----
slab(1.1, 9.6, 4.7, 13.2, 0, H)
for row in (10.15, 11.15, 12.15):
    for i in range(2):
        out.append(put("k", 3.35 + 0.6 * i - 0.05, row, H, "on"))
    out.append(put("w", 1.45, row, H, "on"))
label("反分词", 1.45, 13.2, 0.2)

xs = (-560, 620)
ys = (-262, 510)
svg = (
    f'<svg class="cover-art" viewBox="{xs[0]} {ys[0]} {xs[1] - xs[0]} {ys[1] - ys[0]}" xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="SGLang 的运行过程：请求经分词变成 token，进入调度器；调度器查前缀缓存、领 KV 显存，组成一批送进模型；'
    '模型每轮为每条请求返回一个 token，最后经反分词变回文字。">\n<defs>'
    + "".join(defs)
    + '<filter id="blur" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="9"/></filter></defs>\n'
    + f'<g class="shadow" filter="url(#blur)"><path d="{"".join(shadows)}"/></g>\n'
    + "\n".join(o for o in out if o)
    + "\n</svg>\n"
)
target = pathlib.Path(__file__).resolve().parent.parent / "assets" / "web" / "cover.svg"
target.write_text(svg, encoding="utf-8")
print(f"{target.name}: {len(svg) / 1024:.0f} KB")
