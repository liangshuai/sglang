#!/usr/bin/env python3
"""从 book.json 生成网页首页的全书目录 _outline.md，未写的章标为“待写”。

改了 book.json 或新增章节后运行一次并提交结果；带 --check 时只核对，不写文件。
"""
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent.parent
book = json.loads((root / "book.json").read_text(encoding="utf-8"))
lines = []
for n, (name, first, last) in enumerate(book["parts"], 1):
    lines += ["", f"### [第 {n} 部]{{.part-number}} {name} {{.unnumbered .outline-part}}", "", "::: {.outline}"]
    for cid, title, summary in book["chapters"]:
        if not first <= cid <= last:
            continue
        if (root / "chapters" / f"{cid}.md").exists():
            head = f"[{title}](chapters/{cid}.md)"
        else:
            head = f"{title}[待写]{{.pending}}"
        lines.append(f"{int(cid)}. {head}  \n   <small>{summary}</small>")
    lines.append(":::")
text = "\n".join(lines).lstrip() + "\n"
target = root / "_outline.md"
if "--check" in sys.argv:
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        sys.exit("_outline.md 与 book.json 不一致：运行 python3 scripts/outline.py 后提交")
else:
    target.write_text(text, encoding="utf-8")
