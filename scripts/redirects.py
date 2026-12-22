#!/usr/bin/env python3
"""旧站的章节地址是 chapter-NN.html，生成跳转页，让旧链接继续可用。"""
import json
import os
import pathlib

root = pathlib.Path(__file__).resolve().parent.parent
out = root / os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_book")
if (out / "index.html").exists():
    book = json.loads((root / "book.json").read_text(encoding="utf-8"))
    for cid, title, _ in book["chapters"]:
        target = f"chapters/{cid}.html"
        if (out / target).exists():
            (out / f"chapter-{cid}.html").write_text(
                '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                f'<meta http-equiv="refresh" content="0; url={target}">'
                f'<link rel="canonical" href="{target}"><title>{title}</title></head>'
                f'<body><a href="{target}">{title}</a></body></html>\n',
                encoding="utf-8",
            )
