"""第 24 章的演示：把模型写出的文字拆成思考内容、正文和工具调用。

精简自 SGLang v1.0.0，保留常规路径：
- python/sglang/srt/parser/reasoning_parser.py 的 BaseReasoningFormatDetector；
- python/sglang/srt/function_call/qwen3_coder_detector.py 的 Qwen3CoderDetector。
输入文字是手写的，不是模型的真实输出。只用 Python 标准库。
"""
import argparse
import json
import re

TOOL = {"name": "get_weather", "properties": {"city": "string", "days": "integer"}}
CALL = ("<tool_call>\n<function=get_weather>\n<parameter=city>\n巴黎\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
TEXT = "先查天气。</think>\n\n我来查一下。" + CALL


def partial_suffix(buffer, token):
    """buffer 末尾有多长一段正好是 token 的开头。"""
    for i in range(min(len(buffer), len(token) - 1), 0, -1):
        if token.startswith(buffer[-i:]):
            return i
    return 0


class Reasoning:
    END, TOOL_START = "</think>", "<tool_call>"

    def __init__(self, in_reasoning=True):
        self.in_reasoning, self.buffer = in_reasoning, ""

    def feed(self, text):
        """返回 (思考内容, 其余文字)。"""
        text, self.buffer = self.buffer + text, ""
        if not self.in_reasoning:
            return "", text
        end, tool = text.find(self.END), text.find(self.TOOL_START)
        if end != -1 and (tool == -1 or end < tool):
            self.in_reasoning = False
            return text[:end], text[end + len(self.END):]
        if tool != -1:
            self.in_reasoning = False
            return text[:tool], text[tool:]
        hold = max(partial_suffix(text, t) for t in (self.END, self.TOOL_START))
        cut = len(text) - hold
        self.buffer = text[cut:]
        return text[:cut], ""


def convert(name, value):
    if value.lower() == "null":
        return None
    if TOOL["properties"].get(name) == "integer":
        try:
            return int(value)
        except ValueError:
            return value
    return value


def strip_newline(v):
    v = v[1:] if v.startswith("\n") else v
    return v[:-1] if v.endswith("\n") else v


class ToolCalls:
    TAGS = ["<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>"]

    def __init__(self):
        self.buffer, self.index, self.inside, self.params, self.opened = "", -1, False, 0, False

    def feed(self, text):
        """返回 (正文, [(第几个调用, 函数名或 None, 参数片段)])。"""
        s, normal, calls = self.buffer + text, "", []
        while s:
            if s.startswith("<tool_call>"):
                s, self.inside = s[len("<tool_call>"):], True
            elif s.startswith("<function=") and ">" in s:
                name, s = s[len("<function="):].split(">", 1)
                self.index, self.params, self.opened = self.index + 1, 0, False
                calls.append((self.index, name, ""))
            elif s.startswith("<parameter=") and ">" in s:
                name, rest = s[len("<parameter="):].split(">", 1)
                ends = [(rest.find(t), n) for t, n in
                        (("</parameter>", len("</parameter>")), ("<parameter=", 0), ("</function>", 0))
                        if t in rest]
                if not ends:
                    break
                pos, skip = min(ends)
                if not self.opened:
                    calls.append((self.index, None, "{"))
                    self.opened = True
                value = convert(name, strip_newline(rest[:pos]))
                comma = ", " if self.params else ""
                calls.append((self.index, None, f"{comma}{json.dumps(name)}: {json.dumps(value, ensure_ascii=False)}"))
                self.params += 1
                s = rest[pos + skip:]
            elif s.startswith("</function>"):
                if not self.opened:
                    calls.append((self.index, None, "{"))
                    self.opened = True
                calls.append((self.index, None, "}"))
                s = s[len("</function>"):]
            elif s.startswith("</tool_call>"):
                s, self.inside = s[len("</tool_call>"):], False
            elif s.startswith("<"):
                if any(t.startswith(s) for t in self.TAGS) or s.startswith(("<function=", "<parameter=")):
                    break
                normal, s = normal + ("" if self.inside else "<"), s[1:]
            else:
                cut = s.find("<") if "<" in s else len(s)
                normal, s = normal + ("" if self.inside else s[:cut]), s[cut:]
        self.buffer = s
        return normal, calls


def one_shot(text):
    """非流式：正则一次取出，允许缺少结尾标记。"""
    if "<tool_call>" not in text:
        return text, []
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S) or ([text] if "<function=" in text else [])
    calls = []
    for block in blocks:
        for a, b in re.findall(r"<function=(.*?)</function>|<function=(.*)$", block, re.S):
            name, params = (a or b).split(">", 1)
            args = {}
            for p in re.findall(r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", params, re.S):
                key, value = p.split(">", 1)
                args[key] = convert(key, strip_newline(value))
            calls.append((name, json.dumps(args, ensure_ascii=False)))
    return text[:text.find("<tool_call>")], calls


def stream(chunks):
    r, t, rows = Reasoning(), ToolCalls(), []
    for c in chunks:
        think, rest = r.feed(c)
        normal, calls = t.feed(rest) if rest else ("", [])
        rows.append((c, think, normal, calls, r.buffer or t.buffer))
    return rows


CHUNKS = ["先查天气。</th", "ink>\n\n我来查一下。<tool", "_call>\n<function=get_", "weather>\n<parameter=city>\n巴",
          "黎\n</para", "meter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    rows = stream(CHUNKS)
    cut = TEXT[TEXT.index("<tool_call>"):TEXT.index("黎")]
    if args.self_test:
        assert "".join(CHUNKS) == TEXT
        assert rows[0] == (CHUNKS[0], "先查天气。", "", [], "</th")
        assert rows[1][1:] == ("", "\n\n我来查一下。", [], "<tool")
        assert rows[3][3] == [(0, "get_weather", "")]
        final = [(0, None, "{"), (0, None, '"city": "巴黎"'), (0, None, ', "days": 3'), (0, None, "}")]
        assert rows[5][3] == final and rows[5][4] == ""
        whole = '{"city": "巴黎", "days": 3}'
        assert one_shot(CALL) == ("", [("get_weather", whole)])
        # 逐字符送入，拼起来的结果与一次送完相同
        one = stream(list(TEXT))
        assert "".join(x[1] for x in one) == "先查天气。" and "".join(x[2] for x in one) == "\n\n我来查一下。"
        assert "".join(c[2] for x in one for c in x[3]) == whole
        assert one_shot(cut) == ("", [("get_weather", '{"city": "巴"}')])
        assert ToolCalls().feed(cut) == ("", [(0, "get_weather", "")])
        assert one_shot(CALL.replace("\n3\n", "\n三\n"))[1] == [("get_weather", '{"city": "巴黎", "days": "三"}')]
        assert Reasoning().feed("先查天气。" + CALL) == ("先查天气。", CALL)
        assert Reasoning().feed("巴黎。") == ("巴黎。", "")
        print("24_tool_calls: ok")
        return
    for chunk, think, normal, calls, held in rows:
        print(f"收到 {chunk!r}\n  思考 {think!r}  正文 {normal!r}  调用 {calls}  扣住 {held!r}")
    print("在“巴”之后截断，非流式：", one_shot(cut)[1])
    print("在“巴”之后截断，流式：  ", ToolCalls().feed(cut)[1])


if __name__ == "__main__":
    main()
