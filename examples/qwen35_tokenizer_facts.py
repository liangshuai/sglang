"""读取 Qwen3.5-0.8B 分词器的几项事实，供第 3、4 章使用。只下载分词文件，不下载模型权重。

模型版本固定为 SGLang 仓库测试用的同一修订（rust/sglang-processor/tests/fixtures/mm_parity/qwen3.5-0.8b.json）。

    python -m pip install huggingface_hub tokenizers jinja2
    python examples/qwen35_tokenizer_facts.py --self-test > qwen35_facts.json
"""
import argparse
import json

import jinja2
from huggingface_hub import hf_hub_download, list_repo_files
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TEXTS = ["预计周五送达", "周", "五", "周五", "法国的首都是", "巴黎", "法国的首都是巴黎。", "龘", "犇", "Hello, world"]
MESSAGES = [
    {"role": "system", "content": "用一句话回答。"},
    {"role": "user", "content": "法国的首都是哪里？"},
]


def fetch(name):
    return hf_hub_download(REPO, name, revision=REVISION)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--self-test", action="store_true")
args = parser.parse_args()

files = list_repo_files(REPO, revision=REVISION)
tok = Tokenizer.from_file(fetch("tokenizer.json"))
tok_cfg = json.load(open(fetch("tokenizer_config.json"), encoding="utf-8"))
template = open(fetch("chat_template.jinja"), encoding="utf-8").read() if "chat_template.jinja" in files else tok_cfg.get("chat_template")

facts = {"repo": REPO, "revision": REVISION, "files": files, "encode": {}, "special": {}, "render": {}}
for text in TEXTS:
    enc = tok.encode(text, add_special_tokens=False)
    facts["encode"][text] = {"ids": enc.ids, "tokens": enc.tokens, "decoded": tok.decode(enc.ids, skip_special_tokens=False)}
for name in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]:
    facts["special"][name] = tok.token_to_id(name)
facts["eos_token"] = tok_cfg.get("eos_token")
raw = json.load(open(fetch("tokenizer.json"), encoding="utf-8"))
facts["tokenizer_model_type"] = raw["model"]["type"]
facts["merges_count"] = len(raw["model"].get("merges", []))
facts["pre_tokenizer"] = raw.get("pre_tokenizer")
facts["utf8_bytes"] = {c: len(c.encode("utf-8")) for c in ["周", "龘", "犇"]}
gen = "generation_config.json"
facts["generation_config"] = json.load(open(fetch(gen), encoding="utf-8")) if gen in files else None
facts["vocab_size_with_added_tokens"] = tok.get_vocab_size(with_added_tokens=True)

env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(jinja2.TemplateError(message))
compiled = env.from_string(template)
cases = {
    "default": {"add_generation_prompt": True},
    "enable_thinking_false": {"add_generation_prompt": True, "enable_thinking": False},
    "enable_thinking_true": {"add_generation_prompt": True, "enable_thinking": True},
    "without_generation_prompt": {"add_generation_prompt": False},
}
for name, extra in cases.items():
    try:
        text = compiled.render(messages=MESSAGES, **extra)
        facts["render"][name] = {"text": text, "ids": tok.encode(text, add_special_tokens=False).ids}
    except Exception as exc:  # 记录下来交给作者判断，不中断其余输出
        facts["render"][name] = {"error": repr(exc)}
if args.self_test:
    base = (
        "<|im_start|>system\n用一句话回答。<|im_end|>\n"
        "<|im_start|>user\n法国的首都是哪里？<|im_end|>\n"
    )
    base_ids = [
        248045, 8678, 198, 95826, 110827, 97913, 1710, 248046, 198,
        248045, 846, 198, 95892, 99676, 96435, 96878, 99549, 10992, 248046, 198,
    ]
    prefix = "<|im_start|>assistant\n"
    prefix_ids = [248045, 74455, 198]
    expected = {
        "without_generation_prompt": (base, base_ids),
        "default": (
            base + prefix + "<think>\n\n</think>\n\n",
            base_ids + prefix_ids + [248068, 271, 248069, 271],
        ),
        "enable_thinking_true": (
            base + prefix + "<think>\n",
            base_ids + prefix_ids + [248068, 198],
        ),
    }
    expected["enable_thinking_false"] = expected["default"]
    for name, (text, ids) in expected.items():
        assert facts["render"][name] == {"text": text, "ids": ids}, (
            name, facts["render"][name]
        )
    assert facts["eos_token"] == "<|im_end|>"
print(json.dumps(facts, ensure_ascii=False, indent=1))
