"""Inspect raw-text tokenization without loading model weights."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

p = ArgumentParser(description=__doc__)
p.add_argument("tokenizer_json", type=Path)
p.add_argument("--self-test", action="store_true")
args = p.parse_args()
tok = Tokenizer.from_file(str(args.tokenizer_json))

# Qwen/Qwen3.5-0.8B tokenizer.json, revision 2fc06364715b967f1860aea9cf38778875588b17
expected = {
    "预计周五送达": [101666, 102484, 99689],
    "周": [96384],
    "五": [96311],
    "周五": [102484],
    "龘": [96339, 246],
}
for text, expected_ids in expected.items():
    result = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(result.ids, skip_special_tokens=False)
    if args.self_test:
        assert result.ids == expected_ids, (text, result.ids)
        assert decoded == text, (text, decoded)
    print(f"{text!r} → {result.ids} → {decoded!r}")
