"""Inspect raw-text tokenization without loading model weights."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

p = ArgumentParser(description=__doc__)
p.add_argument("tokenizer_json", type=Path)
p.add_argument("--self-test", action="store_true")
args = p.parse_args()
tok = Tokenizer.from_file(str(args.tokenizer_json))

expected = {
    "预计周五送达": [102042, 110183, 113737],
    "周": [40542],
    "五": [75108],
    "周五": [110183],
}
for text, expected_ids in expected.items():
    result = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(result.ids, skip_special_tokens=False)
    if args.self_test:
        assert result.ids == expected_ids, (text, result.ids)
        assert decoded == text, (text, decoded)
    print(f"{text!r} → {result.ids} → {decoded!r}")
