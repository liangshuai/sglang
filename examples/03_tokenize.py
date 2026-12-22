"""Inspect raw-text tokenization without loading model weights."""
import json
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
    "法国的首都是": [95892, 99676, 96435, 96878],
    "Hello, world": [9419, 11, 1814],
}
for text, expected_ids in expected.items():
    result = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(result.ids, skip_special_tokens=False)
    if args.self_test:
        assert result.ids == expected_ids, (text, result.ids)
        assert decoded == text, (text, decoded)
    print(f"{text!r} → {result.ids} → {decoded!r}")

# An incomplete UTF-8 byte sequence is not a printable character.
rare_ids = tok.encode("龘", add_special_tokens=False).ids
partial = [tok.decode([i], skip_special_tokens=False) for i in rare_ids]
print(f"龘 UTF-8: {'龘'.encode('utf-8').hex(' ')}; individual decodes: {partial!r}")
if args.self_test:
    assert partial == ["\ufffd", "\ufffd"]
    assert [tok.decode([i], skip_special_tokens=False) for i in expected["法国的首都是"]] == ["法", "国的", "首", "都是"]
    assert [tok.decode([i], skip_special_tokens=False) for i in expected["Hello, world"]] == ["Hello", ",", " world"]

# Confirm the BPE vocabulary keys and the actual merge rule described in the book.
if args.self_test:
    raw = json.loads(args.tokenizer_json.read_text(encoding="utf-8"))
    model = raw["model"]
    assert model["type"] == "BPE" and len(model["merges"]) == 247587
    left, right, joined = (tok.id_to_token(i) for i in (96384, 96311, 102484))
    assert (left, right, joined) == ("åĳ¨", "äºĶ", "åĳ¨äºĶ")
    assert (f"{left} {right}" in model["merges"] or [left, right] in model["merges"])
    print("BPE vocabulary and merge:", json.dumps({"left": left, "right": right, "joined": joined, "merge": f"{left} {right}"}, ensure_ascii=True))
