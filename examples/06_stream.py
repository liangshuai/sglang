"""An offline, deliberately small Chat Completions SSE fixture."""
import argparse
import codecs
import json

ANSWER = "法国的首都是巴黎。"
EVENTS = [
    {"choices": [{"delta": {"role": "assistant"}}]},
    {"choices": [{"delta": {"content": ANSWER}}]},
    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
]
WIRE = (
    "".join("data: " + json.dumps(event, ensure_ascii=False) + "\n\n" for event in EVENTS)
    + "data: [DONE]\n\n"
).encode("utf-8")


def read_fixture(parts):
    """Only handles this fixture's LF-separated, single-data-line events."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    pending, answer, finish, done = "", [], None, False
    for part in parts:
        pending += decoder.decode(part)
        while "\n\n" in pending:
            event, pending = pending.split("\n\n", 1)
            if done or not event.startswith("data: "):
                raise ValueError("invalid fixture event")
            payload = event[len("data: "):]
            if payload == "[DONE]":
                done = True
                continue
            for choice in json.loads(payload)["choices"]:
                answer.append(choice["delta"].get("content", ""))
                finish = choice.get("finish_reason") or finish
    pending += decoder.decode(b"", final=True)
    if not done or pending or finish is None:
        raise ValueError("stream did not complete")
    return "".join(answer), finish


def self_test():
    for step in range(1, len(WIRE) + 1):
        result = read_fixture(WIRE[i:i + step] for i in range(0, len(WIRE), step))
        assert result == (ANSWER, "stop"), (step, result)
    # Figure 6's exact two-piece split crosses the UTF-8 bytes for 巴.
    assert len(WIRE) == 206
    assert WIRE[115:118] == "巴".encode("utf-8")
    assert read_fixture([WIRE[:117], WIRE[117:]]) == (ANSWER, "stop")
    try:
        read_fixture([WIRE.removesuffix(b"data: [DONE]\n\n")])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a truncated stream")
    print(f"OK: {len(WIRE)} chunk sizes; UTF-8 and truncated stream checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    if p.parse_args().self_test:
        self_test()
    else:
        print(WIRE.decode(), end="")
