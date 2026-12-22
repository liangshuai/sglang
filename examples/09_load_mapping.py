"""第 9 章的手算：Qwen3_5ForConditionalGeneration.load_weights 怎样改写检查点里的权重名，
以及合并投影的每一段落在大矩阵的哪些行。

改写规则照抄 SGLang v1.0.0 的 python/sglang/srt/models/qwen3_5.py 第 2466 行起的
load_weights；偏移量照抄 python/sglang/srt/layers/linear.py 里 QKVParallelLinear 与
MergedColumnParallelLinear 的 weight_loader（单卡）。下面用到的检查点名字是按这些规则
构造的示例，不是从某个权重文件里读出来的。只用 Python 标准库。
"""
import argparse

STACKED = [
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
    ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
    ("in_proj_qkvz.", "in_proj_z.", 3),
    ("in_proj_ba.", "in_proj_b.", 0),
    ("in_proj_ba.", "in_proj_a.", 1),
]

# Qwen3.5-0.8B 单卡时各合并矩阵的输出分段（行数）。
HEAD_DIM, Q_HEADS_WITH_GATE, KV_HEADS = 256, 8 * 2, 2
QKV = {"q": (0, Q_HEADS_WITH_GATE * HEAD_DIM),
       "k": (Q_HEADS_WITH_GATE * HEAD_DIM, KV_HEADS * HEAD_DIM),
       "v": ((Q_HEADS_WITH_GATE + KV_HEADS) * HEAD_DIM, KV_HEADS * HEAD_DIM)}
MERGED_OUTPUT_SIZES = {
    "gate_up_proj": [3584, 3584],
    "in_proj_qkvz.": [2048, 2048, 2048, 2048],
    "in_proj_ba.": [16, 16],
}


def rename(name):
    """返回 (改写后的名字, shard_id)；跳过的权重返回 None。"""
    if "rotary_emb.inv_freq" in name or "mtp" in name:
        return None
    if name.startswith("language_model."):
        name = "model." + name
    if "language_model" in name:
        name = name.replace("model.language_model.", "model.")
    if ".self_attn." in name:
        name = name.replace(".self_attn", "")
    for param_name, weight_name, shard_id in STACKED:
        if weight_name in name and "visual" not in name:
            return name.replace(weight_name, param_name), param_name, shard_id
    return name, None, None


def rows(param_name, shard_id):
    """单卡时这一段写进大矩阵的 [起始行, 行数)。"""
    if param_name == "qkv_proj":
        return QKV[shard_id]
    sizes = MERGED_OUTPUT_SIZES[param_name]
    return sum(sizes[:shard_id]), sizes[shard_id]


EXAMPLES = [
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.k_proj.weight",
    "model.language_model.layers.3.self_attn.v_proj.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_z.weight",
    "model.language_model.layers.0.linear_attn.in_proj_b.weight",
    "model.language_model.layers.0.linear_attn.in_proj_a.weight",
    "model.language_model.layers.0.mlp.up_proj.weight",
    "model.language_model.layers.0.input_layernorm.weight",
    "mtp.layers.0.mlp.up_proj.weight",
]


def report():
    for name in EXAMPLES:
        r = rename(name)
        if r is None:
            print(f"{name}\n    跳过")
            continue
        new, param, shard = r
        if param is None:
            print(f"{name}\n    → {new}（整块复制）")
        elif isinstance(shard, tuple):
            parts = [rows(param, s) for s in shard]
            print(f"{name}\n    → {new}，按 {[p[1] for p in parts]} 切开，分别写入第 {parts} 段")
        else:
            print(f"{name}\n    → {new}，shard {shard!r}，写入第 {rows(param, shard)} 行段")


def self_test():
    assert rename(EXAMPLES[0]) == ("model.layers.3.qkv_proj.weight", "qkv_proj", "q")
    assert rows("qkv_proj", "q") == (0, 4096)
    assert rows("qkv_proj", "k") == (4096, 512)
    assert rows("qkv_proj", "v") == (4608, 512)
    assert sum(QKV["v"]) == 5120
    assert rename(EXAMPLES[3]) == ("model.layers.0.linear_attn.in_proj_qkvz.weight", "in_proj_qkvz.", (0, 1, 2))
    assert [rows("in_proj_qkvz.", s) for s in (0, 1, 2)] == [(0, 2048), (2048, 2048), (4096, 2048)]
    assert rename(EXAMPLES[4])[2] == 3 and rows("in_proj_qkvz.", 3) == (6144, 2048)
    assert rename(EXAMPLES[5])[2] == 0 and rename(EXAMPLES[6])[2] == 1
    assert rows("in_proj_ba.", 1) == (16, 16)
    assert rows("gate_up_proj", 1) == (3584, 3584)
    assert rename(EXAMPLES[8]) == ("model.layers.0.input_layernorm.weight", None, None)
    assert rename(EXAMPLES[9]) is None
    print("OK: name rewriting, stacked mapping and shard offsets checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
