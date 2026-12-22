"""第 7 章的手算：Qwen3.5-0.8B 语言模型部分每个模块的权重形状、参数量、层的排列、
线性注意力层的状态大小，以及 GemmaRMSNorm、门控、部分旋转位置编码的小例子。

配置取自 Qwen/Qwen3.5-0.8B 的 config.json（修订 2fc0636，SGLang 自己的测试也用这个修订）
里的 text_config：
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json
形状的算法照抄 SGLang v1.0.0 的 python/sglang/srt/models/qwen3_5.py。
只用 Python 标准库，不需要 GPU 或下载模型。
"""
import argparse
import math

CONFIG = {
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "full_attention_interval": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attn_output_gate": True,
    "intermediate_size": 3584,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10_000_000.0,
    "partial_rotary_factor": 0.25,
    "mrope_section": [11, 11, 10],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "tie_word_embeddings": True,
}


def layers_block_type(c=CONFIG):
    """configs/qwen3_next.py 的 layers_block_type：每 interval 层的最后一层是全注意力。"""
    return [
        "attention" if (l + 1) % c["full_attention_interval"] == 0 else "linear_attention"
        for l in range(c["num_hidden_layers"])
    ]


def mlp_shapes(c=CONFIG):
    h, inter = c["hidden_size"], c["intermediate_size"]
    return [
        ("mlp.gate_up_proj.weight", (2 * inter, h)),
        ("mlp.down_proj.weight", (h, inter)),
    ]


def norm_shapes(c=CONFIG):
    h = c["hidden_size"]
    return [("input_layernorm.weight", (h,)), ("post_attention_layernorm.weight", (h,))]


def linear_layer_shapes(c=CONFIG):
    """Qwen3_5GatedDeltaNet 与它所在的解码层。"""
    h = c["hidden_size"]
    key_dim = c["linear_key_head_dim"] * c["linear_num_key_heads"]
    value_dim = c["linear_value_head_dim"] * c["linear_num_value_heads"]
    nv = c["linear_num_value_heads"]
    conv_dim = key_dim * 2 + value_dim
    attn = [
        ("linear_attn.in_proj_qkvz.weight", (2 * key_dim + 2 * value_dim, h)),
        ("linear_attn.in_proj_ba.weight", (2 * nv, h)),
        ("linear_attn.conv1d.weight", (conv_dim, 1, c["linear_conv_kernel_dim"])),
        ("linear_attn.dt_bias", (nv,)),
        ("linear_attn.A_log", (nv,)),
        ("linear_attn.norm.weight", (c["linear_value_head_dim"],)),
        ("linear_attn.out_proj.weight", (h, value_dim)),
    ]
    return attn + mlp_shapes(c) + norm_shapes(c)


def attention_layer_shapes(c=CONFIG):
    """Qwen3_5AttentionDecoderLayer：查询与门一起投影，所以查询头数乘 2。"""
    h, d = c["hidden_size"], c["head_dim"]
    q_heads = c["num_attention_heads"] * (2 if c["attn_output_gate"] else 1)
    qkv_out = d * (q_heads + 2 * c["num_key_value_heads"])
    attn = [
        ("self_attn.qkv_proj.weight", (qkv_out, h)),
        ("self_attn.o_proj.weight", (h, c["num_attention_heads"] * d)),
        ("self_attn.q_norm.weight", (d,)),
        ("self_attn.k_norm.weight", (d,)),
    ]
    return attn + mlp_shapes(c) + norm_shapes(c)


def numel(shape):
    return math.prod(shape)


def param_count(c=CONFIG):
    embed = c["vocab_size"] * c["hidden_size"]
    linear = sum(numel(s) for _, s in linear_layer_shapes(c))
    full = sum(numel(s) for _, s in attention_layer_shapes(c))
    types = layers_block_type(c)
    n_linear, n_full = types.count("linear_attention"), types.count("attention")
    lm_head = 0 if c["tie_word_embeddings"] else embed
    total = embed + n_linear * linear + n_full * full + c["hidden_size"] + lm_head
    return embed, linear, full, n_linear, n_full, total


def linear_state_numbers(c=CONFIG):
    """configs/mamba_utils.py 的 Mamba2StateShape.create（单卡）：每层每条请求的两份状态。"""
    key_dim = c["linear_key_head_dim"] * c["linear_num_key_heads"]
    value_dim = c["linear_value_head_dim"] * c["linear_num_value_heads"]
    conv_dim = value_dim + 2 * key_dim
    conv = (conv_dim, c["linear_conv_kernel_dim"] - 1)
    temporal = (c["linear_num_value_heads"], c["linear_value_head_dim"], c["linear_key_head_dim"])
    return conv, temporal


def kv_numbers_per_token(c=CONFIG):
    """一个全注意力层为每个 token 存下的 K 与 V 一共多少个数。"""
    return 2 * c["num_key_value_heads"] * c["head_dim"]


def gemma_rmsnorm(x, weight, eps=CONFIG["rms_norm_eps"]):
    """GemmaRMSNorm.forward_native：除以均方根，再乘 (1 + weight)。"""
    rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v / rms * (1.0 + w) for v, w in zip(x, weight)]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rotary_dim(c=CONFIG):
    """get_rope：partial_rotary_factor < 1 时只旋转每个头的前一部分维度。"""
    return int(c["head_dim"] * c["partial_rotary_factor"])


def rope_inv_freq(c=CONFIG):
    """RotaryEmbedding 的 inv_freq：每一对维度的旋转速度（弧度/位置）。"""
    r = rotary_dim(c)
    return [1.0 / c["rope_theta"] ** (i / r) for i in range(0, r, 2)]


def interleaved_axis(c=CONFIG):
    """mrope.py 的 apply_interleaved_rope：每一对维度的余弦和正弦取自三行位置中的哪一行。"""
    t, hh, w = c["mrope_section"]
    axis = [0] * (rotary_dim(c) // 2)
    for i in range(1, hh * 3, 3):
        axis[i] = 1
    for i in range(2, w * 3, 3):
        axis[i] = 2
    return axis


def rotate(pair, angle):
    x1, x2 = pair
    return (x1 * math.cos(angle) - x2 * math.sin(angle), x2 * math.cos(angle) + x1 * math.sin(angle))


def report():
    types = layers_block_type()
    print("层的排列：", " ".join("A" if t == "attention" else "L" for t in types), "（A 全注意力，L 线性注意力）")
    print(f"embed_tokens.weight {(CONFIG['vocab_size'], CONFIG['hidden_size'])}: {CONFIG['vocab_size'] * CONFIG['hidden_size']:,}")
    for title, shapes in (("线性注意力层", linear_layer_shapes()), ("全注意力层", attention_layer_shapes())):
        print(title)
        for name, shape in shapes:
            print(f"  layers.N.{name} {shape}: {numel(shape):,}")
    embed, linear, full, n_linear, n_full, total = param_count()
    print(f"线性注意力层每层 {linear:,} × {n_linear}，全注意力层每层 {full:,} × {n_full}")
    print(f"合计 {total:,}（输出层与 embed_tokens 共享，不重复计算；不含视觉编码器与 MTP 层）")
    conv, temporal = linear_state_numbers()
    print(f"线性注意力层每条请求的状态：卷积 {conv} = {numel(conv):,} 个数，递推 {temporal} = {numel(temporal):,} 个数")
    print(f"全注意力层每个 token 的 K 和 V：{kv_numbers_per_token():,} 个数")
    print("GemmaRMSNorm([1, 2, 3, 4], weight=0) =", [round(v, 3) for v in gemma_rmsnorm([1, 2, 3, 4], [0] * 4)])
    print("sigmoid(2) =", round(sigmoid(2), 4), " sigmoid(-2) =", round(sigmoid(-2), 4))
    freq = rope_inv_freq()
    print(f"部分旋转：每头 {CONFIG['head_dim']} 维中旋转前 {rotary_dim()} 维，{len(freq)} 对，最后一对 {freq[-1]:.3g} 弧度/位置")
    print("交错 mRoPE 每对取哪一行位置：", "".join(str(a) for a in interleaved_axis()))


def self_test():
    types = layers_block_type()
    assert types[:4] == ["linear_attention"] * 3 + ["attention"]
    assert [i for i, t in enumerate(types) if t == "attention"] == [3, 7, 11, 15, 19, 23]
    a = dict(attention_layer_shapes())
    assert a["self_attn.qkv_proj.weight"] == (5120, 1024)
    assert a["self_attn.o_proj.weight"] == (1024, 2048)
    l = dict(linear_layer_shapes())
    assert l["linear_attn.in_proj_qkvz.weight"] == (8192, 1024)
    assert l["linear_attn.in_proj_ba.weight"] == (32, 1024)
    assert l["linear_attn.conv1d.weight"] == (6144, 1, 4)
    assert l["mlp.gate_up_proj.weight"] == (7168, 1024)
    embed, linear, full, n_linear, n_full, total = param_count()
    assert embed == 254_279_680 and linear == 21_555_360 and full == 18_352_640
    assert (n_linear, n_full) == (18, 6) and total == 752_393_024
    conv, temporal = linear_state_numbers()
    assert conv == (6144, 3) and temporal == (16, 128, 128) and numel(temporal) == 262_144
    assert kv_numbers_per_token() == 1024
    assert [round(v, 3) for v in gemma_rmsnorm([1, 2, 3, 4], [0] * 4)] == [0.365, 0.73, 1.095, 1.461]
    assert [round(v, 3) for v in gemma_rmsnorm([1, 2, 3, 4], [0.5] * 4)] == [0.548, 1.095, 1.643, 2.191]
    assert round(sigmoid(2), 4) == 0.8808 and round(sigmoid(-2), 4) == 0.1192
    assert round(silu(2), 4) == 1.7616
    assert rotary_dim() == 64 and sum(CONFIG["mrope_section"]) == rotary_dim() // 2
    freq = rope_inv_freq()
    assert len(freq) == 32 and freq[0] == 1.0 and abs(freq[-1] - 1.65e-7) < 0.01e-7
    axis = interleaved_axis()
    assert axis.count(0) == 11 and axis.count(1) == 11 and axis.count(2) == 10
    # 三行位置相同时，按 axis 从哪一行取余弦都一样，结果就是普通的一维旋转。
    pos = 7
    rows = [pos, pos, pos]
    assert all(rows[ax] * f == pos * f for ax, f in zip(axis, freq))
    # 两个向量各自按位置旋转后，点积只取决于位置差。
    q, k = (0.3, -1.2), (0.8, 0.5)
    dot = lambda u, v: u[0] * v[0] + u[1] * v[1]
    for m, n in [(5, 2), (103, 100)]:
        assert abs(dot(rotate(q, m * freq[0]), rotate(k, n * freq[0])) - dot(rotate(q, 3 * freq[0]), k)) < 1e-12
    print("OK: layer layout, shapes, 752,393,024 parameters, state sizes, GemmaRMSNorm, gate and RoPE checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
