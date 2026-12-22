"""第 7 章的手算：Qwen2.5-0.5B-Instruct 每个模块的权重形状、参数量，以及 RMSNorm、SiLU、RoPE 的小例子。

配置取自 Qwen/Qwen2.5-0.5B-Instruct 的 config.json（修订 7ae5576）：
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json
只用 Python 标准库，不需要 GPU 或下载模型。
"""
import argparse
import math

CONFIG = {
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 32768,
    "tie_word_embeddings": True,
}


def shapes(c=CONFIG):
    """返回 (模块名, 权重形状) 列表，与 qwen2.py 里的模块一一对应。"""
    h, inter = c["hidden_size"], c["intermediate_size"]
    head_dim = h // c["num_attention_heads"]
    q_size = c["num_attention_heads"] * head_dim
    kv_size = c["num_key_value_heads"] * head_dim
    layer = [
        ("input_layernorm.weight", (h,)),
        ("self_attn.qkv_proj.weight", (q_size + 2 * kv_size, h)),
        ("self_attn.qkv_proj.bias", (q_size + 2 * kv_size,)),
        ("self_attn.o_proj.weight", (h, q_size)),
        ("post_attention_layernorm.weight", (h,)),
        ("mlp.gate_up_proj.weight", (2 * inter, h)),
        ("mlp.down_proj.weight", (h, inter)),
    ]
    return head_dim, q_size, kv_size, layer


def numel(shape):
    return math.prod(shape)


def param_count(c=CONFIG):
    _, _, _, layer = shapes(c)
    embed = c["vocab_size"] * c["hidden_size"]
    per_layer = sum(numel(s) for _, s in layer)
    final_norm = c["hidden_size"]
    lm_head = 0 if c["tie_word_embeddings"] else embed
    return embed, per_layer, embed + per_layer * c["num_hidden_layers"] + final_norm + lm_head


def rmsnorm(x, eps=CONFIG["rms_norm_eps"]):
    """与 RMSNorm.forward_native 相同的公式，权重取全 1。"""
    rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v / rms for v in x]


def silu(x):
    return x / (1 + math.exp(-x))


def rope_inv_freq(c=CONFIG):
    """RotaryEmbedding._compute_inv_freq：每一对维度的旋转速度（弧度/位置）。"""
    head_dim = c["hidden_size"] // c["num_attention_heads"]
    return [1.0 / c["rope_theta"] ** (i / head_dim) for i in range(0, head_dim, 2)]


def rotate(pair, angle):
    """apply_rotary_emb 对一对数 (x1, x2) 做的事。"""
    x1, x2 = pair
    return (x1 * math.cos(angle) - x2 * math.sin(angle), x2 * math.cos(angle) + x1 * math.sin(angle))


def report():
    head_dim, q_size, kv_size, layer = shapes()
    embed, per_layer, total = param_count()
    print(f"head_dim = {head_dim}, q_size = {q_size}, kv_size = {kv_size}")
    print(f"embed_tokens.weight {(CONFIG['vocab_size'], CONFIG['hidden_size'])}: {embed:,}")
    for name, shape in layer:
        print(f"  layers.N.{name} {shape}: {numel(shape):,}")
    print(f"每层 {per_layer:,}，24 层 {per_layer * CONFIG['num_hidden_layers']:,}")
    print(f"合计 {total:,}（输出层与 embed_tokens 共享，不重复计算）；bf16 约 {total * 2 / 1e9:.2f} GB")
    print("RMSNorm([1, 2, 3, 4]) =", [round(v, 3) for v in rmsnorm([1, 2, 3, 4])])
    print("SiLU(2) =", round(silu(2), 4), " SiLU(-2) =", round(silu(-2), 4))
    freq = rope_inv_freq()
    print(f"RoPE：{len(freq)} 对维度，第 0 对 {freq[0]:g} 弧度/位置，最后一对 {freq[-1]:.3g} 弧度/位置")


def self_test():
    head_dim, q_size, kv_size, layer = shapes()
    assert (head_dim, q_size, kv_size) == (64, 896, 128)
    assert dict(layer)["self_attn.qkv_proj.weight"] == (1152, 896)
    assert dict(layer)["mlp.gate_up_proj.weight"] == (9728, 896)
    embed, per_layer, total = param_count()
    assert embed == 136_134_656 and per_layer == 14_912_384 and total == 494_032_768
    assert [round(v, 3) for v in rmsnorm([1, 2, 3, 4])] == [0.365, 0.73, 1.095, 1.461]
    assert round(silu(2), 4) == 1.7616 and round(silu(-2), 4) == -0.2384
    freq = rope_inv_freq()
    assert len(freq) == 32 and freq[0] == 1.0 and abs(freq[-1] - 1.54e-6) < 0.01e-6
    # 两个向量各自按位置旋转后，点积只取决于位置差。
    q, k = (0.3, -1.2), (0.8, 0.5)
    dot = lambda a, b: a[0] * b[0] + a[1] * b[1]
    for m, n in [(5, 2), (103, 100)]:
        assert abs(dot(rotate(q, m * freq[0]), rotate(k, n * freq[0])) - dot(rotate(q, 3 * freq[0]), k)) < 1e-12
    print("OK: shapes, 494,032,768 parameters, RMSNorm, SiLU and RoPE checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
