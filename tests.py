import pytest
from config import ModelConfig, tiny_config


def test_defaults_are_qwen_0_5b():
    cfg = ModelConfig()
    assert cfg.head_dim == 64
    assert cfg.num_attention_heads // cfg.num_key_value_heads == 7


def test_matches_real_qwen_config():
    # Downloads only config.json (under 1 KB), not the weights.
    assert ModelConfig.from_pretrained("Qwen/Qwen2.5-0.5B") == ModelConfig()


def test_tiny_config():
    cfg = tiny_config(num_hidden_layers=1)
    assert cfg.head_dim == 16 and cfg.num_hidden_layers == 1


def test_bad_shapes_rejected():
    with pytest.raises(AssertionError):
        ModelConfig(hidden_size=100, num_attention_heads=3)
    with pytest.raises(AssertionError):
        ModelConfig(num_attention_heads=14, num_key_value_heads=4)


import torch
from model import RMSNorm


def test_rmsnorm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 896)
    mine, ref = RMSNorm(896, eps=1e-6), torch.nn.RMSNorm(896, eps=1e-6)
    w = torch.randn(896)
    with torch.no_grad():
        mine.weight.copy_(w)
        ref.weight.copy_(w)
    assert torch.allclose(mine(x), ref(x), atol=1e-6)


def test_rmsnorm_scale_invariant_and_keeps_dtype():
    norm = RMSNorm(64)
    x = torch.randn(2, 5, 64)
    assert torch.allclose(norm(x), norm(10 * x), atol=1e-5)
    assert list(dict(norm.named_parameters())) == ["weight"]
    norm_bf16 = norm.to(torch.bfloat16)
    assert norm_bf16(x.to(torch.bfloat16)).dtype == torch.bfloat16


import torch.nn.functional as F
from model import SwiGLU


def test_swiglu_shapes_params_names():
    cfg = tiny_config()
    ffn = SwiGLU(cfg)
    x = torch.randn(2, 5, cfg.hidden_size)
    assert ffn(x).shape == (2, 5, cfg.hidden_size)
    assert sum(p.numel() for p in ffn.parameters()) == 3 * cfg.hidden_size * cfg.intermediate_size
    assert sorted(n for n, _ in ffn.named_parameters()) == [
        "down_proj.weight", "gate_proj.weight", "up_proj.weight"]


def test_swiglu_matches_formula():
    torch.manual_seed(0)
    cfg = tiny_config()
    ffn = SwiGLU(cfg)
    x = torch.randn(2, 5, cfg.hidden_size)
    g = x @ ffn.gate_proj.weight.T      # Linear stores weight as (out, in)
    u = x @ ffn.up_proj.weight.T
    expected = (F.silu(g) * u) @ ffn.down_proj.weight.T
    assert torch.allclose(ffn(x), expected, atol=1e-5)


def test_swiglu_closed_gate_blocks_everything():
    cfg = tiny_config()
    ffn = SwiGLU(cfg)
    with torch.no_grad():
        ffn.gate_proj.weight.zero_()    # every gate = 0, so silu(0) = 0
    assert torch.all(ffn(torch.randn(2, 5, cfg.hidden_size)) == 0)


from model import RotaryEmbedding, apply_rope, rotate_half


def test_rotate_half_is_half_split():
    x = torch.tensor([1., 2., 3., 4.])
    assert torch.equal(rotate_half(x), torch.tensor([-3., -4., 1., 2.]))


def test_rope_inv_freq_and_tables():
    cfg = tiny_config()
    d = cfg.head_dim
    rope = RotaryEmbedding(cfg)
    f = rope.inv_freq
    assert f.shape == (d // 2,)
    assert torch.isclose(f[0], torch.tensor(1.0))                      # fastest pair: 1 rad/token
    assert torch.isclose(f[-1], torch.tensor(cfg.rope_theta ** (-(d - 2) / d)), rtol=1e-4)
    assert torch.all(f[1:] < f[:-1])                                   # each pair slower than the last
    assert "inv_freq" not in rope.state_dict()
    cos, sin = rope(torch.arange(10))
    assert cos.shape == sin.shape == (10, d)
    assert torch.allclose(cos[0], torch.ones(d)) and torch.allclose(sin[0], torch.zeros(d))  # position 0: no rotation
    assert torch.equal(cos[:, : d // 2], cos[:, d // 2 :])             # angles repeated twice


def test_rope_keeps_length_and_score_depends_only_on_distance():
    torch.manual_seed(0)
    cfg = tiny_config()
    d, T = cfg.head_dim, 20
    cos, sin = RotaryEmbedding(cfg)(torch.arange(T))
    q = torch.randn(d).expand(1, 1, T, d)   # the same q vector at every position
    k = torch.randn(d).expand(1, 1, T, d)   # the same k vector at every position
    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)   # rotation keeps length
    scores = (q_rot @ k_rot.transpose(-2, -1))[0, 0]                     # (T, T)
    assert torch.allclose(scores[:-1, :-1], scores[1:, 1:], atol=1e-4)   # shift both by 1 → same scores
    assert torch.isclose(scores[2, 5], scores[12, 15], atol=1e-4)        # the example from the explanation


from model import Attention


def _attn_setup(T=6):
    torch.manual_seed(0)
    cfg = tiny_config()                       # 4 query heads, 2 K/V heads, head_dim 16
    attn = Attention(cfg)
    cos, sin = RotaryEmbedding(cfg)(torch.arange(T))
    x = torch.randn(2, T, cfg.hidden_size)
    return cfg, attn, cos, sin, x


def test_attention_shapes_and_names():
    cfg, attn, cos, sin, x = _attn_setup()
    assert attn(x, cos, sin).shape == x.shape
    kv = cfg.num_key_value_heads * cfg.head_dim
    assert attn.k_proj.weight.shape == (kv, cfg.hidden_size)
    assert attn.v_proj.weight.shape == (kv, cfg.hidden_size)
    assert attn.q_proj.bias is not None and attn.o_proj.bias is None


def test_attention_is_causal():
    cfg, attn, cos, sin, x = _attn_setup()
    y1 = attn(x, cos, sin)
    x2 = x.clone()
    x2[:, 4:] = torch.randn_like(x2[:, 4:])  # change only tokens 4 and 5
    y2 = attn(x2, cos, sin)
    assert torch.allclose(y1[:, :4], y2[:, :4], atol=1e-6)   # tokens 0-3 must not notice


def test_attention_groups_heads_correctly():
    # Slow reference: loop over query heads, query head h reads K/V head h // n_rep.
    cfg, attn, cos, sin, x = _attn_setup()
    B, T, D = x.shape
    hd, n_rep = attn.head_dim, attn.n_rep
    q = attn.q_proj(x).view(B, T, attn.n_heads, hd).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_heads, hd).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.n_kv_heads, hd).transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin)
    allowed = torch.ones(T, T, dtype=torch.bool).tril()
    outs = []
    for h in range(attn.n_heads):
        g = h // n_rep
        s = (q[:, h] @ k[:, g].transpose(-2, -1)) / hd ** 0.5
        s = s.masked_fill(~allowed, float("-inf"))
        outs.append(F.softmax(s, dim=-1) @ v[:, g])
    expected = attn.o_proj(torch.cat(outs, dim=-1))
    assert torch.allclose(attn(x, cos, sin), expected, atol=1e-5)


from config import ModelConfig
from model import QwenForCausalLM


def test_full_model_shapes():
    cfg = tiny_config()
    lm = QwenForCausalLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 5))
    assert lm(ids).shape == (2, 5, cfg.vocab_size)


def test_names_match_qwen_checkpoint_and_weights_are_tied():
    lm = QwenForCausalLM(tiny_config())          # 2 layers
    keys = set(lm.state_dict())
    for k in ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
              "model.layers.0.self_attn.q_proj.bias", "model.layers.0.self_attn.k_proj.bias",
              "model.layers.1.mlp.down_proj.weight",
              "model.layers.1.post_attention_layernorm.weight"]:
        assert k in keys, k
    assert "lm_head.bias" not in keys
    assert not any("inv_freq" in k for k in keys)
    assert len(keys) == 2 * 12 + 3                  # 12 tensors per layer + embed, norm, lm_head
    assert lm.lm_head.weight is lm.model.embed_tokens.weight


def test_real_qwen_size_param_count():
    with torch.device("meta"):                      # shapes only, no memory used
        lm = QwenForCausalLM(ModelConfig())
    assert sum(p.numel() for p in lm.parameters()) == 494_032_768


def test_full_model_is_causal_and_can_learn():
    torch.manual_seed(0)
    cfg = tiny_config()
    lm = QwenForCausalLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    ids2 = ids.clone()
    ids2[:, 10:] = torch.randint(0, cfg.vocab_size, (2, 6))
    assert torch.allclose(lm(ids)[:, :10], lm(ids2)[:, :10], atol=1e-5)
    opt = torch.optim.AdamW(lm.parameters(), lr=3e-3)
    losses = []
    for _ in range(100):                            # overfit one batch
        logits = lm(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


from loader import load_qwen_weights


def test_loader_round_trip_and_tying():
    torch.manual_seed(0)
    src, dst = QwenForCausalLM(tiny_config()), QwenForCausalLM(tiny_config())
    sd = {k: v.to(torch.bfloat16) for k, v in src.state_dict().items() if k != "lm_head.weight"}
    load_qwen_weights(dst, sd)                       # like Qwen's file: bf16, no lm_head
    ids = torch.randint(0, 512, (1, 8))
    for k, v in sd.items():
        assert torch.equal(dst.state_dict()[k], v.float()), k
    assert torch.equal(dst.lm_head.weight, sd["model.embed_tokens.weight"].float())
    assert dst(ids).shape == (1, 8, 512)


def test_loader_rejects_bad_shape_and_missing():
    sd = {k: v.clone() for k, v in QwenForCausalLM(tiny_config()).state_dict().items()}
    bad = dict(sd); bad["model.layers.0.self_attn.q_proj.weight"] = sd["model.layers.0.self_attn.q_proj.bias"]
    with pytest.raises(ValueError):                  # the broadcasting trap
        load_qwen_weights(QwenForCausalLM(tiny_config()), bad)
    short = dict(sd); del short["model.norm.weight"]
    with pytest.raises(RuntimeError):                # a parameter left random
        load_qwen_weights(QwenForCausalLM(tiny_config()), short)
