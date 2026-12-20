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
