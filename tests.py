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
