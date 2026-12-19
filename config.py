from dataclasses import dataclass, fields, replace
import json


@dataclass
class ModelConfig:
    # Field names copy Hugging Face's Qwen2 config.json exactly,
    # so a real Qwen config loads straight into this class.
    vocab_size: int = 151936             # tokenizer size (Part 2)
    hidden_size: int = 896               # d_model: width of the residual stream
    intermediate_size: int = 4864        # SwiGLU hidden width
    num_hidden_layers: int = 24          # number of transformer blocks
    num_attention_heads: int = 14        # query heads
    num_key_value_heads: int = 2         # K/V heads (GQA: 7 query heads share each)
    max_position_embeddings: int = 32768 # longest sequence RoPE is set up for
    rope_theta: float = 1_000_000.0      # RoPE base frequency
    rms_norm_eps: float = 1e-6           # RMSNorm epsilon
    tie_word_embeddings: bool = True     # output head reuses the embedding matrix
    hidden_act: str = "silu"             # activation inside SwiGLU

    def __post_init__(self):
        assert self.hidden_size % self.num_attention_heads == 0, "hidden_size must split evenly across heads"
        assert self.num_attention_heads % self.num_key_value_heads == 0, "query heads must group evenly over K/V heads"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})  # ignore extra HF keys

    @classmethod
    def from_pretrained(cls, repo_id: str = "Qwen/Qwen2.5-0.5B") -> "ModelConfig":
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo_id, "config.json")) as f:
            return cls.from_dict(json.load(f))


def tiny_config(**overrides) -> ModelConfig:
    """A toy-sized config so tests run in milliseconds on CPU."""
    base = ModelConfig(vocab_size=512, hidden_size=64, intermediate_size=128,
                       num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, max_position_embeddings=256)
    return replace(base, **overrides)
