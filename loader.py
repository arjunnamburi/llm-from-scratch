import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from config import ModelConfig
from model import QwenForCausalLM


def load_qwen_weights(model, sd):
    params = dict(model.named_parameters())
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    loaded = set()
    for name, tensor in sd.items():
    #   - name == "lm_head.weight" and tied   -> skip
        if(name == "lm_head.weight"):
            continue
    #   - name not in params                  -> raise KeyError(name)
        if name not in params:
            raise KeyError(name)
    #   - shapes differ                       -> raise ValueError(name, both shapes)
        if tensor.shape != params[name].shape:
            raise ValueError(name,tensor.shape,params[name].shape)
    #   - copy it in (under no_grad), add name to loaded
        with torch.no_grad():
            params[name].copy_(tensor)
            loaded.add(name)
    # after the loop: names in params but not in loaded -> raise, listing them
    missing = set(params) - loaded
    if missing:
        raise RuntimeError(f"not loaded: {sorted(missing)}")

    return model


def load_qwen(repo_id="Qwen/Qwen2.5-0.5B"):
    config = ModelConfig.from_pretrained(repo_id)
    model = QwenForCausalLM(config)
    sd = load_file(hf_hub_download(repo_id, "model.safetensors"))
    load_qwen_weights(model, sd)
    return model.eval()
