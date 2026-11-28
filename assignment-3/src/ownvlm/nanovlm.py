import json

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, SiglipVisionConfig, SiglipVisionModel

from ownvlm.connectors import ShuffleLinear
from ownvlm.model import VLM, drop_pooling_head


def vision_state(state, blocks):
    out = {
        "embeddings.patch_embedding.weight": state["vision_encoder.patch_embedding.conv.weight"],
        "embeddings.patch_embedding.bias": state["vision_encoder.patch_embedding.conv.bias"],
        "embeddings.position_embedding.weight": state["vision_encoder.patch_embedding.position_embedding"][0],
        "post_layernorm.weight": state["vision_encoder.layer_norm.weight"],
        "post_layernorm.bias": state["vision_encoder.layer_norm.bias"],
    }
    for i in range(blocks):
        src, dst = f"vision_encoder.blocks.{i}.", f"encoder.layers.{i}."
        for kind in ("weight", "bias"):
            q, k, v = state[f"{src}attn.qkv_proj.{kind}"].chunk(3, dim=0)
            out[f"{dst}self_attn.q_proj.{kind}"] = q
            out[f"{dst}self_attn.k_proj.{kind}"] = k
            out[f"{dst}self_attn.v_proj.{kind}"] = v
            out[f"{dst}self_attn.out_proj.{kind}"] = state[f"{src}attn.out_proj.{kind}"]
            out[f"{dst}layer_norm1.{kind}"] = state[f"{src}ln1.{kind}"]
            out[f"{dst}layer_norm2.{kind}"] = state[f"{src}ln2.{kind}"]
            out[f"{dst}mlp.fc1.{kind}"] = state[f"{src}mlp.fc1.{kind}"]
            out[f"{dst}mlp.fc2.{kind}"] = state[f"{src}mlp.fc2.{kind}"]
    return out


def language_state(state, blocks):
    out = {"model.embed_tokens.weight": state["decoder.head.weight"],
           "lm_head.weight": state["decoder.head.weight"],
           "model.norm.weight": state["decoder.norm.weight"]}
    names = {"attn.q_proj": "self_attn.q_proj", "attn.k_proj": "self_attn.k_proj", "attn.v_proj": "self_attn.v_proj",
             "attn.out_proj": "self_attn.o_proj", "mlp.gate_proj": "mlp.gate_proj", "mlp.up_proj": "mlp.up_proj",
             "mlp.down_proj": "mlp.down_proj", "norm1": "input_layernorm", "norm2": "post_attention_layernorm"}
    for i in range(blocks):
        for src, dst in names.items():
            out[f"model.layers.{i}.{dst}.weight"] = state[f"decoder.blocks.{i}.{src}.weight"]
    return out


def build_ready(cfg):
    repo = cfg["model"]["ready"]
    ready_cfg = json.load(open(hf_hub_download(repo, "config.json")))
    state = load_file(hf_hub_download(repo, "model.safetensors"))

    vision_cfg = SiglipVisionConfig.from_pretrained(ready_cfg["vit_model_type"])
    vision = SiglipVisionModel(vision_cfg).to(torch.float32)
    drop_pooling_head(vision)
    missing = vision.load_state_dict(vision_state(state, ready_cfg["vit_n_blocks"]), strict=True)
    assert not missing.missing_keys and not missing.unexpected_keys

    tokenizer = AutoTokenizer.from_pretrained(ready_cfg["lm_tokenizer"], extra_special_tokens=ready_cfg["vlm_extra_tokens"])
    assert len(tokenizer) == ready_cfg["lm_vocab_size"], len(tokenizer)
    lm_cfg = AutoConfig.from_pretrained(ready_cfg["lm_model_type"])
    lm_cfg.vocab_size = ready_cfg["lm_vocab_size"]
    lm = AutoModelForCausalLM.from_config(lm_cfg).to(torch.float32)
    lm.load_state_dict(language_state(state, ready_cfg["lm_n_blocks"]), strict=True)
    lm.tie_weights()

    grid = ready_cfg["vit_img_size"] // ready_cfg["vit_patch_size"]
    connector = ShuffleLinear(ready_cfg["vit_hidden_dim"], ready_cfg["lm_hidden_dim"], ready_cfg["mp_pixel_shuffle_factor"], grid)
    connector.proj.weight.data.copy_(state["MP.proj.weight"])
    return VLM(vision, connector, lm, tokenizer, image_scale=cfg["model"].get("ready_image_scale", "unit"),
               image_prefix=ready_cfg["vlm_extra_tokens"]["global_image_token"])
