import torch
import yaml

from ownvlm.config import ROOT
from ownvlm.lora import add_lora, merge_lora, strip_lora
from ownvlm.model import build_own

CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"


def fresh_model(cfg):
    if cfg["model"]["kind"] == "ready":
        from ownvlm.nanovlm import build_ready
        return build_ready(cfg)
    return build_own(cfg)


def lineage(cfg):
    chain = [cfg]
    while chain[0]["model"].get("init_from"):
        parent = CHECKPOINTS / chain[0]["model"]["init_from"] / "config.yaml"
        chain.insert(0, yaml.safe_load(parent.read_text()))
    return chain


def uses_location_tokens(cfg):
    return cfg["box_format"] == "loc" and cfg["train"]["dataset"] == "refcoco"


def prepare(model, cfg):
    if uses_location_tokens(cfg):
        model.add_location_tokens()
    if getattr(model, "embedding_hook", None) is not None:
        model.embedding_hook.remove()
        model.embedding_hook = None
    model.requires_grad_(False)
    model.connector.requires_grad_(cfg["train"].get("train_connector", True))
    regime = cfg["train"]["regime"]
    if regime in ("lora", "lora_image"):
        spec = cfg["train"]["lora"]
        context = model.lora_context if regime == "lora_image" else None
        add_lora(model.lm, spec["targets"], spec["r"], spec["alpha"], spec["dropout"], context)
    elif regime == "full":
        model.lm.requires_grad_(True)
    if model.loc_start is not None and regime != "full":
        weight = model.lm.get_input_embeddings().weight
        weight.requires_grad_(True)
        mask = torch.zeros(weight.shape[0], 1)
        mask[model.loc_start:] = 1
        model.embedding_hook = weight.register_hook(lambda grad: grad * mask.to(grad))
    return model


def partial_embedding(model):
    return getattr(model, "embedding_hook", None) is not None


def trainable_state(model):
    embedding = model.lm.get_input_embeddings().weight
    state = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter is embedding and partial_embedding(model):
            state["loc_rows"] = parameter.detach()[model.loc_start:].cpu().clone()
        else:
            state[name] = parameter.detach().cpu().clone()
    return state


def load_trainable(model, state):
    state = dict(state)
    rows = state.pop("loc_rows", None)
    result = model.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    if rows is not None:
        model.lm.get_input_embeddings().weight.data[model.loc_start:] = rows.to(model.device)


def trained(cfg):
    return cfg["train"]["examples"] > 0 or "grpo" in cfg


def apply(model, cfg, weights="final.pt"):
    prepare(model, cfg)
    if trained(cfg):
        load_trainable(model, torch.load(CHECKPOINTS / cfg["name"] / weights, map_location="cpu"))
    merge_lora(model.lm)


def ancestors(model, cfg, chain):
    for link in chain[:-1]:
        apply(model, link)
    if cfg["model"].get("drop_parent_adapters"):
        strip_lora(model.lm)


def restore(cfg):
    chain = lineage(cfg)
    model = fresh_model(chain[0])
    ancestors(model, cfg, chain)
    apply(model, cfg)
    return model.requires_grad_(False).eval()


def start(cfg):
    chain = lineage(cfg)
    model = fresh_model(chain[0])
    ancestors(model, cfg, chain)
    return prepare(model, cfg)


def root_config(cfg):
    return lineage(cfg)[0]


def save_config(cfg):
    path = CHECKPOINTS / cfg["name"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = RESULTS / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
