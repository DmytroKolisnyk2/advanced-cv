import argparse
import json
import subprocess
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from ownvlm.config import load_config
from ownvlm.nanovlm import build_ready


def reference_modules(path, repo):
    sys.path.insert(0, path)
    from models.config import VLMConfig
    from models.language_model import LanguageModel
    from models.modality_projector import ModalityProjector
    from models.vision_transformer import ViT

    cfg = VLMConfig(**json.load(open(hf_hub_download(repo, "config.json"))))
    state = load_file(hf_hub_download(repo, "model.safetensors"))
    state["decoder.token_embedding.weight"] = state["decoder.head.weight"]
    parts = {"vision_encoder.": ViT(cfg), "decoder.": LanguageModel(cfg), "MP.": ModalityProjector(cfg)}
    for prefix, module in parts.items():
        module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        module.eval()
    return parts["vision_encoder."], parts["decoder."], parts["MP."]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to a checkout of github.com/huggingface/nanoVLM")
    args = parser.parse_args()
    cfg = load_config()
    ours = build_ready(cfg).eval()
    vit, decoder, projector = reference_modules(args.reference, cfg["model"]["ready"])

    torch.manual_seed(0)
    images = torch.randint(0, 256, (2, 512, 512, 3), dtype=torch.uint8)
    prompts = ["Provide a one-sentence caption for the provided image.", "Find the object: left zebra"]
    answers = ["A dog runs on the beach.", "[046, 120, 517, 880]"]

    ref_tokens = projector(vit(images.permute(0, 3, 1, 2).float() / 255))
    our_tokens = ours.encode_images(images)
    report = {"image_tokens_max_abs_diff": (ref_tokens - our_tokens).abs().max().item(),
              "image_tokens_scale": ref_tokens.abs().mean().item(), "logits_max_abs_diff": 0.0, "argmax_agreement": 1.0}
    for i in range(len(prompts)):
        embeds, attention, _, _ = ours.build(our_tokens[i:i + 1], prompts[i:i + 1], answers[i:i + 1])
        our_logits = ours.lm.lm_head(ours.lm.model(inputs_embeds=embeds, attention_mask=attention).last_hidden_state)
        ref_logits = decoder.head(decoder(embeds)[0])
        report["logits_max_abs_diff"] = max(report["logits_max_abs_diff"], (ref_logits - our_logits).abs().max().item())
        report["logits_scale"] = ref_logits.abs().mean().item()
        report["argmax_agreement"] = min(report["argmax_agreement"],
                                         (ref_logits.argmax(-1) == our_logits.argmax(-1)).float().mean().item())
    head = subprocess.run(["git", "-C", args.reference, "rev-parse", "HEAD"], capture_output=True, text=True)
    report["reference_commit"] = head.stdout.strip()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
