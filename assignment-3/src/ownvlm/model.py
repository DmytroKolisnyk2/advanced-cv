import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, SiglipVisionModel

from ownvlm.boxes import GRID, LOC_TOKENS
from ownvlm.connectors import build_connector

USER = "<|im_start|>user\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"


def chat(prompt):
    return USER + prompt + ASSISTANT


class VLM(nn.Module):
    def __init__(self, vision, connector, lm, tokenizer, image_scale="siglip", image_prefix=""):
        super().__init__()
        self.vision = vision.eval().requires_grad_(False)
        self.connector = connector
        self.lm = lm
        self.tokenizer = tokenizer
        self.image_scale = image_scale
        self.prefix_ids = tokenizer(USER + image_prefix, add_special_tokens=False).input_ids
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id
        self.base_vocab = lm.get_input_embeddings().weight.shape[0]
        self.loc_start = None
        self.lora_context = {"image_mask": None}

    @property
    def device(self):
        return next(self.connector.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    def encode_images(self, images, permute_seeds=None):
        pixels = images.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        if self.image_scale == "siglip":
            pixels = (pixels - 0.5) / 0.5
        with torch.no_grad():
            features = self.vision(pixel_values=pixels).last_hidden_state
        tokens = self.connector(features)
        if permute_seeds is not None:
            order = torch.stack([torch.randperm(tokens.shape[1], generator=torch.Generator().manual_seed(int(seed)))
                                 for seed in permute_seeds]).to(tokens.device)
            tokens = torch.gather(tokens, 1, order.unsqueeze(-1).expand_as(tokens))
        return tokens

    def build(self, image_tokens, prompts, answers=None, max_answer_tokens=64, left_pad=False):
        encode = lambda texts: self.tokenizer(texts, add_special_tokens=False).input_ids
        n_image = 0 if image_tokens is None else image_tokens.shape[1]
        head = self.prefix_ids + [self.pad] * n_image
        prompt_ids = encode([p + ASSISTANT for p in prompts])
        answer_ids = [a[:max_answer_tokens] + [self.eos] for a in encode(answers)] if answers is not None else None
        rows = [head + p + (answer_ids[i] if answer_ids else []) for i, p in enumerate(prompt_ids)]
        length = max(len(row) for row in rows)
        ids = torch.full((len(rows), length), self.pad, dtype=torch.long)
        labels = torch.full((len(rows), length), -100, dtype=torch.long)
        attention = torch.zeros((len(rows), length), dtype=torch.long)
        image_mask = torch.zeros((len(rows), length), dtype=torch.bool)
        for i, row in enumerate(rows):
            start = length - len(row) if left_pad else 0
            ids[i, start:start + len(row)] = torch.tensor(row)
            attention[i, start:start + len(row)] = 1
            image_mask[i, start + len(self.prefix_ids):start + len(head)] = True
            if answer_ids:
                answer = answer_ids[i]
                labels[i, start + len(row) - len(answer):start + len(row)] = torch.tensor(answer)
        device = self.device
        embeds = self.lm.get_input_embeddings()(ids.to(device))
        image_mask = image_mask.to(device)
        if n_image:
            embeds = embeds.masked_scatter(image_mask.unsqueeze(-1), image_tokens.to(embeds.dtype))
        return embeds, attention.to(device), labels.to(device), image_mask

    def nll(self, images, prompts, answers, use_image=True, permute_seeds=None, max_answer_tokens=64, image_tokens=None):
        if image_tokens is None and use_image:
            image_tokens = self.encode_images(images, permute_seeds)
        embeds, attention, labels, self.lora_context["image_mask"] = self.build(image_tokens, prompts, answers,
                                                                              max_answer_tokens)
        hidden = self.lm.model(inputs_embeds=embeds, attention_mask=attention).last_hidden_state
        self.lora_context["image_mask"] = None
        targets = labels[:, 1:]
        keep = targets != -100
        logits = self.lm.lm_head(hidden[:, :-1][keep])
        token_nll = F.cross_entropy(logits.float(), targets[keep], reduction="none")
        per_example = torch.zeros(len(prompts), device=token_nll.device).index_add_(0, keep.nonzero()[:, 0], token_nll)
        return token_nll.mean(), per_example, keep.sum(1)

    @torch.no_grad()
    def generate(self, images, prompts, max_new_tokens, use_image=True, permute_seeds=None, num_beams=1,
                 sample=False, temperature=1.0, num_return=1, image_tokens=None):
        if image_tokens is None and use_image:
            image_tokens = self.encode_images(images, permute_seeds)
        embeds, attention, _, self.lora_context["image_mask"] = self.build(image_tokens, prompts, left_pad=True)
        config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sample, num_beams=num_beams,
                                  temperature=temperature if sample else None, top_k=0 if sample else None,
                                  num_return_sequences=num_return, eos_token_id=self.eos, pad_token_id=self.pad,
                                  repetition_penalty=1.0)
        ids = self.lm.generate(inputs_embeds=embeds, attention_mask=attention, generation_config=config)
        self.lora_context["image_mask"] = None
        return [text.strip() for text in self.tokenizer.batch_decode(ids, skip_special_tokens=True)], ids

    def add_location_tokens(self):
        if self.loc_start is not None:
            return
        digit_ids = [self.tokenizer(str(d), add_special_tokens=False).input_ids[0] for d in range(10)]
        self.loc_start = self.lm.get_input_embeddings().weight.shape[0]
        self.tokenizer.add_tokens(LOC_TOKENS)
        self.lm.resize_token_embeddings(self.loc_start + GRID, mean_resizing=False)
        weight = self.lm.get_input_embeddings().weight
        with torch.no_grad():
            digits = weight[digit_ids]
            for value in range(GRID):
                h, t, u = (int(ch) for ch in f"{value:03d}")
                weight[self.loc_start + value] = (4 * digits[h] + 2 * digits[t] + digits[u]) / 7


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)


def load_vision(name):
    vision = SiglipVisionModel.from_pretrained(name, dtype=torch.float32)
    drop_pooling_head(vision)
    return vision


def drop_pooling_head(vision):
    vision.use_head = False
    if hasattr(vision, "head"):
        del vision.head


def load_lm(name):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)


def build_own(cfg):
    spec = cfg["model"]
    vision = load_vision(spec["vision"])
    lm = load_lm(spec["lm"])
    grid = vision.config.image_size // vision.config.patch_size
    connector = build_connector(spec["connector"], vision.config.hidden_size, lm.config.hidden_size, grid)
    return VLM(vision, connector, lm, load_tokenizer(spec["lm"]))


def count_parameters(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
