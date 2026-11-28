import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ownvlm.boxes import flip_cells, format_box, swap_left_right, to_grid
from ownvlm.config import data_root


def load_flickr(cfg, split):
    meta = pd.read_parquet(data_root(cfg) / "flickr30k" / "meta.parquet")
    return meta[meta["split"] == split].reset_index(drop=True)


def load_refs(cfg, split):
    refs = pd.read_parquet(data_root(cfg) / "refcoco" / "refs.parquet")
    return refs[refs["split"] == split].reset_index(drop=True)


def load_scenes(cfg, split):
    images = pd.read_parquet(data_root(cfg) / "refcoco" / "images.parquet")
    return images[images["split"] == split].reset_index(drop=True)


def store_path(cfg, dataset):
    return data_root(cfg) / ("flickr30k" if dataset == "flickr" else "coco") / "images.npy"


def caption_examples(frame, per_caption):
    examples = []
    for item in frame.itertuples():
        captions = [str(c) for c in item.captions]
        if per_caption:
            examples += [{"task": "caption", "row": int(item.row), "image": int(item.row), "answer": c, "refs": captions}
                         for c in captions]
        else:
            examples.append({"task": "caption", "row": int(item.row), "image": int(item.row), "answer": captions[0],
                             "refs": captions})
    return examples


def object_examples(refs, task, per_phrase=True):
    examples = []
    for item in refs.itertuples():
        phrases = [str(p) for p in item.phrases]
        base = {"task": task, "row": int(item.row), "image": int(item.image_id), "ref_id": int(item.ref_id),
                "box": [float(v) for v in item.box], "width": int(item.width), "height": int(item.height),
                "cells": to_grid(item.box, item.width, item.height), "category_id": int(item.category_id),
                "n_same": int(item.n_same), "refs": phrases}
        if per_phrase:
            examples += [dict(base, phrase=p, sent_id=int(s)) for p, s in zip(phrases, item.sent_ids)]
        else:
            examples.append(dict(base, phrase=phrases[0], sent_id=int(item.sent_ids[0])))
    return examples


def training_examples(cfg):
    train = cfg["train"]
    if train["dataset"] == "flickr":
        return caption_examples(load_flickr(cfg, "train"), per_caption=True)
    refs = load_refs(cfg, "train")
    examples = []
    if "find" in train["tasks"]:
        examples += object_examples(refs, "find")
    if "describe" in train["tasks"]:
        examples += object_examples(refs, "describe")
    if "caption" in train["tasks"]:
        examples += caption_examples(load_scenes(cfg, "train"), per_caption=True)
    return examples


def render(example, prompts, style, flip=False, swap_text=True):
    task = example["task"]
    if task == "caption":
        answer = swap_left_right(example["answer"]) if flip and swap_text else example["answer"]
        return prompts["caption"], answer
    cells = flip_cells(example["cells"]) if flip else example["cells"]
    phrase = swap_left_right(example["phrase"]) if flip and swap_text else example["phrase"]
    box = format_box(cells, style)
    if task == "find":
        return prompts["find"].format(phrase=phrase), box
    return prompts["describe"].format(box=box), phrase


class ExampleDataset(Dataset):
    def __init__(self, examples, store, prompts, style, image_mode="true", flip=False, swap_text=True, flip_aug=0.0):
        self.examples = examples
        self.store_file = str(store)
        self.store = None
        self.prompts = prompts
        self.style = style
        self.image_mode = image_mode
        self.flip = flip
        self.swap_text = swap_text
        self.flip_aug = flip_aug
        self.other = other_rows(examples) if image_mode == "other" else None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        if self.store is None:
            self.store = np.load(self.store_file, mmap_mode="r")
        example = self.examples[index]
        flip = self.flip or (self.flip_aug > 0 and torch.rand(()).item() < self.flip_aug)
        if self.image_mode == "zeros":
            image = torch.zeros(self.store.shape[1:], dtype=torch.uint8)
        else:
            row = self.other[index] if self.image_mode == "other" else example["row"]
            image = torch.from_numpy(np.array(self.store[row]))
        if flip:
            image = image.flip(1)
        prompt, answer = render(example, self.prompts, self.style, flip, self.swap_text)
        return {"image": image, "prompt": prompt, "answer": answer, "index": index}


def other_rows(examples):
    rows = np.array([e["row"] for e in examples])
    unique = np.unique(rows)
    position = np.searchsorted(unique, rows)
    return unique[(position + len(unique) // 2) % len(unique)]


def collate(items):
    return {"image": torch.stack([i["image"] for i in items]), "prompt": [i["prompt"] for i in items],
            "answer": [i["answer"] for i in items], "index": torch.tensor([i["index"] for i in items])}


def epoch_batches(n, batch_size, seed, start_step, total_steps):
    per_epoch = n // batch_size
    batches = []
    step = start_step
    while step < total_steps:
        epoch, offset = divmod(step, per_epoch)
        order = np.random.default_rng([seed, epoch]).permutation(n)
        for b in range(offset, per_epoch):
            if step >= total_steps:
                break
            batches.append(order[b * batch_size:(b + 1) * batch_size].tolist())
            step += 1
    return batches


def train_loader(dataset, batches, workers):
    return DataLoader(dataset, batch_sampler=batches, collate_fn=collate, num_workers=workers,
                      persistent_workers=False, pin_memory=True)


def eval_loader(dataset, batch_size, workers):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=workers,
                      pin_memory=True)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]
