import numpy as np
import torch

from ownvlm.boxes import decode_answer, flip_box, has_left_right, has_spatial_word, iou
from ownvlm.data import (ExampleDataset, caption_examples, eval_loader, load_flickr, load_refs, load_scenes,
                         object_examples, store_path)
from ownvlm.metrics import (IOU_THRESHOLD, binomial_ci, bleu_bootstrap, caption_scores, cluster_bootstrap,
                            find_summary)
from ownvlm.model import chat
from ownvlm.train import autocast

VARIANTS = ("true", "other", "permuted", "zeros", "none")


def loader_for(cfg, examples, dataset, variant="true", flip=False, swap_text=True):
    mode = variant if variant in ("other", "zeros") else "true"
    data = ExampleDataset(examples, store_path(cfg, dataset), cfg["prompts"], cfg["box_format"], image_mode=mode,
                          flip=flip, swap_text=swap_text)
    return eval_loader(data, cfg["eval"]["batch_size"], cfg["eval"]["workers"])


def variant_arguments(variant, batch):
    return {"use_image": variant != "none",
            "permute_seeds": batch["index"].tolist() if variant == "permuted" else None}


@torch.no_grad()
def answer_nll(model, cfg, examples, dataset, variant="true"):
    nll, tokens = np.zeros(len(examples)), np.zeros(len(examples))
    for batch in loader_for(cfg, examples, dataset, variant):
        with autocast(model.device):
            _, per_example, counts = model.nll(batch["image"], batch["prompt"], batch["answer"],
                                               max_answer_tokens=cfg["train"]["max_answer_tokens"],
                                               **variant_arguments(variant, batch))
        nll[batch["index"].numpy()] = per_example.float().cpu().numpy()
        tokens[batch["index"].numpy()] = counts.cpu().numpy()
    return nll, tokens


def caption_gaps(model, cfg, examples, dataset, variants=("true", "other", "permuted", "none")):
    images = [e["image"] for e in examples]
    n_boot = cfg["eval"]["bootstrap"]
    out, nlls = {}, {}
    for variant in variants:
        nlls[variant], tokens = answer_nll(model, cfg, examples, dataset, variant)
        out[f"loss_{variant}"] = float(nlls[variant].sum() / tokens.sum())
        if variant == "true":
            out["loss_true_ci"] = list(cluster_bootstrap(nlls["true"], images, n_boot, weights=tokens))
        else:
            out[f"gap_{variant}"] = out[f"loss_{variant}"] - out["loss_true"]
            out[f"gap_{variant}_ci"] = list(cluster_bootstrap(nlls[variant] - nlls["true"], images, n_boot, weights=tokens))
    out["captions"], out["images"] = len(examples), len(set(images))
    rows = [{"image": e["image"], "caption": e["answer"], "tokens": int(tokens[i]),
             **{f"nll_{v}": float(nlls[v][i]) for v in nlls}} for i, e in enumerate(examples)]
    return out, rows


@torch.no_grad()
def generate_answers(model, cfg, examples, dataset, max_new_tokens, variant="true", flip=False, swap_text=True,
                     num_beams=None):
    answers = [None] * len(examples)
    for batch in loader_for(cfg, examples, dataset, variant, flip, swap_text):
        with autocast(model.device):
            texts, _ = model.generate(batch["image"], batch["prompt"], max_new_tokens,
                                      num_beams=num_beams or cfg["eval"]["num_beams"], **variant_arguments(variant, batch))
        for index, text in zip(batch["index"].tolist(), texts):
            answers[index] = text
    return answers


def caption_generation(model, cfg, examples, dataset, variant="true", num_beams=None):
    captions = generate_answers(model, cfg, examples, dataset, cfg["eval"]["caption_max_new_tokens"], variant,
                                num_beams=num_beams)
    summary, stats, cider = caption_scores(captions, [e["refs"] for e in examples])
    summary["bleu4_ci"] = list(bleu_bootstrap(stats, cfg["eval"]["bootstrap"]))
    summary["cider_ci"] = list(cluster_bootstrap(cider, np.arange(len(cider)), cfg["eval"]["bootstrap"]))
    summary["n"] = len(examples)
    rows = [{"image": e["image"], "caption": c, "cider": float(s), "refs": e["refs"]}
            for e, c, s in zip(examples, captions, cider)]
    return summary, rows


def score_boxes(examples, answers, style, flip=False):
    rows = []
    for example, text in zip(examples, answers):
        target = flip_box(example["box"], example["width"]) if flip else example["box"]
        box, flags = decode_answer(text, style, example["width"], example["height"])
        overlap = float(iou(box, target)) if box is not None else 0.0
        rows.append({"sent_id": example["sent_id"], "ref_id": example["ref_id"], "image": example["image"],
                     "width": example["width"], "phrase": example["phrase"], "answer": text, "box": box,
                     "target": target, "iou": overlap,
                     "hit": overlap >= IOU_THRESHOLD, "parsed": box is not None, "flags": sorted(flags)})
    return rows


def find_metrics(rows, n_boot):
    ious = np.array([r["iou"] for r in rows])
    parsed = np.array([r["parsed"] for r in rows])
    hits = ious >= IOU_THRESHOLD
    images = [r["image"] for r in rows]
    summary = find_summary(ious, parsed)
    summary["acc_ci_images"] = list(cluster_bootstrap(hits, images, n_boot))
    summary["acc_ci_binomial"] = list(binomial_ci(hits))
    summary["mean_iou_ci_images"] = list(cluster_bootstrap(ious, images, n_boot))
    summary["images"] = len(set(images))
    flags = [f for r in rows for f in r["flags"]]
    summary["flags"] = {name: flags.count(name) / len(rows) for name in sorted(set(flags))}
    return summary


def find_eval(model, cfg, examples, variant="true", flip=False, swap_text=True):
    answers = generate_answers(model, cfg, examples, "refcoco", cfg["eval"]["box_max_new_tokens"], variant, flip,
                               swap_text, num_beams=1)
    rows = score_boxes(examples, answers, cfg["box_format"], flip)
    return find_metrics(rows, cfg["eval"]["bootstrap"]), rows


def flip_report(plain, mirrored, photo_only, n_boot):
    consistent, both = [], []
    for r, m in zip(plain, mirrored):
        ok = r["parsed"] and m["parsed"]
        both.append(ok)
        consistent.append(bool(ok and iou(flip_box(r["box"], r["width"]), m["box"]) >= IOU_THRESHOLD))
    images = [r["image"] for r in plain]
    sided = np.array([has_left_right(r["phrase"]) for r in plain])
    report = {"consistent": float(np.mean(consistent)),
              "consistent_ci": list(cluster_bootstrap(consistent, images, n_boot)),
              "both_parsed": float(np.mean(both))}
    for name, mask in (("left_right", sided), ("no_left_right", ~sided)):
        report[name] = {
            "n": int(mask.sum()),
            "acc_plain": float(np.mean([r["hit"] for r, keep in zip(plain, mask) if keep])),
            "acc_mirrored_with_swapped_words": float(np.mean([r["hit"] for r, keep in zip(mirrored, mask) if keep])),
            "acc_mirrored_photo_only": float(np.mean([r["hit"] for r, keep in zip(photo_only, mask) if keep])),
            "consistent": float(np.mean([c for c, keep in zip(consistent, mask) if keep])),
        }
    return report


def describe_generation(model, cfg, examples):
    return generate_answers(model, cfg, examples, "refcoco", cfg["eval"]["phrase_max_new_tokens"])


def listener_examples(examples, phrases):
    return [dict(e, task="find", phrase=p or "object") for e, p in zip(examples, phrases)]


def describe_metrics(examples, phrases, listener_rows, n_boot):
    summary, stats, _ = caption_scores(phrases, [e["refs"] for e in examples])
    hits = np.array([r["hit"] for r in listener_rows])
    images = [e["image"] for e in examples]
    return {"bleu4": summary["bleu4"], "bleu4_ci": list(bleu_bootstrap(stats, n_boot)), "mean_len": summary["mean_len"],
            "listener_acc": float(hits.mean()), "listener_acc_ci_images": list(cluster_bootstrap(hits, images, n_boot)),
            "listener_mean_iou": float(np.mean([r["iou"] for r in listener_rows])), "n": len(examples)}


def error_slices(rows, examples):
    by_id = {e["sent_id"]: e for e in examples}
    def area_bin(e):
        share = (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1]) / (e["width"] * e["height"])
        return "small (<5%)" if share < 0.05 else "medium (5-20%)" if share < 0.2 else "large (>20%)"
    def count_bin(e):
        return "1" if e["n_same"] <= 1 else "2" if e["n_same"] == 2 else "3-4" if e["n_same"] <= 4 else "5+"
    slicers = {"box_area": area_bin, "category": lambda e: "person" if e["category_id"] == 1 else "other",
               "spatial_words": lambda e: "with" if has_spatial_word(e["phrase"]) else "without",
               "same_category_objects": count_bin}
    out = {}
    for name, slicer in slicers.items():
        groups = {}
        for row in rows:
            groups.setdefault(slicer(by_id[row["sent_id"]]), []).append(row)
        out[name] = {key: {"n": len(group), "acc": float(np.mean([r["hit"] for r in group])),
                           "mean_iou": float(np.mean([r["iou"] for r in group]))} for key, group in sorted(groups.items())}
    return out


@torch.no_grad()
def text_kl(model, base_lm, prompts, max_new_tokens=32, batch_size=16):
    tokenizer, device = model.tokenizer, model.device
    vocab = base_lm.get_input_embeddings().weight.shape[0]
    kl_sum, agree, positions, samples = 0.0, 0, 0, []
    decode = lambda out, width: [t.strip() for t in tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)]
    for start in range(0, len(prompts), batch_size):
        chunk = [chat(p) for p in prompts[start:start + batch_size]]
        tokenizer.padding_side = "left"
        encoded = tokenizer(chunk, add_special_tokens=False, return_tensors="pt", padding=True).to(device)
        width = encoded.input_ids.shape[1]
        settings = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
                        pad_token_id=tokenizer.pad_token_id)
        with autocast(device):
            ids = base_lm.generate(**encoded, **settings)
            if start == 0:
                tuned_ids = model.lm.generate(**encoded, **settings)
                samples = [{"prompt": p, "base": b, "tuned": t} for p, b, t in
                           zip(prompts[:8], decode(ids, width), decode(tuned_ids, width))]
            mask = torch.cat([encoded.attention_mask, (ids[:, encoded.input_ids.shape[1]:] != tokenizer.pad_token_id).long()], 1)
            base = base_lm(input_ids=ids, attention_mask=mask).logits.float()
            tuned = model.lm(input_ids=ids, attention_mask=mask).logits[..., :vocab].float()
        base_logp, tuned_logp = base.log_softmax(-1), tuned.log_softmax(-1)
        kl = (base_logp.exp() * (base_logp - tuned_logp)).sum(-1)
        scored = mask.bool()
        scored[:, :encoded.input_ids.shape[1] - 1] = False
        scored[:, -1] = False
        kl_sum += kl[scored].sum().item()
        agree += (base.argmax(-1) == tuned.argmax(-1))[scored].sum().item()
        positions += int(scored.sum())
    return {"kl": kl_sum / positions, "top1_agreement": agree / positions, "positions": positions,
            "prompts": len(prompts), "samples": samples}


def flickr_examples(cfg, split):
    frame = load_flickr(cfg, split)
    return caption_examples(frame, per_caption=True), caption_examples(frame, per_caption=False)


def refcoco_examples(cfg, split):
    refs = load_refs(cfg, split)
    return {"find": object_examples(refs, "find"), "describe": object_examples(refs, "describe", per_phrase=False),
            "scene": caption_examples(load_scenes(cfg, split), per_caption=False)}
