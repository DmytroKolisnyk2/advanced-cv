import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from alseg.config import load_config
from alseg.head import kfold_members, train_heads
from alseg.loop import load_store
from alseg.oracle import Oracle
from alseg.uncertainty import aggregate, ensemble_maps, fit_temperature
from alseg.voc import VOC

def voc_colors(mask):
    cmap = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        c, r, g, b = i, 0, 0, 0
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        cmap[i] = (r, g, b)
    cmap[255] = (255, 255, 255)
    return cmap[mask]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--encoder", default="dinov2_s14")
    parser.add_argument("--run", default="unc_ent_s0")
    parser.add_argument("--round", type=int, default=2)
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = load_store(cfg, args.encoder, device)
    voc = VOC(cfg["data"]["root"])
    sel = json.loads((Path("results/runs") / args.encoder / f"{args.run}.json").read_text())["selected"]
    labeled = [i for s in sel if s["round"] <= args.round for i in s["indices"]]

    oracle = Oracle(store.pool_masks)
    masks_l = oracle.query(labeled)
    uc = cfg["uncertainty"]
    members, fold = kfold_members(len(labeled), uc["members"], 0, device)
    ens = train_heads(store.pool_patches[labeled], masks_l, cfg, 1, store.stats, member_mask=members)
    tau, cal = fit_temperature(ens, store.pool_patches[labeled], masks_l, fold, uc["tau_grid"], uc["ece_bins"])
    size = masks_l.shape[1:]

    scores, comp = [], {"total": [], "aleatoric": [], "epistemic": []}
    boundary_stats = {"aleatoric_boundary": [], "aleatoric_interior": [], "epistemic_boundary": [], "epistemic_interior": []}
    unl = np.setdiff1d(np.arange(len(store.pool_patches)), labeled)
    for i in range(0, len(unl), 64):
        idx = torch.as_tensor(unl[i : i + 64], device=device)
        p_bar, total, alea, epi = ensemble_maps(ens, store.pool_patches[idx], size, tau)
        scores.append(aggregate(total, p_bar.argmax(1), "classbal"))
        for k, v in (("total", total), ("aleatoric", alea), ("epistemic", epi)):
            comp[k].append(v.mean((1, 2)))
        gt = store.pool_masks[idx]
        near = torch.nn.functional.max_pool2d((gt == 255).float()[:, None], 5, 1, 2)[:, 0] > 0
        for name, m in (("aleatoric", alea), ("epistemic", epi)):
            boundary_stats[f"{name}_boundary"].append(m[near].mean().item())
            boundary_stats[f"{name}_interior"].append(m[~near].mean().item())
    scores = torch.cat(scores).cpu().numpy()
    comp = {k: torch.cat(v).cpu().numpy() for k, v in comp.items()}
    summary = {
        "encoder": args.encoder, "labeled": len(labeled), "tau": tau, **cal,
        "epistemic_share_of_total": float(comp["epistemic"].sum() / comp["total"].sum()),
        **{k: float(np.mean(v)) for k, v in boundary_stats.items()},
    }
    print(json.dumps(summary, indent=1))

    order = np.argsort(-scores)
    picks = [("most uncertain", unl[j], scores[j]) for j in order[: args.n]] + \
            [("least uncertain", unl[j], scores[j]) for j in order[-args.n :]]
    cols = ["image", "ground truth", "prediction", "total H[p̄]", "aleatoric E[H[p_k]]", "epistemic MI"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.6 * len(cols), 2.4 * len(picks)))
    vmax = None
    for row, (tag, i, s) in enumerate(picks):
        image_id = store.ids_train[i]
        img = voc.image(image_id).resize((size[1], size[0]))
        p_bar, total, alea, epi = ensemble_maps(ens, store.pool_patches[i : i + 1], size, tau)
        if vmax is None:
            vmax = float(np.log(21) * 0.8)
        panels = [np.asarray(img), voc_colors(store.pool_masks[i].cpu().numpy()),
                  voc_colors(p_bar.argmax(1)[0].cpu().numpy().astype(np.uint8)),
                  total[0].cpu().numpy(), alea[0].cpu().numpy(), epi[0].cpu().numpy()]
        for col, (ax, panel) in enumerate(zip(axes[row], panels)):
            if col < 3:
                ax.imshow(panel)
            else:
                ax.imshow(panel, cmap="magma", vmin=0, vmax=vmax if col < 5 else vmax / 4)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cols[col], fontsize=9)
        axes[row][0].set_ylabel(f"{tag}\n{image_id}\nscore {s:.2f}", fontsize=8)
    fig.suptitle(f"{args.encoder}: K-fold ensemble of {uc['members']} linear heads on |L|={len(labeled)}, tau={tau:.2f} "
                 f"(epistemic panel uses a 4x smaller colour range)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"uncertainty_maps_{args.encoder}.png", dpi=110)
    (Path("results") / f"uncertainty_summary_{args.encoder}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
