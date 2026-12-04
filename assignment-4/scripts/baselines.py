"""Task 2 baselines: mean- or max-pooled patch features -> logistic regression or a small MLP.

    python scripts/baselines.py            # all (encoder, pooling, classifier) combinations

Uses results/cache/pooled_<encoder>.npz from scripts/prep_features.py. Same folds as the MIL runs. The LR
regularisation C is chosen by an inner 5-fold CV on the training folds only (nested), so the outer val fold is
never used for selection. LR is deterministic; the MLP is run with the config seeds. Output format is the same as
for the MIL runs (results/runs/<encoder>/<pool>pool_<clf>/).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from camil.data import read_tables  # noqa: E402
from camil.metrics import slide_metrics  # noqa: E402
from camil.runner import load_config, summarise  # noqa: E402


def fit_lr(X, y, grid, seed):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    gs = GridSearchCV(pipe, {"logisticregression__C": grid}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_["logisticregression__C"]


def fit_mlp(X, y, cfg, seed):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(X)
    Xt, yt = torch.tensor(sc.transform(X), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], cfg["hidden"]), torch.nn.ReLU(), torch.nn.Dropout(cfg["dropout"]),
                              torch.nn.Linear(cfg["hidden"], 1))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(cfg["epochs"]):  # full batch
        net.train()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    def predict(Z):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(sc.transform(Z), dtype=torch.float32)).squeeze(-1)).numpy()
    return predict


def main():
    cfg = load_config("config.yaml")
    cfg["data"]["root"] = "data"
    train, test = read_tables("data")
    folds = pd.read_csv(cfg["cv"]["folds_file"])
    for enc in cfg["data"]["encoders"]:
        z = np.load(f"results/cache/pooled_{enc}.npz")
        idx = {s: i for i, s in enumerate(z["slide_ids"])}
        for pool in ("mean", "max"):
            F = z[pool]
            for clf in ("lr", "mlp"):
                run = f"{pool}pool_{clf}"
                seeds = [0] if clf == "lr" else cfg["seeds"]
                fold_rows, oof_rows, test_rows = [], [], []
                Xte = F[[idx[s] for s in test.slide_id]]
                for seed in seeds:
                    for f in range(cfg["cv"]["k"]):
                        tr, va = folds[folds.fold != f], folds[folds.fold == f]
                        Xtr, Xva = F[[idx[s] for s in tr.slide_id]], F[[idx[s] for s in va.slide_id]]
                        t0 = time.time()
                        extra = {}
                        if clf == "lr":
                            model, C = fit_lr(Xtr, tr.label.values, cfg["baselines"]["lr_C_grid"], seed)
                            pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
                            extra["C"] = C
                        else:
                            pred = fit_mlp(Xtr, tr.label.values, cfg["baselines"]["mlp"], seed)
                            pva, pte = pred(Xva), pred(Xte)
                        m = slide_metrics(va.label, pva, va.center)
                        fold_rows.append({"seed": seed, "fold": f, **m, **extra, "train_time_s": time.time() - t0,
                                          "peak_mem_mb": float("nan"), "n_params": Xtr.shape[1] + 1})
                        oof_rows += [{"seed": seed, "slide_id": s, "fold": f, "label": l, "center": c, "n_patches": n,
                                      "prob": p} for s, l, c, n, p in zip(va.slide_id, va.label, va.center,
                                                                         va.n_patches, pva)]
                        test_rows += [{"seed": seed, "fold": f, "slide_id": s, "prob": p}
                                      for s, p in zip(test.slide_id, pte)]
                out = Path("results/runs") / enc / run
                out.mkdir(parents=True, exist_ok=True)
                fd, oof = pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)
                fd.to_csv(out / "fold_metrics.csv", index=False)
                oof.to_csv(out / "oof.csv", index=False)
                pd.DataFrame(test_rows).to_csv(out / "test_pred.csv", index=False)
                s = summarise(fd, oof)
                s.update(encoder=enc, run=run, method=run, device="cpu")
                json.dump(s, open(out / "summary.json", "w"), indent=2)
                print(f"{enc:9s} {run:13s} CV AUC {s['cv_auc_mean']:.4f} +- {s['cv_auc_std_seeds']:.4f} (seeds) "
                      f"fold std {s['cv_auc_std_folds']:.4f}  PR-AUC {s['oof_pr_auc_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
