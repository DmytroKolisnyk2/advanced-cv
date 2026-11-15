import numpy as np
import torch

from alseg.voc import CLASSES, NUM_CLASSES


class SegMeter:
    def __init__(self, num_classes=NUM_CLASSES, bins=15, device="cpu"):
        self.c = num_classes
        self.conf = torch.zeros(num_classes * num_classes, dtype=torch.long, device=device)
        self.bins = bins
        self.bin_count = torch.zeros(bins, dtype=torch.double, device=device)
        self.bin_conf = torch.zeros(bins, dtype=torch.double, device=device)
        self.bin_acc = torch.zeros(bins, dtype=torch.double, device=device)

    def update(self, prob, target, ignore=255):
        valid = target != ignore
        conf, pred = prob.max(dim=0)
        t, p, cf = target[valid], pred[valid], conf[valid]
        self.conf += torch.bincount(t * self.c + p, minlength=self.c * self.c)
        b = (cf * self.bins).long().clamp_(max=self.bins - 1)
        self.bin_count += torch.bincount(b, minlength=self.bins).double()
        self.bin_conf += torch.bincount(b, weights=cf.double(), minlength=self.bins)
        self.bin_acc += torch.bincount(b, weights=(p == t).double(), minlength=self.bins)

    def result(self):
        cm = self.conf.view(self.c, self.c).double().cpu().numpy()
        tp = np.diag(cm)
        union = cm.sum(0) + cm.sum(1) - tp
        iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
        class_acc = np.where(cm.sum(1) > 0, tp / np.maximum(cm.sum(1), 1), np.nan)
        n = self.bin_count.sum().item()
        ece = (torch.abs(self.bin_acc - self.bin_conf).sum() / max(n, 1)).item()
        out = {
            "miou": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
            "mean_class_acc": float(np.nanmean(class_acc)),
            "worst5_iou": float(np.sort(iou[~np.isnan(iou)])[:5].mean()),
            "fg_miou": float(np.nanmean(iou[1:])),
            "ece": ece,
        }
        out.update({f"iou_{name}": float(v) for name, v in zip(CLASSES, iou)})
        return out


def ece_from_counts(bin_count, bin_conf, bin_acc):
    n = bin_count.sum()
    return float(np.abs(bin_acc - bin_conf).sum() / max(n, 1))


def aubc(budgets, scores, log_x=True):
    x = np.log2(np.asarray(budgets, dtype=float)) if log_x else np.asarray(budgets, dtype=float)
    y = np.asarray(scores, dtype=float)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))
