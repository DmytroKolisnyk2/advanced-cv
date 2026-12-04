"""Whole-slide preprocessing for the EDA slides (Task 1): tissue segmentation, 256 px tiling at 20x (0.5 um/px),
tumour annotation rasterisation and patch encoding with ResNet-50 (truncated after layer 3) and UNI.

Used only for understanding and qualitative checks on a few CAMELYON-16 *training* slides; nothing here is used
to train or select the competition models.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import cv2
import numpy as np
import openslide
import torch

TARGET_MPP = 0.5  # 20x
PATCH_PX = 256


@dataclass
class TissueGrid:
    coords: np.ndarray  # (N, 2) level-0 top-left corners
    patch_size_level0: float
    tissue_frac: np.ndarray  # fraction of tissue in each kept patch
    mask: np.ndarray  # tissue mask at the thumbnail level
    thumb: np.ndarray  # RGB thumbnail
    thumb_downsample: float


def slide_mpp(slide: openslide.OpenSlide) -> float:
    mpp = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp is None:  # CAMELYON-16 TIFFs store the resolution in TIFF tags (pixels per cm)
        res = float(slide.properties["tiff.XResolution"])
        unit = slide.properties.get("tiff.ResolutionUnit", "centimeter")
        mpp = (1e4 if unit == "centimeter" else 25400) / res
    return float(mpp)


def thumbnail(slide: openslide.OpenSlide, target_downsample: float = 64) -> tuple[np.ndarray, float]:
    level = slide.get_best_level_for_downsample(target_downsample)
    ds = slide.level_downsamples[level]
    img = np.array(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB"))
    return img, ds


def tissue_mask(rgb: np.ndarray, min_area_frac: float = 1e-4) -> np.ndarray:
    """Otsu threshold on the HSV saturation channel (tissue is stained, background is white/grey), median
    filtered, closed, small components removed. Pure black scanner borders are excluded."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = cv2.medianBlur(hsv[..., 1], 7)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m[(rgb.max(-1) < 30)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_frac * m.size
    return keep[lab]


def tile(slide: openslide.OpenSlide, min_tissue: float = 0.25) -> TissueGrid:
    mpp = slide_mpp(slide)
    ps0 = PATCH_PX * TARGET_MPP / mpp  # patch side in level-0 pixels
    thumb, ds = thumbnail(slide)
    mask = tissue_mask(thumb)
    W, H = slide.dimensions
    xs, ys = np.arange(0, W - ps0, ps0), np.arange(0, H - ps0, ps0)
    integ = cv2.integral(mask.astype(np.uint8))
    coords, frac = [], []
    for y in ys:
        for x in xs:
            x0, y0 = int(x / ds), int(y / ds)
            x1, y1 = max(x0 + 1, int((x + ps0) / ds)), max(y0 + 1, int((y + ps0) / ds))
            area = (x1 - x0) * (y1 - y0)
            s = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
            if s / area >= min_tissue:
                coords.append((int(round(x)), int(round(y))))
                frac.append(s / area)
    return TissueGrid(np.array(coords, dtype=np.int32), ps0, np.array(frac), mask, thumb, ds)


def read_patch(slide: openslide.OpenSlide, xy, ps0: float) -> np.ndarray:
    """256 x 256 RGB patch at 0.5 um/px whose level-0 top-left corner is xy."""
    level = slide.get_best_level_for_downsample(ps0 / PATCH_PX + 1e-6)
    ds = slide.level_downsamples[level]
    size = int(np.ceil(ps0 / ds))
    img = slide.read_region((int(xy[0]), int(xy[1])), level, (size, size)).convert("RGB")
    return np.array(img.resize((PATCH_PX, PATCH_PX)))


def parse_annotation(path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """ASAP XML: polygons in level-0 coordinates; groups _0/_1/Tumor are tumour, _2/Exclusion are cut out."""
    tumour, exclusion = [], []
    for ann in ET.parse(path).getroot().iter("Annotation"):
        pts = np.array([(float(c.get("X")), float(c.get("Y"))) for c in ann.iter("Coordinate")])
        if len(pts) < 3:
            continue
        group = ann.get("PartOfGroup", "")
        (exclusion if group in ("_2", "Exclusion") else tumour).append(pts)
    return tumour, exclusion


def rasterise(polys_t, polys_e, shape, downsample: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p / downsample).astype(np.int32) for p in polys_t], 1)
    if polys_e:
        cv2.fillPoly(m, [np.round(p / downsample).astype(np.int32) for p in polys_e], 0)
    return m.astype(bool)


def patch_tumour_fraction(polys_t, polys_e, coords, ps0, slide_dims, res: float = 16.0) -> np.ndarray:
    """Tumour fraction of every patch, from a mask rasterised at 1/res of level 0."""
    if not polys_t:
        return np.zeros(len(coords))
    W, H = slide_dims
    m = rasterise(polys_t, polys_e, (int(H / res) + 1, int(W / res) + 1), res).astype(np.uint8)
    integ = cv2.integral(m)
    out = np.zeros(len(coords))
    for i, (x, y) in enumerate(coords):
        x0, y0 = int(x / res), int(y / res)
        x1, y1 = min(m.shape[1], int((x + ps0) / res)), min(m.shape[0], int((y + ps0) / res))
        area = max(1, (x1 - x0) * (y1 - y0))
        out[i] = (integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]) / area
    return out


# ------------------------------------------------------------------------------------------------- encoders
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ResNet50Trunc(torch.nn.Module):
    """ImageNet ResNet-50 truncated after layer 3, global average pooled -> 1024-d (the CLAM feature)."""

    def __init__(self):
        super().__init__()
        import timm
        m = timm.create_model("resnet50.tv_in1k", pretrained=True)
        self.body = torch.nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool, m.layer1, m.layer2, m.layer3)

    def forward(self, x):
        return self.body(x).mean((2, 3))


def build_encoder(name: str) -> torch.nn.Module:
    if name == "resnet50":
        return ResNet50Trunc().eval()
    if name == "uni":
        import timm
        return timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5,
                                 dynamic_img_size=True).eval()
    raise ValueError(name)


@torch.no_grad()
def encode(model: torch.nn.Module, patches: np.ndarray, batch: int = 32, size: int = 224) -> np.ndarray:
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(patches), batch):
        x = torch.from_numpy(patches[i:i + batch]).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        out.append(model((x - mean) / std).float().numpy())
    return np.concatenate(out).astype(np.float16)
