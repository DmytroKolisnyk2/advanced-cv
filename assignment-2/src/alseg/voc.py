from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
NUM_CLASSES = len(CLASSES)
IGNORE = 255


class VOC:
    def __init__(self, root):
        self.root = Path(root)

    def ids(self, split):
        return (self.root / "ImageSets" / "Segmentation" / f"{split}.txt").read_text().split()

    def image(self, image_id):
        return Image.open(self.root / "JPEGImages" / f"{image_id}.jpg").convert("RGB")

    def mask(self, image_id):
        return np.array(Image.open(self.root / "SegmentationClass" / f"{image_id}.png"))

    def instances(self, image_id):
        return np.array(Image.open(self.root / "SegmentationObject" / f"{image_id}.png"))


def outline_length(instance_mask):
    m = instance_mask
    edge = np.zeros(m.shape, dtype=bool)
    vertical = m[1:] != m[:-1]
    edge[1:] |= vertical
    edge[:-1] |= vertical
    horizontal = m[:, 1:] != m[:, :-1]
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    return int((edge & (m != 0) & (m != IGNORE)).sum())


def n_instances(instance_mask):
    return int(len(set(np.unique(instance_mask).tolist()) - {0, IGNORE}))
