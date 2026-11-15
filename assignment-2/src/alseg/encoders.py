import numpy as np
import timm
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_encoder(spec, img_size):
    model = timm.create_model(spec["timm"], pretrained=True, num_classes=0, img_size=img_size, dynamic_img_size=True)
    model.eval().requires_grad_(False)
    return model, model.num_prefix_tokens


def preprocess(image, img_size):
    image = image.resize((img_size, img_size), resample=3)
    x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


@torch.no_grad()
def encode(model, prefix, x, patch):
    tokens = model.forward_features(x)
    h, w = x.shape[2] // patch, x.shape[3] // patch
    cls = tokens[:, 0]
    patches = tokens[:, prefix:].reshape(x.shape[0], h, w, -1)
    return cls, patches


def image_vectors(patches, cls, kind):
    if kind == "cls":
        v = cls.float()
    elif kind == "mean":
        v = patches.float().mean(dim=(1, 2))
    elif kind == "gem":
        p = 3.0
        v = patches.float().clamp_min(1e-6).pow(p).mean(dim=(1, 2)).pow(1 / p)
    else:
        raise ValueError(kind)
    return torch.nn.functional.normalize(v, dim=1)
