import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None


def load_calibrated(path, ppm, target_ppm):
    img = Image.open(path)
    orig_w, orig_h = img.size
    scale = target_ppm / ppm
    if img.format == "JPEG" and scale < 1:
        img.draft("RGB", (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))))
    real_ppm = ppm * img.size[0] / orig_w

    img = ImageOps.exif_transpose(img).convert("RGB")
    s = target_ppm / real_ppm
    new_size = (max(1, round(img.size[0] * s)), max(1, round(img.size[1] * s)))
    if new_size != img.size:
        resample = Image.LANCZOS if s > 1 else Image.BOX
        img = img.resize(new_size, resample, reducing_gap=None)
    return np.asarray(img)


def roi_box(h, w, roi):
    dy = int(h * (1 - roi) / 2)
    dx = int(w * (1 - roi) / 2)
    return dy, dx, h - dy, w - dx


def grid_tiles(img, tile_px, stride_px, roi=1.0, max_tiles=None, seed=0):
    h, w = img.shape[:2]
    y0, x0, y1, x1 = roi_box(h, w, roi)
    ys = list(range(y0, y1 - tile_px + 1, stride_px))
    xs = list(range(x0, x1 - tile_px + 1, stride_px))
    if not ys:
        ys = [max(0, (h - tile_px) // 2)]
    if not xs:
        xs = [max(0, (w - tile_px) // 2)]

    yx = np.array([(y, x) for y in ys for x in xs])
    if max_tiles and len(yx) > max_tiles:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(yx), max_tiles, replace=False)
        yx = yx[np.sort(keep)]

    tiles = np.stack([_crop(img, y, x, tile_px) for y, x in yx])
    return tiles, yx


def _crop(img, y, x, t):
    tile = img[y:y + t, x:x + t]
    if tile.shape[:2] != (t, t):
        pad = ((0, t - tile.shape[0]), (0, t - tile.shape[1]), (0, 0))
        tile = np.pad(tile, pad, mode="reflect")
    return tile


def tile_photo(path, ppm, tile_mm, out_px=224, overlap=0.0, roi=1.0, max_tiles=None,
               ppm_error=1.0, resolution=1.0, seed=0):
    target_ppm = out_px / tile_mm
    img = load_calibrated(path, ppm * ppm_error, target_ppm * resolution)

    tile_px = max(8, round(out_px * resolution))
    stride = max(1, round(tile_px * (1 - overlap)))
    tiles, _ = grid_tiles(img, tile_px, stride, roi, max_tiles, seed)

    if tile_px != out_px:
        resized = []
        for tile in tiles:
            resized.append(np.asarray(Image.fromarray(tile).resize((out_px, out_px), Image.BICUBIC)))
        tiles = np.stack(resized)
    return tiles
