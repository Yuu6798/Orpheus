"""緑背景でない合成の場面（模様の背景・カメラの移動・demo の人物）と、人物のマスクの正解。"""
import math

import cv2
import numpy as np

from mv_pipeline.inspection import demo


def scene(seed, frames=48, width=320, height=180, pan=40, walk=150, blob=None, plain=False):
    """→ (RGB のコマの列, マスクの列)。blob=(a, b) のコマだけ、腕の先に離れた塊を描く。plain は模様の無い背景。"""
    rng = np.random.default_rng(seed)
    back = np.zeros((height + 40, width + pan + 40, 3), np.uint8)
    back[:] = rng.integers(60, 170, 3)
    for _ in range(0 if plain else 45):
        x, y = int(rng.integers(0, back.shape[1])), int(rng.integers(0, back.shape[0]))
        color = tuple(int(v) for v in rng.integers(20, 235, 3))
        if rng.random() < 0.5:
            cv2.circle(back, (x, y), int(rng.integers(4, 28)), color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(back, (x, y), (x + int(rng.integers(6, 60)), y + int(rng.integers(6, 50))), color, -1)
    images, masks = [], []
    for i in range(frames):
        along = i / (frames - 1)
        left = int(pan * along) + 10
        image = back[20:20 + height, left:left + width].astype(float)
        person = demo.draw_character(width, height, 0.28 + walk / width * along, 0.96, math.sin(2 * math.pi * i / 36), background=None,
                                     blob=blob is not None and blob[0] <= i < blob[1])
        alpha = person[..., 3:].astype(float) / 255
        image = image * (1 - alpha) + person[..., :3] * alpha + rng.normal(0, 2, image.shape)
        images.append(np.clip(image, 0, 255).astype(np.uint8))
        masks.append(person[..., 3] > 127)
    return images, masks


def box_of(mask, pad=0.02):
    rows, cols = np.nonzero(mask)
    height, width = mask.shape
    return [max(0.0, cols.min() / width - pad), max(0.0, rows.min() / height - pad), min(1.0, (cols.max() + 1) / width + pad),
            min(1.0, (rows.max() + 1) / height + pad)]
