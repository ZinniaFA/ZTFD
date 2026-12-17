from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .cdfsod_support import CDFSODSupportSet


def load_fish_support_batch(
    fish_root: str | Path,
    shot: int = 1,
    image_size: int = 224,
    split: str | None = None,
):
    root = Path(fish_root)
    support = CDFSODSupportSet(str(root), split=split or f"{shot}_shot")
    instances = support.instances()
    if not instances:
        raise RuntimeError(f"No support instances found in {root}")

    images = []
    boxes = []
    labels = []
    metas = []
    for instance in instances[:shot]:
        image = Image.open(instance.image_path).convert("RGB")
        original_w, original_h = image.size
        x, y, width, height = [float(v) for v in instance.bbox_xywh]
        scale_x = image_size / float(original_w)
        scale_y = image_size / float(original_h)
        box = [x * scale_x, y * scale_y, (x + width) * scale_x, (y + height) * scale_y]
        resized = TF.resize(image, [image_size, image_size], antialias=True)
        tensor = TF.to_tensor(resized)
        tensor = TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        images.append(tensor)
        boxes.append(box)
        labels.append(instance.category_id)
        metas.append(instance)

    return (
        torch.stack(images, dim=0),
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
        metas,
    )
