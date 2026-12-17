import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class CDFSODQueryDataset(Dataset):
    """COCO-style query image dataset for one CDFSOD domain."""

    def __init__(
        self,
        dataset_root: str | Path,
        split: str = "train",
        image_size: int = 518,
        class_ids: Optional[Sequence[int]] = None,
        label_class_ids: Optional[Sequence[int]] = None,
        skip_images_without_labels: bool = False,
    ) -> None:
        self.root = Path(dataset_root)
        self.domain = self.root.name
        self.split = split
        self.image_size = image_size
        self.annotation_path = self.root / "annotations" / f"{split}.json"
        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_path}")

        self.data = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        self.images = self.data.get("images", [])
        self.images_by_id = {item["id"]: item for item in self.images}
        self.categories = self.data.get("categories", [])
        if class_ids is None:
            class_ids = [int(item["id"]) for item in self.categories]
        self.class_ids = [int(item) for item in class_ids]
        if label_class_ids is None:
            label_class_ids = self.class_ids
        self.label_class_ids = [int(item) for item in label_class_ids]
        self.category_to_label = {category_id: idx for idx, category_id in enumerate(self.label_class_ids)}
        self.filter_set = set(self.class_ids)

        self.annotations_by_image: Dict[object, List[dict]] = {}
        for annotation in self.data.get("annotations", []):
            category_id = int(annotation["category_id"])
            if category_id not in self.filter_set or category_id not in self.category_to_label:
                continue
            self.annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

        # An image can survive the class filter with nothing left to supervise: it belongs to a
        # class this task does not train. Sampling it teaches "no object here" for real objects,
        # so drop it when asked. Off by default to keep earlier results reproducible.
        self.skip_images_without_labels = bool(skip_images_without_labels)
        if self.skip_images_without_labels:
            kept = [item for item in self.images if item["id"] in self.annotations_by_image]
            if not kept:
                raise RuntimeError(
                    "no image carries an annotation for the requested classes; "
                    "split={} class_ids={}".format(self.split, self.class_ids[:10])
                )
            self.images = kept

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_meta = self.images[index]
        image_path = self.resolve_image_path(image_meta["file_name"])
        image = Image.open(image_path).convert("RGB")
        original_width, original_height = image.size

        annotations = self.annotations_by_image.get(image_meta["id"], [])
        boxes = []
        labels = []
        for annotation in annotations:
            x, y, width, height = [float(v) for v in annotation["bbox"]]
            if width <= 0 or height <= 0:
                continue
            boxes.append(
                [
                    (x + 0.5 * width) / original_width,
                    (y + 0.5 * height) / original_height,
                    width / original_width,
                    height / original_height,
                ]
            )
            labels.append(self.category_to_label[int(annotation["category_id"])])

        image = TF.resize(image, [self.image_size, self.image_size], antialias=True)
        tensor = TF.to_tensor(image)
        tensor = TF.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        target = {
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).clamp(0.0, 1.0).view(-1, 4),
            "image_id": image_meta["id"],
            "file_name": image_meta["file_name"],
            "orig_size": torch.tensor([original_height, original_width], dtype=torch.long),
            "size": torch.tensor([self.image_size, self.image_size], dtype=torch.long),
            "domain": self.domain,
        }
        return tensor, target

    def resolve_image_path(self, file_name: str) -> Path:
        candidates = [
            self.root / "train" / file_name,
            self.root / "test" / file_name,
            self.root / "train2017" / file_name,
            self.root / "val2017" / file_name,
            self.root / "train" / "new_train" / file_name,
            self.root / "test" / "new_test" / file_name,
            self.root / "JPEGImages" / file_name,
            self.root / "VOCdevkit" / "VOC2007" / "JPEGImages" / file_name,
            self.root / "VOCdevkit" / "VOC2012" / "JPEGImages" / file_name,
            self.root / file_name,
        ]
        for path in candidates:
            if path.exists():
                return path
        matches = list(self.root.rglob(file_name))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Image not found under {self.root}: {file_name}")


class MixedDomainEpisodeSampler:
    """Sample small batches from multiple domain-specific query datasets."""

    def __init__(
        self,
        datasets: Dict[str, CDFSODQueryDataset],
        batch_size: int = 1,
        seed: int = 0,
    ) -> None:
        if not datasets:
            raise ValueError("datasets must not be empty")
        self.datasets = datasets
        self.domains = list(datasets.keys())
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def sample(self):
        domain = self.rng.choice(self.domains)
        dataset = self.datasets[domain]
        indices = [self.rng.randrange(len(dataset)) for _ in range(self.batch_size)]
        samples = [dataset[index] for index in indices]
        images, targets = cdfsod_collate_fn(samples)
        return domain, images, targets


def cdfsod_collate_fn(batch: Iterable[Tuple[torch.Tensor, dict]]):
    images, targets = zip(*batch)
    return torch.stack(list(images), dim=0), list(targets)
