import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from PIL import Image


@dataclass(frozen=True)
class CDFSODInstance:
    dataset: str
    image_id: object
    annotation_id: object
    category_id: int
    category_name: str
    file_name: str
    image_path: Path
    bbox_xywh: Tuple[float, float, float, float]
    image_size: Tuple[int, int]


class CDFSODSupportSet:
    """Read COCO-style CDFSOD support annotations and crop target instances."""

    def __init__(self, dataset_root: str, split: str = "1_shot") -> None:
        self.root = Path(dataset_root)
        self.dataset = self.root.name
        self.split = split
        self.annotation_path = self.root / "annotations" / f"{split}.json"
        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_path}")

        self.data = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        self.images_by_id = {item["id"]: item for item in self.data.get("images", [])}
        self.categories_by_id = {
            int(item["id"]): item.get("name", str(item["id"]))
            for item in self.data.get("categories", [])
        }

    def instances(self, category_ids: Optional[Sequence[int]] = None) -> List[CDFSODInstance]:
        allowed = set(int(item) for item in category_ids) if category_ids is not None else None
        output = []

        for annotation in self.data.get("annotations", []):
            category_id = int(annotation["category_id"])
            if allowed is not None and category_id not in allowed:
                continue

            image_meta = self.images_by_id[annotation["image_id"]]
            file_name = image_meta["file_name"]
            image_path = self.resolve_image_path(file_name)
            width = int(image_meta.get("width", 0))
            height = int(image_meta.get("height", 0))
            if width <= 0 or height <= 0:
                with Image.open(image_path) as image:
                    width, height = image.size

            output.append(
                CDFSODInstance(
                    dataset=self.dataset,
                    image_id=image_meta["id"],
                    annotation_id=annotation.get("id"),
                    category_id=category_id,
                    category_name=self.categories_by_id.get(category_id, str(category_id)),
                    file_name=file_name,
                    image_path=image_path,
                    bbox_xywh=tuple(float(v) for v in annotation["bbox"]),
                    image_size=(width, height),
                )
            )

        return output

    def iter_crops(
        self,
        category_ids: Optional[Sequence[int]] = None,
        padding: float = 0.08,
        min_size: int = 32,
    ) -> Iterator[Tuple[CDFSODInstance, Image.Image]]:
        for instance in self.instances(category_ids=category_ids):
            image = Image.open(instance.image_path).convert("RGB")
            yield instance, crop_instance(image, instance.bbox_xywh, padding=padding, min_size=min_size)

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


def crop_instance(
    image: Image.Image,
    bbox_xywh: Sequence[float],
    padding: float = 0.08,
    min_size: int = 32,
) -> Image.Image:
    x, y, width, height = [float(v) for v in bbox_xywh]
    pad_x = width * padding
    pad_y = height * padding
    left = max(0, int(round(x - pad_x)))
    top = max(0, int(round(y - pad_y)))
    right = min(image.width, int(round(x + width + pad_x)))
    bottom = min(image.height, int(round(y + height + pad_y)))

    if right <= left or bottom <= top:
        raise ValueError(f"Invalid bbox after clipping: {bbox_xywh}")

    crop = image.crop((left, top, right, bottom))
    if crop.width < min_size or crop.height < min_size:
        scale = max(min_size / crop.width, min_size / crop.height)
        crop = crop.resize((int(round(crop.width * scale)), int(round(crop.height * scale))))
    return crop


def group_instances_by_category(instances: Sequence[CDFSODInstance]) -> Dict[int, List[CDFSODInstance]]:
    grouped: Dict[int, List[CDFSODInstance]] = {}
    for instance in instances:
        grouped.setdefault(instance.category_id, []).append(instance)
    return grouped
