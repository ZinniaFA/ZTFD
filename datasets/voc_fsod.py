from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


VOC_CLASS_NAMES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


VOC_SPLITS = {
    1: {
        "base": [
            "aeroplane",
            "bicycle",
            "boat",
            "bottle",
            "car",
            "cat",
            "chair",
            "diningtable",
            "dog",
            "horse",
            "person",
            "pottedplant",
            "sheep",
            "train",
            "tvmonitor",
        ],
        "novel": ["bird", "bus", "cow", "motorbike", "sofa"],
    },
    2: {
        "base": [
            "bicycle",
            "bird",
            "boat",
            "bus",
            "car",
            "cat",
            "chair",
            "diningtable",
            "dog",
            "motorbike",
            "person",
            "pottedplant",
            "sheep",
            "train",
            "tvmonitor",
        ],
        "novel": ["aeroplane", "bottle", "cow", "horse", "sofa"],
    },
    3: {
        "base": [
            "aeroplane",
            "bicycle",
            "bird",
            "bottle",
            "bus",
            "car",
            "chair",
            "cow",
            "diningtable",
            "dog",
            "motorbike",
            "person",
            "pottedplant",
            "train",
            "tvmonitor",
        ],
        "novel": ["boat", "cat", "horse", "sheep", "sofa"],
    },
}


@dataclass(frozen=True)
class VOCObject:
    image_id: str
    file_name: str
    width: int
    height: int
    category_id: int
    category_name: str
    bbox: tuple[float, float, float, float]
    difficult: int = 0


def prepare_voc_fsod_splits(
    voc_root: str | Path,
    output_root: str | Path | None = None,
    shots: Sequence[int] = (1, 2, 3, 5, 10),
    seeds: Sequence[int] = tuple(range(10)),
    split_ids: Sequence[int] = (1, 2, 3),
    keep_difficult: bool = False,
    image_link_mode: str = "none",
    max_base_per_class: int | None = 3000,
) -> dict:
    root = Path(voc_root)
    out_root = Path(output_root) if output_root is not None else root
    annotations_dir = out_root / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)

    train_objects = load_voc_annotation_split(root, split="trainval")
    test_objects = load_voc_annotation_split(root, split="test")

    summary = {
        "voc_root": str(root),
        "output_root": str(out_root),
        "split_summaries": [],
    }

    for split_id in split_ids:
        split = VOC_SPLITS[int(split_id)]
        all_class_names = split["base"] + split["novel"]
        train_filtered = [
            obj
            for obj in train_objects
            if obj.category_name in all_class_names and (keep_difficult or obj.difficult == 0)
        ]
        test_filtered = [
            obj
            for obj in test_objects
            if obj.category_name in all_class_names and (keep_difficult or obj.difficult == 0)
        ]
        base_train = [
            obj
            for obj in train_objects
            if obj.category_name in split["base"] and (keep_difficult or obj.difficult == 0)
        ]
        base_val = [
            obj
            for obj in test_objects
            if obj.category_name in split["base"] and (keep_difficult or obj.difficult == 0)
        ]
        write_json(
            annotations_dir / f"split{split_id}_test.json",
            voc_objects_to_coco_json(
                test_filtered,
                split_id=split_id,
                split_name="test",
                category_names=all_class_names,
            ),
        )
        write_json(
            annotations_dir / f"split{split_id}_trainval.json",
            voc_objects_to_coco_json(
                train_filtered,
                split_id=split_id,
                split_name="trainval",
                category_names=all_class_names,
            ),
        )
        write_json(
            annotations_dir / f"split{split_id}_base_train.json",
            voc_objects_to_coco_json(
                base_train,
                split_id=split_id,
                split_name="base_train",
                category_names=split["base"],
            ),
        )
        write_json(
            annotations_dir / f"split{split_id}_base_val.json",
            voc_objects_to_coco_json(
                base_val,
                split_id=split_id,
                split_name="base_val",
                category_names=split["base"],
            ),
        )

        split_summary = {
            "split_id": split_id,
            "base_classes": split["base"],
            "novel_classes": split["novel"],
            "base_train": summarize_voc_objects(base_train, f"split{split_id}_base_train"),
            "base_val": summarize_voc_objects(base_val, f"split{split_id}_base_val"),
            "trainval": summarize_voc_objects(train_filtered, f"split{split_id}_trainval"),
            "test": summarize_voc_objects(test_filtered, f"split{split_id}_test"),
            "shots": [],
        }

        novel_objects = [obj for obj in train_filtered if obj.category_name in split["novel"]]
        novel_by_class = group_voc_objects(novel_objects)

        for shot in shots:
            for seed in seeds:
                rng = random.Random(seed)
                selected = []
                selected.extend(sample_per_class(novel_by_class, shot, rng))
                support_json = voc_objects_to_coco_json(
                    selected,
                    split_id=split_id,
                    split_name=f"split{split_id}_{shot}shot_seed{seed}",
                    category_names=split["novel"],
                )
                support_path = annotations_dir / f"split{split_id}_{shot}shot_seed{seed}.json"
                write_json(support_path, support_json)
                split_summary["shots"].append(summarize_voc_objects(selected, support_path.stem))

        summary["split_summaries"].append(split_summary)

    write_json(annotations_dir / "voc_fsod_splits_summary.json", summary)
    return summary


def build_voc_fewshot_splits(*args, **kwargs) -> dict:
    return prepare_voc_fsod_splits(*args, **kwargs)


def load_voc_annotation_split(voc_root: str | Path, split: str) -> List[VOCObject]:
    root = Path(voc_root)
    if split not in {"trainval", "test"}:
        raise ValueError("split must be 'trainval' or 'test'")

    sources = []
    if split == "trainval":
        sources = [
            root / "VOCtrainval_06-Nov-2007" / "VOCdevkit" / "VOC2007",
            root / "VOCtrainval_11-May-2012" / "VOCdevkit" / "VOC2012",
        ]
    else:
        sources = [root / "VOCtest_06-Nov-2007" / "VOCdevkit" / "VOC2007"]

    objects: List[VOCObject] = []
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(f"VOC source not found: {source}")
        year = source.name.replace("VOC", "")
        ann_dir = source / "Annotations"
        for xml_path in sorted(ann_dir.glob("*.xml")):
            objects.extend(parse_voc_xml(xml_path, source, year=year))
    return objects


def parse_voc_xml(xml_path: Path, voc_dir: Path, year: str) -> List[VOCObject]:
    root = ET.parse(xml_path).getroot()
    file_name = root.findtext("filename")
    if not file_name:
        stem = xml_path.stem
        file_name = f"{stem}.jpg"
    image_id = f"voc{year}_{xml_path.stem}"
    size = root.find("size")
    width = int(size.findtext("width", "0")) if size is not None else 0
    height = int(size.findtext("height", "0")) if size is not None else 0

    objects = []
    for obj in root.findall("object"):
        category_name = obj.findtext("name", "").strip()
        if category_name not in VOC_CLASS_NAMES:
            continue
        difficult = int(obj.findtext("difficult", "0"))
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = float(bbox.findtext("xmin", "0")) - 1.0
        ymin = float(bbox.findtext("ymin", "0")) - 1.0
        xmax = float(bbox.findtext("xmax", "0")) - 1.0
        ymax = float(bbox.findtext("ymax", "0")) - 1.0
        if xmax <= xmin or ymax <= ymin:
            continue
        category_id = VOC_CLASS_NAMES.index(category_name) + 1
        objects.append(
            VOCObject(
                image_id=image_id,
                file_name=file_name,
                width=width,
                height=height,
                category_id=category_id,
                category_name=category_name,
                bbox=(xmin, ymin, xmax - xmin, ymax - ymin),
                difficult=difficult,
            )
        )
    return objects


def group_voc_objects(objects: Sequence[VOCObject]) -> Dict[str, List[VOCObject]]:
    grouped: Dict[str, List[VOCObject]] = {}
    for obj in objects:
        grouped.setdefault(obj.category_name, []).append(obj)
    return grouped


def sample_per_class(
    grouped: Dict[str, List[VOCObject]],
    per_class_limit: int | None,
    rng: random.Random,
) -> List[VOCObject]:
    selected: List[VOCObject] = []
    for class_name, objects in grouped.items():
        if per_class_limit is None:
            selected.extend(objects)
            continue
        if per_class_limit <= 0:
            continue
        chosen = list(objects)
        rng.shuffle(chosen)
        selected.extend(chosen[: min(per_class_limit, len(chosen))])
    return selected


def voc_objects_to_coco_json(
    objects: Sequence[VOCObject],
    split_id: int,
    split_name: str,
    category_names: Sequence[str] | None = None,
) -> dict:
    images_by_id: Dict[str, dict] = {}
    annotations = []
    category_names = list(category_names) if category_names is not None else list(VOC_CLASS_NAMES)
    category_id_map = {name: VOC_CLASS_NAMES.index(name) + 1 for name in category_names}
    categories = [
        {"id": VOC_CLASS_NAMES.index(name) + 1, "name": name, "supercategory": "VOC"}
        for name in category_names
    ]
    for ann_id, obj in enumerate(objects, start=1):
        category_id = category_id_map.get(obj.category_name)
        if category_id is None:
            continue
        images_by_id[obj.image_id] = {
            "id": obj.image_id,
            "file_name": obj.file_name,
            "width": obj.width,
            "height": obj.height,
        }
        annotations.append(
            {
                "id": ann_id,
                "image_id": obj.image_id,
                "category_id": category_id,
                "bbox": [obj.bbox[0], obj.bbox[1], obj.bbox[2], obj.bbox[3]],
                "area": float(obj.bbox[2] * obj.bbox[3]),
                "iscrowd": 0,
                "difficult": obj.difficult,
            }
        )
    return {
        "images": sorted(images_by_id.values(), key=lambda item: item["id"]),
        "annotations": annotations,
        "categories": categories,
        "info": {
            "dataset": "VOC",
            "split_id": split_id,
            "split_name": split_name,
        },
    }


def summarize_voc_objects(objects: Sequence[VOCObject], split: str) -> dict:
    counts = {}
    for obj in objects:
        counts[obj.category_name] = counts.get(obj.category_name, 0) + 1
    return {
        "split": split,
        "num_images": len({obj.image_id for obj in objects}),
        "num_annotations": len(objects),
        "num_categories": len({obj.category_name for obj in objects}),
        "category_annotation_counts": dict(sorted(counts.items())),
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
