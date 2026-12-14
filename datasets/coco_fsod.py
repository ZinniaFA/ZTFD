
"""Reconstructed COCO FSOD split preparation.

This is not the original authors' implementation.
Uses fixed VOC20 novel categories and deterministic
box-level sampling for reproduction smoke tests.
"""

import json
import random
from pathlib import Path
from collections import defaultdict


VOC_NOVEL_NAMES = {
    "person",
    "bird",
    "cat",
    "cow",
    "dog",
    "horse",
    "sheep",
    "airplane",
    "bicycle",
    "boat",
    "bus",
    "car",
    "motorcycle",
    "train",
    "bottle",
    "chair",
    "dining table",
    "potted plant",
    "couch",
    "tv",
}


def coco_voc_novel_category_ids(categories):
    """Return sorted COCO category IDs for VOC20."""

    found = {
        item["name"]: int(item["id"])
        for item in categories
        if item["name"] in VOC_NOVEL_NAMES
    }

    missing = VOC_NOVEL_NAMES - set(found)

    if missing:
        raise ValueError(
            f"Missing novel categories: {sorted(missing)}"
        )

    return sorted(found.values())


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def valid_annotation(annotation, min_area, keep_crowd):
    if not keep_crowd and annotation.get("iscrowd", 0):
        return False

    if float(annotation.get("area", 0)) < min_area:
        return False

    bbox = annotation.get("bbox", [])

    if len(bbox) != 4:
        return False

    return bbox[2] > 0 and bbox[3] > 0


def build_payload(data, category_ids, annotations):
    """Build a COCO-format annotation subset."""

    allowed = set(category_ids)

    image_ids = {
        ann["image_id"]
        for ann in annotations
    }

    images = [
        image
        for image in data["images"]
        if image["id"] in image_ids
    ]

    if {image["id"] for image in images} != image_ids:
        raise ValueError("Missing image references")

    categories = [
        category
        for category in data["categories"]
        if category["id"] in allowed
    ]

    result = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    for key in ("info", "licenses"):
        if key in data:
            result[key] = data[key]

    return result


def prepare_coco_fsod_splits(
    coco_root,
    shots,
    seeds,
    min_area=1.0,
    keep_crowd=False,
):
    """Prepare fixed VOC20 COCO FSOD splits."""

    coco_root = Path(coco_root)
    ann_dir = coco_root / "annotations"

    shots = sorted(set(shots))
    seeds = sorted(set(seeds))

    if not shots or any(k <= 0 for k in shots):
        raise ValueError("Shots must be positive")

    if not seeds:
        raise ValueError("At least one seed is required")

    train_data = load_json(
        ann_dir / "instances_train2017.json"
    )

    val_data = load_json(
        ann_dir / "instances_val2017.json"
    )

    novel_ids = coco_voc_novel_category_ids(
        train_data["categories"]
    )

    all_ids = {
        int(category["id"])
        for category in train_data["categories"]
    }

    novel_set = set(novel_ids)
    base_ids = sorted(all_ids - novel_set)
    base_set = set(base_ids)

    # Base training annotations.
    base_annotations = [
        ann
        for ann in train_data["annotations"]
        if ann["category_id"] in base_set
        and valid_annotation(ann, min_area, keep_crowd)
    ]
    # Base validation annotations.
    base_val_annotations = [
        ann
        for ann in val_data["annotations"]
        if ann["category_id"] in base_set
    ]

    base_val = build_payload(
        val_data,
        base_ids,
        base_val_annotations,
    )
    # Preserve novel validation crowd annotations
    # for COCO evaluation semantics.
    novel_val_annotations = [
        ann
        for ann in val_data["annotations"]
        if ann["category_id"] in novel_set
    ]

    base_train = build_payload(
        train_data, base_ids, base_annotations
    )

    novel_val = build_payload(
        val_data, novel_ids, novel_val_annotations
    )

    # Group eligible support boxes by category.
    candidates = defaultdict(list)

    for ann in train_data["annotations"]:
        category_id = ann["category_id"]

        if (
            category_id in novel_set
            and valid_annotation(
                ann, min_area, keep_crowd
            )
        ):
            candidates[category_id].append(ann)

    # Stable candidate ordering for repeatability.
    for category_id in novel_ids:
        candidates[category_id].sort(
            key=lambda ann: ann["id"]
        )

        if len(candidates[category_id]) < max(shots):
            raise ValueError(
                f"Insufficient support boxes for "
                f"category {category_id}"
            )

    write_json(
        ann_dir / "base_train.json",
        base_train,
    )

    write_json(
        ann_dir / "base_val.json",
        base_val,
    )

    write_json(
        ann_dir / "novel_val.json",
        novel_val,
    )

    support_summaries = []

    for seed in seeds:
        for shot in shots:

            rng = random.Random(seed)
            selected = []

            for category_id in novel_ids:
                selected.extend(
                    rng.sample(
                        candidates[category_id],
                        shot,
                    )
                )

            selected.sort(
                key=lambda ann: ann["id"]
            )

            assert len(selected) == len(novel_ids) * shot

            support = build_payload(
                train_data,
                novel_ids,
                selected,
            )

            filename = (
                f"novel_{shot}_shot_seed{seed}.json"
            )

            write_json(
                ann_dir / filename,
                support,
            )

            support_summaries.append({
                "shot": shot,
                "seed": seed,
                "num_images": len(support["images"]),
                "num_annotations": len(selected),
                "path": filename,
            })

    return {
        "implementation": "reconstructed_voc20_v1",
        "category_protocol": "fixed_voc20",
        "sampling_protocol": "sorted_ids_random_sample",
        "base_category_ids": base_ids,
        "novel_category_ids": novel_ids,
        "num_base_categories": len(base_ids),
        "num_novel_categories": len(novel_ids),
        "min_area": min_area,
        "keep_crowd": keep_crowd,
        "base_train": {
            "num_images": len(base_train["images"]),
            "num_annotations": len(base_annotations),
        },
        "base_val": {
            "num_images": len(base_val["images"]),
            "num_annotations": len(base_val_annotations),
        },
        "novel_val": {
            "num_images": len(novel_val["images"]),
            "num_annotations": len(novel_val_annotations),
        },
        "supports": support_summaries,
    }
