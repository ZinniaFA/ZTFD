import json
import random
from pathlib import Path
from typing import Dict, List, Sequence


VOC_NOVEL_CATEGORY_NAMES = [
    "person",
    "bird",
    "cat",
    "cow",
    "dog",
    "horse",
    "sheep",
    "aeroplane",
    "bicycle",
    "boat",
    "bus",
    "car",
    "motorbike",
    "train",
    "bottle",
    "chair",
    "diningtable",
    "pottedplant",
    "sofa",
    "tvmonitor",
]

COCO_TO_VOC_NAME = {
    "airplane": "aeroplane",
    "motorcycle": "motorbike",
    "dining table": "diningtable",
    "potted plant": "pottedplant",
    "couch": "sofa",
    "tv": "tvmonitor",
}


def prepare_coco_fsod_splits(
    coco_root: str | Path,
    shots: Sequence[int] = (1, 2, 3, 5, 10, 30),
    seeds: Sequence[int] = tuple(range(10)),
    min_area: float = 1.0,
    keep_crowd: bool = False,
) -> dict:
    root = Path(coco_root)
    annotation_dir = root / "annotations"
    train_data = load_coco_json(annotation_dir / "instances_train2017.json")
    val_data = load_coco_json(annotation_dir / "instances_val2017.json")

    novel_ids = coco_voc_novel_category_ids(train_data["categories"])
    all_ids = {int(item["id"]) for item in train_data["categories"]}
    base_ids = sorted(all_ids - set(novel_ids))

    base_train = filter_coco_data(train_data, base_ids, keep_crowd=True, min_area=0.0)
    base_val = filter_coco_data(val_data, base_ids, keep_crowd=True, min_area=0.0)
    novel_val = filter_coco_data(val_data, novel_ids, keep_crowd=True, min_area=0.0)
    write_json(annotation_dir / "base_train.json", base_train)
    write_json(annotation_dir / "base_val.json", base_val)
    write_json(annotation_dir / "novel_val.json", novel_val)

    support_source = filter_coco_data(
        train_data,
        novel_ids,
        keep_crowd=keep_crowd,
        min_area=min_area,
    )
    shot_summaries = []
    for shot in shots:
        for seed in seeds:
            support = build_kshot_support(support_source, shot=shot, seed=seed)
            path = annotation_dir / f"novel_{shot}_shot_seed{seed}.json"
            write_json(path, support)
            shot_summaries.append(summarize_coco_data(support, path.stem))

    summary = {
        "coco_root": str(root),
        "novel_category_ids": novel_ids,
        "base_category_ids": base_ids,
        "novel_category_names": category_names(train_data["categories"], novel_ids),
        "base_train": summarize_coco_data(base_train, "base_train"),
        "base_val": summarize_coco_data(base_val, "base_val"),
        "novel_val": summarize_coco_data(novel_val, "novel_val"),
        "shots": shot_summaries,
    }
    write_json(annotation_dir / "coco_fsod_splits_summary.json", summary)
    return summary


def load_coco_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"COCO annotation not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "images": data.get("images", []),
        "annotations": data.get("annotations", []),
        "categories": data.get("categories", []),
    }


def coco_voc_novel_category_ids(categories: Sequence[dict]) -> List[int]:
    target_names = set(VOC_NOVEL_CATEGORY_NAMES)
    ids = []
    for category in categories:
        name = COCO_TO_VOC_NAME.get(category.get("name", ""), category.get("name", ""))
        if name in target_names:
            ids.append(int(category["id"]))
    if len(ids) != len(target_names):
        found = {COCO_TO_VOC_NAME.get(item.get("name", ""), item.get("name", "")) for item in categories}
        missing = sorted(target_names - found)
        raise RuntimeError(f"Could not resolve all VOC novel classes from COCO categories. Missing: {missing}")
    return sorted(ids)


def filter_coco_data(data: dict, category_ids: Sequence[int], keep_crowd: bool, min_area: float) -> dict:
    allowed = set(int(item) for item in category_ids)
    annotations = []
    image_ids = set()
    for annotation in data.get("annotations", []):
        category_id = int(annotation["category_id"])
        if category_id not in allowed:
            continue
        if not keep_crowd and int(annotation.get("iscrowd", 0)) == 1:
            continue
        if float(annotation.get("area", 0.0)) < min_area:
            continue
        x, y, width, height = [float(v) for v in annotation.get("bbox", [0, 0, 0, 0])]
        if width <= 0 or height <= 0:
            continue
        annotations.append(annotation)
        image_ids.add(annotation["image_id"])

    return {
        "images": [item for item in data.get("images", []) if item["id"] in image_ids],
        "annotations": annotations,
        "categories": [item for item in data.get("categories", []) if int(item["id"]) in allowed],
    }


def build_kshot_support(data: dict, shot: int, seed: int) -> dict:
    if shot <= 0:
        raise ValueError("shot must be positive")
    rng = random.Random(seed)
    grouped: Dict[int, List[dict]] = {}
    for annotation in data.get("annotations", []):
        grouped.setdefault(int(annotation["category_id"]), []).append(annotation)

    selected = []
    counts = {}
    for category in data.get("categories", []):
        category_id = int(category["id"])
        candidates = list(grouped.get(category_id, []))
        if len(candidates) < shot:
            raise RuntimeError(f"Category {category_id} has only {len(candidates)} candidates for {shot}-shot")
        rng.shuffle(candidates)
        chosen = candidates[:shot]
        counts[str(category_id)] = len(chosen)
        selected.extend(chosen)

    image_ids = {item["image_id"] for item in selected}
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    return {
        "images": sorted([images_by_id[item] for item in image_ids], key=lambda item: item["id"]),
        "annotations": sorted(selected, key=lambda item: item["id"]),
        "categories": data.get("categories", []),
        "info": {
            "shot": shot,
            "seed": seed,
            "per_category_counts": counts,
            "description": "COCO FSOD novel support split following VOC-overlap novel classes.",
        },
    }


def category_names(categories: Sequence[dict], category_ids: Sequence[int]) -> Dict[str, str]:
    names = {int(item["id"]): item.get("name", str(item["id"])) for item in categories}
    return {str(category_id): names[int(category_id)] for category_id in category_ids}


def summarize_coco_data(data: dict, split: str) -> dict:
    counts = {}
    for annotation in data.get("annotations", []):
        category_id = int(annotation["category_id"])
        counts[category_id] = counts.get(category_id, 0) + 1
    return {
        "split": split,
        "num_images": len(data.get("images", [])),
        "num_annotations": len(data.get("annotations", [])),
        "num_categories": len(data.get("categories", [])),
        "min_annotations_per_category": min(counts.values()) if counts else 0,
        "max_annotations_per_category": max(counts.values()) if counts else 0,
        "category_annotation_counts": {str(k): v for k, v in sorted(counts.items())},
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
