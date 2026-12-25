"""Step 27: CPU audit of safe scale proposals on the actual support training set."""
import argparse
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.cdfsod_query import CDFSODQueryDataset

SIZE = 518
SMALL_EDGE = 32.0  # resized input pixels, NOT the COCO AP_small definition
GENERIC = (.90, .95, 1.05, 1.10, 1.15, 1.20, 1.25)
SMALL = (1.05, 1.10, 1.15, 1.20, 1.25)
EPS = 1e-4  # tolerance in input pixels
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def xyxy(boxes):
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2,
                      boxes[:, :2] + boxes[:, 2:] / 2), dim=1)


def cxcywh(boxes):
    return torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2,
                      boxes[:, 2:] - boxes[:, :2]), dim=1)


def valid(boxes):
    return bool(len(boxes) and torch.isfinite(boxes).all()
                and (boxes[:, 2:] > boxes[:, :2]).all()
                and (boxes >= -EPS / SIZE).all()
                and (boxes <= 1 + EPS / SIZE).all())


def choose_offset(lo, hi, min_canvas, max_canvas, rng):
    # All target corners must fit in [0,SIZE]; also avoid padding when zooming in.
    low = max(min_canvas, math.ceil(-lo - EPS))
    high = min(max_canvas, math.floor(SIZE - hi + EPS))
    if low > high:
        return None
    return rng.randint(low, high)


def propose(boxes, nominal_scale, rng):
    """Return exact integer resize and placement, without clipping any GT."""
    if not valid(boxes):
        return None
    resized = round(SIZE * nominal_scale)
    scale = resized / SIZE
    scaled = boxes * resized
    min_canvas, max_canvas = min(0, SIZE - resized), max(0, SIZE - resized)
    tx = choose_offset(float(scaled[:, 0].min()), float(scaled[:, 2].max()),
                       min_canvas, max_canvas, rng)
    ty = choose_offset(float(scaled[:, 1].min()), float(scaled[:, 3].max()),
                       min_canvas, max_canvas, rng)
    if tx is None or ty is None:
        return None
    offset = boxes.new_tensor([tx, ty, tx, ty]) / SIZE
    new = boxes * scale + offset
    # No clamp: reject a clipped target, check analytic inverse and scaling.
    if not valid(new):
        return None
    inverse = (new - offset) / scale
    assert float((inverse - boxes).abs().max()) < 2e-6
    assert torch.allclose(new[:, 2:] - new[:, :2],
                          (boxes[:, 2:] - boxes[:, :2]) * scale, atol=2e-6)
    return resized, tx, ty, new


def apply_view(image, target, plan):
    resized, tx, ty, b = plan
    assert image.shape[-2:] == (SIZE, SIZE)
    view = TF.resize(image, [resized, resized], antialias=True)
    if resized >= SIZE:
        view = view[:, -ty:-ty + SIZE, -tx:-tx + SIZE]
    else:
        view = torch.nn.functional.pad(
            view, (tx, SIZE-resized-tx, ty, SIZE-resized-ty), value=0.)
    assert view.shape == image.shape and torch.isfinite(view).all()
    changed = dict(target)
    changed["boxes"] = cxcywh(b)
    assert torch.equal(changed["labels"], target["labels"])
    assert changed["boxes"].shape == target["boxes"].shape
    assert valid(xyxy(changed["boxes"]))
    return view, changed


def self_test():
    rng = random.Random(18)
    image = torch.zeros(3, SIZE, SIZE)
    # Small centered and corner object, each with stable label and order.
    for raw in ([[.4, .4, .45, .45]], [[0., 0., .10, .10]],
                [[.2, .2, .4, .4], [.5, .5, .7, .7]]):
        boxes = torch.tensor(raw, dtype=torch.float32)
        plan = propose(boxes, 1.2, rng)
        assert plan is not None
        target = {"boxes": cxcywh(boxes), "labels": torch.arange(len(boxes))}
        _, changed = apply_view(image, target, plan)
        assert torch.allclose(xyxy(changed["boxes"]), plan[3], atol=1e-6)
    full = torch.tensor([[0., 0., 1., 1.]])
    assert propose(full, 1.2, rng) is None  # Never silently crop this goal.
    plan = propose(full, .9, rng)
    assert plan is not None
    apply_view(image, {"boxes": cxcywh(full), "labels": torch.tensor([0])}, plan)
    assert propose(torch.tensor([[0., 0., 0., 0.]]), 1.1, rng) is None


def image_with_boxes(tensor, target, ids, title):
    denorm = tensor * tensor.new_tensor(STD)[:, None, None] + tensor.new_tensor(MEAN)[:, None, None]
    image = TF.to_pil_image(denorm.clamp(0, 1))
    canvas = Image.new("RGB", (SIZE, SIZE + 28), "white")
    canvas.paste(image, (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 7), title, fill="black")
    for box, label in zip(xyxy(target["boxes"]).tolist(), target["labels"].tolist()):
        x1, y1, x2, y2 = [int(round(z * SIZE)) for z in box]
        draw.rectangle([x1, y1+28, x2, y2+28], outline="#18ed72", width=2)
        draw.text((max(0, x1+2), max(28, y1+30)), str(ids[label]), fill="#18ed72")
    return canvas


def save_preview(path, image, target, view, changed, ids, scale, tx, ty):
    left = image_with_boxes(image, target, ids, "Original support image (category IDs)")
    title = f"OSVA resized={scale:.3f} tx={tx} ty={ty}"
    right = image_with_boxes(view, changed, ids, title)
    sheet = Image.new("RGB", (2*SIZE, SIZE+28), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (SIZE, 0))
    sheet.save(path, quality=90)


def aggregate(records):
    groups = {}
    for name in ("generic_safe_scale", "osva"):
        for group in ("all", "small", "other"):
            rows = [r for r in records if r["method"] == name and
                    (group == "all" or r["size_group"] == group)]
            accepted = [r for r in rows if r["accepted"]]
            n = len(rows)
            groups[f"{name}/{group}"] = {
                "proposals": n, "accepted": len(accepted),
                "accept_pct": 100 * len(accepted) / n if n else None,
                "proposed_zoom_in_pct": 100 * sum(r["proposed_scale"] > 1 for r in rows) / n if n else None,
                "accepted_zoom_in_count": sum(r["actual_scale"] > 1 for r in accepted),
                "mean_accepted_scale": sum(r["actual_scale"] for r in accepted) / len(accepted) if accepted else None,
                # Failures are original-view fallback. This is the conditional
                # augmentation stream only; training would use it with p=.5.
                "mean_effective_scale_with_fallback": (
                    sum(r["actual_scale"] for r in rows) / n if n else None),
                "rejections": dict(Counter(r["reason"] for r in rows if not r["accepted"])),
            }
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shot", type=int, required=True, choices=[1, 2, 5, 10])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-images", type=int, default=50)
    p.add_argument("--trials-per-image", type=int, default=3)
    p.add_argument("--previews", type=int, default=8)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    if args.max_images <= 0 or args.trials_per_image <= 0 or args.previews < 0:
        p.error("positive images/trials and non-negative previews required")
    torch.set_num_threads(2)
    self_test()
    print("OSVA synthetic geometry checks passed", flush=True)
    out_dir = Path(args.output_dir).resolve() / f"n{args.max_images}_{args.shot}shot_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=False)
    data_root = ROOT / "MS-COCO"
    folder = ROOT / f"outputs/ztfd_{args.shot}shot_seed{args.seed}_seedfixed/zentropy_z5"
    prefix = f"MS-COCO_novel_{args.shot}shot_seed{args.seed}"
    vp_path = folder / "visual_prototypes" / f"{prefix}_visual_prototypes.pt"
    # The exact training label order is the visual prototype's class_ids.
    try:
        payload = torch.load(vp_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(vp_path, map_location="cpu", weights_only=False)
    ids = payload["class_ids"].long().tolist()
    assert len(ids) == 20
    del payload
    dataset = CDFSODQueryDataset(data_root, split=f"novel_{args.shot}_shot_seed{args.seed}",
                                image_size=SIZE, class_ids=ids)
    assert len(dataset)
    base_seed = 20261225
    indices = list(range(len(dataset)))
    random.Random(base_seed).shuffle(indices)
    indices = indices[:args.max_images]
    records, image_rows = [], []
    preview_counts = Counter()
    for step, idx in enumerate(indices):
        image, target = dataset[idx]
        image_id = target["image_id"]
        boxes = xyxy(target["boxes"])
        # Also check raw normalized COCO boxes: the baseline clamps cxcywh,
        # so don't mistake a silently altered annotation for a safe augmentation.
        meta = dataset.images[idx]
        oh, ow = target["orig_size"].tolist()
        assert (ow, oh) == (meta["width"], meta["height"])
        raw = []
        for a in dataset.annotations_by_image.get(image_id, []):
            x, y, w, h = a["bbox"]
            if w > 0 and h > 0:
                raw.append([x/ow, y/oh, (x+w)/ow, (y+h)/oh])
        raw_boxes = torch.tensor(raw, dtype=torch.float32).reshape(-1, 4)
        raw_ok = (valid(raw_boxes) and raw_boxes.shape == boxes.shape
                  and torch.allclose(raw_boxes, boxes, atol=2e-6))
        min_edge = float(((boxes[:, 2:] - boxes[:, :2]) * SIZE).min()) if len(boxes) else None
        size_group = "small" if min_edge is not None and min_edge < SMALL_EDGE else "other"
        image_rows.append({"image_id": image_id, "file_name": target["file_name"],
                           "num_boxes": len(boxes), "raw_geometry_ok": raw_ok,
                           "min_edge_px": min_edge, "size_group": size_group,
                           "class_ids": [ids[j] for j in target["labels"].tolist()]})
        for trial in range(args.trials_per_image):
            # Match the underlying random draw between methods, not image content.
            sampler_seed = base_seed + 100003 * idx + 1009 * trial
            u = random.Random(sampler_seed).random()
            for method, scale_set in (
                ("generic_safe_scale", GENERIC),
                ("osva", SMALL if size_group == "small" else GENERIC),
            ):
                proposed = scale_set[min(int(u * len(scale_set)), len(scale_set)-1)]
                plan = propose(boxes, proposed, random.Random(sampler_seed + 1)) if raw_ok else None
                row = {"method": method, "image_id": image_id, "trial": trial,
                       "size_group": size_group, "proposed_scale": proposed,
                       "accepted": plan is not None, "actual_scale": 1.,
                       "reason": "invalid_or_empty_raw_gt" if not raw_ok else "all_boxes_cannot_fit"}
                if plan is not None:
                    view, changed = apply_view(image, target, plan)
                    resized, tx, ty, new_boxes = plan
                    row.update(actual_scale=resized/SIZE, tx=tx, ty=ty, reason=None,
                               min_edge_after_px=float(((new_boxes[:, 2:]-new_boxes[:, :2])*SIZE).min()))
                    # Show at most a balanced subset of accepted views across sizes.
                    group_cap = (args.previews + 1)//2 if size_group == "small" else args.previews//2
                    already_previewed = any((out_dir / f"preview_{idx}_{j}.jpg").exists()
                                            for j in range(args.trials_per_image))
                    if method == "osva" and preview_counts[size_group] < group_cap and not already_previewed:
                        save_preview(out_dir / f"preview_{idx}_{trial}.jpg", image, target,
                                     view, changed, ids, resized/SIZE, tx, ty)
                        preview_counts[size_group] += 1
                records.append(row)
        if (step+1) % 10 == 0 or step+1 == len(indices):
            print(f"audited {step+1}/{len(indices)} support images", flush=True)

    groups = aggregate(records)
    result = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "shot": args.shot, "seed": args.seed, "annotation_path": str(dataset.annotation_path),
        "visual_prototype": str(vp_path), "class_ids": ids,
        "num_training_images": len(dataset), "num_audited_images": len(indices),
        "sample_seed": base_seed, "trials_per_image": args.trials_per_image,
        "small_edge_px_at_518": SMALL_EDGE, "generic_scale_candidates": GENERIC,
        "small_scale_candidates": SMALL, "synthetic_tests_passed": True,
        "valid_raw_geometry_images": sum(r["raw_geometry_ok"] for r in image_rows),
        "size_group_image_counts": dict(Counter(r["size_group"] for r in image_rows)),
        "class_box_counts_in_audit": dict(Counter(c for r in image_rows for c in r["class_ids"])),
        "preview_count": dict(preview_counts),
        "groups": groups, "images": image_rows, "proposals": records,
        "notes": "CPU-only. Both methods check all supplied training GT geometry; no labels changed and no training. The audit always proposes an augmentation; the future original-view probability .5 is not applied. Unannotated objects and semantic integrity cannot be proven by bounding boxes."
    }
    with (out_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("\nTraining images:", len(dataset), "Audited:", len(indices))
    print("Raw geometry valid:", result["valid_raw_geometry_images"])
    print("Size groups:", result["size_group_image_counts"])
    print("Preview count:", result["preview_count"])
    for name, group in groups.items():
        print(name, json.dumps(group, ensure_ascii=False))
    print("Saved:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
