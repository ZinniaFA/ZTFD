"""Step 26: frozen-weight DLQC screening, no training or model edits."""
import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.detectors import DINOPrototypeFSODDetector
from losses.box_ops import box_cxcywh_to_xyxy
from scripts.evaluate_dino_fsod_coco import (
    load_checkpoint, preprocess_image, resolve_image_path,
)
from scripts.evaluate_cdfsod_nap import predictions_to_coco, batched_class_nms

LAMBDA = 0.25
STRONG_SCALE = 0.05
SAMPLE_SEED = 20261225
SCORE_THRESHOLD = 0.001
NMS_THRESHOLD = 0.5
TOPK = 100


def paired_iou(a, b):
    """Aligned rows, not pairwise matching; clipped normalized xyxy."""
    lt = torch.maximum(a[:, :2], b[:, :2])
    rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp_min(0).prod(dim=1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(dim=1)
    bb = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(dim=1)
    union = aa + bb - inter
    return torch.where(union > 0, inter / union.clamp_min(torch.finfo(a.dtype).tiny), 0.).clamp(0, 1)


def postprocess(image_id, ids, scores, labels, boxes, image_size):
    """Exact baseline ordering, but accepts a precomputed ranking score."""
    keep = torch.nonzero(scores >= SCORE_THRESHOLD, as_tuple=False).flatten()
    if not keep.numel():
        return [], keep
    xyxy = box_cxcywh_to_xyxy(boxes[keep]).clamp(0, 1)
    width, height = image_size
    xyxy = xyxy * xyxy.new_tensor([width, height, width, height])
    local = batched_class_nms(xyxy, scores[keep], labels[keep], NMS_THRESHOLD)[:TOPK]
    selected = keep[local]
    result = [
        {"image_id": image_id, "category_id": int(ids[label]),
         "bbox": [float(x1), float(y1), float(max(0., x2 - x1)), float(max(0., y2 - y1))],
         "score": float(score)}
        for (x1, y1, x2, y2), score, label in
        zip(xyxy[local].tolist(), scores[selected].tolist(), labels[selected].tolist())
    ]
    return result, selected


def summarize_values(x):
    if not x.numel():
        return {"n": 0}
    q = torch.quantile(x.float(), torch.tensor([0., .1, .5, .9, 1.]))
    return {"n": int(x.numel()), "mean": float(x.mean()),
            "p0": float(q[0]), "p10": float(q[1]), "p50": float(q[2]),
            "p90": float(q[3]), "p100": float(q[4])}


def diagnosis_rows(coco, image_id, ids, labels, boxes, scores, quality, size):
    """Candidate geometry/category evidence, NOT one-to-one detection TP/FP."""
    anns = coco.loadAnns(coco.getAnnIds(imgIds=[image_id], catIds=ids))
    anns = [a for a in anns if not a.get("ignore", 0) and not a.get("iscrowd", 0)
            and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    pred = box_cxcywh_to_xyxy(boxes).clamp(0, 1)
    best_any = torch.zeros(len(boxes))
    best_same = torch.zeros(len(boxes))
    if anns:
        width, height = size
        gt = torch.tensor([[x, y, x+w, y+h] for x,y,w,h in (a["bbox"] for a in anns)])
        gt = (gt / gt.new_tensor([width, height, width, height])).clamp(0, 1)
        cls = torch.tensor([ids.index(a["category_id"]) for a in anns])
        good = (gt[:, 2:] > gt[:, :2]).all(dim=1)
        gt, cls = gt[good], cls[good]
        if len(gt):
            overlap = box_iou(pred, gt)
            best_any = overlap.max(dim=1).values
            best_same = overlap.masked_fill(labels[:, None] != cls[None, :], 0.).max(dim=1).values
    return torch.stack([scores, quality, best_any, best_same], dim=1)


def conditional_summary(rows):
    result = {}
    edges = [0., .001, .05, .1, .2, .4, .6, .8, 1.00001]
    for threshold in (.5, .75):
        groups = {}
        score, q, any_iou, same_iou = rows.T
        for lo, hi in zip(edges, edges[1:]):
            mask = (score >= lo) & (score < hi)
            correct = same_iou >= threshold
            wrong_class = (same_iou < threshold) & (any_iou >= threshold)
            low_iou = any_iou < threshold
            groups[f"{lo:g}-{hi:g}"] = {
                "candidate_count": int(mask.sum()),
                "same_class_localized": summarize_values(q[mask & correct]),
                "wrong_class_but_localized": summarize_values(q[mask & wrong_class]),
                "low_iou": summarize_values(q[mask & low_iou]),
            }
        result[str(threshold)] = groups
    return result


def evaluate(coco, predictions, image_ids, ids, path):
    path.write_text(json.dumps(predictions), encoding="utf-8")
    if predictions:
        dt = coco.loadRes(str(path))
    else:
        dt = COCO()
        dt.dataset = {k: copy.deepcopy(v) for k, v in coco.dataset.items() if k != "annotations"}
        dt.dataset["annotations"] = []
        dt.createIndex()
    ev = COCOeval(coco, dt, "bbox")
    ev.params.imgIds = image_ids
    ev.params.catIds = ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ["mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
            "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    return {**{k: float(v) for k, v in zip(keys, ev.stats)}, "num_predictions": len(predictions)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", type=int, choices=[1, 2, 5, 10], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--image-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    if args.max_images <= 0:
        parser.error("--max-images must be positive")
    if args.image_offset < 0:
       parser.error("--image-offset must be non-negative")

    out_dir = Path(args.output_dir).resolve() / (
        f"offset{args.image_offset}_n{args.max_images}_"
        f"{args.shot}shot_seed{args.seed}"
     )
    # No overwrite, even if the run is interrupted.
    out_dir.mkdir(parents=True, exist_ok=False)
    folder = ROOT / f"outputs/ztfd_{args.shot}shot_seed{args.seed}_seedfixed/zentropy_z5"
    prefix = f"MS-COCO_novel_{args.shot}shot_seed{args.seed}"
    vp_path = folder / "visual_prototypes" / f"{prefix}_visual_prototypes.pt"
    tp_path = folder / "text_prototypes" / f"{prefix}_text_prototypes.pt"
    ckpt_path = folder / "checkpoints" / f"dino_fsod_novel_{args.shot}shot_seed{args.seed}_epoch30.pt"
    vp, tp = load_checkpoint(vp_path), load_checkpoint(tp_path)
    ids = vp["class_ids"].long().tolist()
    assert ids == tp["class_ids"].long().tolist() and len(ids) == 20
    ckpt = load_checkpoint(ckpt_path)
    model = DINOPrototypeFSODDetector(
        backend="external",
        dino_repo_dir=str(ROOT / "DINO-main"),
        dino_config=str(ROOT / "DINO-main/config/DINO/DINO_4scale.py"),
        dino_checkpoint=str(ROOT / "DINO_models/checkpoint0033_4scale.pth"),
        num_queries=900,
        use_prototype_feature_residual=True,
        use_prototype_deep_query_guidance=True,
        use_text_guided_subprototype_fusion=True,
    )
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.to(args.device).eval()
    v, t, r = [x.float().to(args.device) for x in
               (vp["prototypes"], tp["prototypes"], vp["role_subprototypes"])]
    coco_root = ROOT / "MS-COCO"
    coco = COCO(str(coco_root / "annotations/novel_val.json"))
    image_ids = sorted(coco.getImgIds())
    random.Random(SAMPLE_SEED).shuffle(image_ids)

    start = args.image_offset
    end = start + args.max_images

    assert end <= len(image_ids), "Requested image range exceeds dataset size"

    image_ids = image_ids[start:end]

    assert len(image_ids) == args.max_images
    names = [
    "baseline",
    "objectness_control",
    "dlqc_last2",
    "dlqc_last3",
    "dlqc_last3_full",
    "dlqc_last3_exp",
    "objectness_plus_dlqc_exp",
]
    if args.primary_only:
        names = [
            "baseline",
            "objectness_control",
            "dlqc_last3_exp",
        ]
    predictions = {name: [] for name in names}
    rows_all, rows_selected = [], []
    qualities, objectness_list, previous_qualities = [], [], []
    zero_area_boxes = 0
    for i, image_id in enumerate(image_ids):
        meta = coco.loadImgs([image_id])[0]
        with Image.open(resolve_image_path(coco_root, meta["file_name"])) as im:
            image = im.convert("RGB")
        size = image.size
        assert size == (meta["width"], meta["height"])
        img = preprocess_image(image, 518).unsqueeze(0).to(args.device)
        outputs = model(img, v, t, r)
        # 6 decoder layers in DINO_4scale: 5 aux + final, same 900 normal queries.
        logits = outputs["class_logits_zhang"][0].detach().cpu()
        boxes = outputs["pred_boxes"][0].detach().cpu()
        aux = outputs["aux_outputs"]
        assert logits.shape == (900, len(ids) + 1)
        assert boxes.shape == (900, 4) and len(aux) == 5, "Expected five genuine auxiliary layers"
        prev, prev2 = [aux[j]["pred_boxes"][0].detach().cpu() for j in (-1, -2)]
        assert prev.shape == prev2.shape == boxes.shape
        assert outputs.get("dn_outputs") is None, "Unexpected denoising output in eval"
        assert all(torch.isfinite(a).all() for a in (logits, boxes, prev, prev2))
        scores, labels = logits.softmax(dim=-1)[:, :-1].max(dim=-1)
        xy = [box_cxcywh_to_xyxy(a).clamp(0, 1) for a in (boxes, prev, prev2)]
        zero_area_boxes += int(((xy[0][:, 2:] - xy[0][:, :2]) <= 0).any(dim=1).sum())
        q1 = paired_iou(xy[0], xy[1])
        q2 = paired_iou(xy[0], xy[2])
        q = (q1 + q2) / 2
        obj = outputs["debug_info"]["dino_objectness_weight"][0].detach().cpu().reshape(-1)
        assert obj.shape == scores.shape and torch.isfinite(obj).all()
        assert bool(((obj >= 0) & (obj <= 1)).all())
        objectness_scores = scores * (1 - LAMBDA + LAMBDA * obj)
        exp_factor = torch.exp(-(1.0 - q) / STRONG_SCALE)

        rankings = {
            "baseline": scores,
            "objectness_control": objectness_scores,
            "dlqc_last2": scores * (1 - LAMBDA + LAMBDA * q1),
            "dlqc_last3": scores * (1 - LAMBDA + LAMBDA * q),
            "dlqc_last3_full": scores * q,
            "dlqc_last3_exp": scores * exp_factor,
            "objectness_plus_dlqc_exp": objectness_scores * exp_factor,
        }
        reference = predictions_to_coco(image_id, ids, logits, boxes, size,
                                        SCORE_THRESHOLD, NMS_THRESHOLD, TOPK)
        for name in names:
            dets, chosen = postprocess(image_id, ids, rankings[name], labels, boxes, size)
            if name == "baseline":
                assert dets == reference, f"Baseline postprocessing differs for image {image_id}"
                selected = chosen
                # Explicit lambda=0 path reproduces official eval bit-for-bit.
                identity, _ = postprocess(image_id, ids, scores * (1. + 0. * q), labels, boxes, size)
                assert identity == reference
            predictions[name].extend(dets)
        diag = diagnosis_rows(coco, image_id, ids, labels, boxes, scores, q, size)
        rows_all.append(diag)
        rows_selected.append(diag[selected])
        qualities.append(q)
        previous_qualities.append(q1)
        objectness_list.append(obj)
        if (i + 1) % 25 == 0 or i + 1 == len(image_ids):
            print(f"images {i+1}/{len(image_ids)}", flush=True)

    metrics = {}
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        metrics[name] = evaluate(coco, predictions[name], image_ids, ids,
                                 out_dir / f"{name}_predictions.json")
    baseline = metrics["baseline"]
    for m in metrics.values():
        m["delta_mAP_pp"] = 100 * (m["mAP"] - baseline["mAP"])
    selected = torch.cat(rows_selected)
    all_rows = torch.cat(rows_all)
    result = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "shot": args.shot, "seed": args.seed, "checkpoint": str(ckpt_path),
        "visual_prototype": str(vp_path), "text_prototype": str(tp_path),
        "image_ids": image_ids,
        "num_images": len(image_ids),
        "sample_seed": SAMPLE_SEED,
        "image_offset": args.image_offset,
        "classification_output": "zhang",
        "lambda": LAMBDA,
        "lambda_full": 1.0,
        "strong_scale": STRONG_SCALE,
        "num_queries": 900,
        "score_threshold": SCORE_THRESHOLD, "nms_threshold": NMS_THRESHOLD, "topk": TOPK,
        "baseline_identity_passed_for_all_images": True,
        "zero_area_final_boxes": zero_area_boxes,
        "quality_all": summarize_values(torch.cat(qualities)),
        "quality_last2_all": summarize_values(torch.cat(previous_qualities)),
        "quality_baseline_retained": summarize_values(selected[:, 1]),
        "objectness_all": summarize_values(torch.cat(objectness_list)),
        "candidate_diagnosis_all": conditional_summary(all_rows),
        "candidate_diagnosis_baseline_retained": conditional_summary(selected),
        "primary_only": args.primary_only,
        "evaluated_methods": names,
        "metrics": metrics,
        "notes": "No training; subset AP only. Candidate matches allow duplicates and exclude crowd GT; they are not COCO TP/FP. COCOeval uses the original selected images and category IDs."
    }
    with (out_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("\nConditioned candidate evidence (baseline retained, IoU=.5):")
    for key, value in result["candidate_diagnosis_baseline_retained"]["0.5"].items():
        if value["candidate_count"]:
            print(key, value)
    print("\nquality retained:", result["quality_baseline_retained"])
    print("method                   mAP(%)   AP50(%)   AP75(%)   AR100(%)   delta_mAP(pp)")
    for name, m in metrics.items():
        print(f"{name:24s} {100*m['mAP']:8.3f} {100*m['AP50']:9.3f} "
              f"{100*m['AP75']:9.3f} {100*m['AR100']:10.3f} {m['delta_mAP_pp']:+13.3f}")
    print("Saved:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
