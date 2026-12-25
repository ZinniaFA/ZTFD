import argparse
import json
import math
import random
import subprocess
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torchvision.ops import box_iou
from scipy.optimize import linear_sum_assignment
from PIL import Image
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.aligners.projection_aligner import ProjectionAligner
from models.detectors import DINOPrototypeFSODDetector
from losses.box_ops import box_cxcywh_to_xyxy
from scripts.evaluate_dino_fsod_coco import (
    load_checkpoint, preprocess_image, resolve_image_path,
)

TAU = 0.10
ALPHA = 0.5
EPS = 1e-5


def diversity(p):
    assert p.ndim == 3 and p.shape[1] > 1
    assert torch.isfinite(p).all() and (p.norm(dim=-1) > 0).all()
    p = F.normalize(p.float(), dim=-1)
    sim = p @ p.transpose(1, 2)
    offdiag = ~torch.eye(p.shape[1], dtype=torch.bool, device=p.device)
    pair = sim[:, offdiag]
    spread = (p - p[:, :1]).norm(dim=-1).amax(dim=1)
    return {
        "shape": list(p.shape),
        "mean_pair_cos": float(pair.mean()),
        "min_pair_cos": float(pair.min()),
        "diverse_classes": int((spread > EPS).sum()),
        "per_class_mean_cos": pair.mean(dim=1).cpu().tolist(),
        "per_class_max_l2_from_first": spread.cpu().tolist(),
    }


def score_sets(q, p, base):
    q, p = F.normalize(q.float(), dim=-1), F.normalize(p.float(), dim=-1)
    s = torch.einsum("qd,crd->qcr", q, p)
    mean = s.mean(dim=-1)
    maximum = s.amax(dim=-1)
    delta = TAU * (
        torch.logsumexp((s - mean.unsqueeze(-1)) / TAU, dim=-1)
        - math.log(s.shape[-1])
    )
    diverse = (p - p[:, :1]).norm(dim=-1).amax(dim=1) > EPS
    delta = torch.where(diverse[None, :], delta.clamp_min(0), 0.)
    return {
        "baseline": base,
        "visual_mean": mean,
        "visual_max": maximum,
        "visual_lme": mean + delta,
        "qavpm": base + ALPHA * delta,
    }, delta


def summarize(scores, labels, baseline_correct):
    if labels.numel() == 0:
        return {}
    pos = scores.gather(1, labels[:, None]).squeeze(1)
    neg = scores.clone()
    neg.scatter_(1, labels[:, None], -float("inf"))
    margin = pos - neg.amax(dim=1)
    correct = scores.argmax(dim=1).eq(labels)
    return {
        "top1_pct": 100 * float(correct.float().mean()),
        "mean_margin": float(margin.mean()),
        "positive_margin_pct": 100 * float((margin > 0).float().mean()),
        "fix_count": int((~baseline_correct & correct).sum()),
        "break_count": int((baseline_correct & ~correct).sum()),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shot", type=int, choices=[1, 2, 5, 10], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    assert args.max_images >= 0

    folder = ROOT / f"outputs/ztfd_{args.shot}shot_seed{args.seed}_seedfixed/zentropy_z5"
    prefix = f"MS-COCO_novel_{args.shot}shot_seed{args.seed}"
    vp = load_checkpoint(folder / "visual_prototypes" / f"{prefix}_visual_prototypes.pt")
    tp = load_checkpoint(folder / "text_prototypes" / f"{prefix}_text_prototypes.pt")
    ckpt_path = folder / "checkpoints" / f"dino_fsod_novel_{args.shot}shot_seed{args.seed}_epoch30.pt"
    ckpt = load_checkpoint(ckpt_path)
    ids = vp["class_ids"].long().tolist()
    assert ids == tp["class_ids"].long().tolist() and len(ids) == 20
    roles = vp["role_subprototypes"].float()
    assert tuple(roles.shape) == (20, 15, 768)

    # Read the trained projection, NOT a new random projection.
    proj = ProjectionAligner(visual_dim=768, text_dim=512, out_dim=512).visual_proj
    key_prefix = "detector.prototype_interaction.alignment.aligner.visual_proj."
    weights = {k[len(key_prefix):]: v for k, v in ckpt["model"].items()
               if k.startswith(key_prefix)}
    proj.load_state_dict(weights, strict=True)
    proj.eval()
    projected = F.normalize(proj(roles.reshape(-1, 768)).reshape(20, 15, 512), dim=-1)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    result = {
        "git_commit": commit, "shot": args.shot, "seed": args.seed,
        "checkpoint": str(ckpt_path), "class_ids": ids,
        "raw": diversity(roles), "projected": diversity(projected),
        "tau": TAU, "alpha": ALPHA,
        "classification_output": "zhang",
        "classification_temperature": None,
    }
    tag = "projection"
    if args.max_images > 0:
        tag = f"query_n{args.max_images}"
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
        temperature = model.detector.prediction_head.temperature
        result["classification_temperature"] = float(temperature)
        v, t, r = (x.to(args.device) for x in
                   (vp["prototypes"].float(), tp["prototypes"].float(), roles))
        coco_root = ROOT / "MS-COCO"
        coco = COCO(str(coco_root / "annotations/novel_val.json"))
        image_ids = sorted(coco.getImgIds())
        random.Random(20261225).shuffle(image_ids)
        image_ids = image_ids[:args.max_images]
        id_to_index = {cid: i for i, cid in enumerate(ids)}
        all_iou, all_labels, all_scores = [], [], []
        max_delta = 0.
        total_gt = 0
        for i, image_id in enumerate(image_ids):
            meta = coco.loadImgs([image_id])[0]
            anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], catIds=ids, iscrowd=False))
                    if not a.get("ignore", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0]
            if not anns:
                continue
            with Image.open(resolve_image_path(coco_root, meta["file_name"])) as im:
                image = im.convert("RGB")
            tensor = preprocess_image(image, 518).unsqueeze(0).to(args.device)
            outputs = model(tensor, v, t, r)
            debug = outputs["debug_info"]
            p_actual = F.normalize(debug["prototype_role_subprototypes"].float(), dim=-1)
            if not all_iou:
                error = float((p_actual.cpu() - projected).abs().max())
                result["projection_debug_max_abs_error"] = error
                assert error < 1e-3, f"Projected tensor differs from forward: {error}"
            logits = outputs["class_logits_zhang"][0].float()
            assert logits.shape == (900, len(ids) + 1)
            # Cosine scale, consistent with the frozen classifier.
            base = logits[:, :len(ids)] * temperature
            features = debug["object_features"][0].float()
            scores, delta = score_sets(features, p_actual, base)
            max_delta = max(max_delta, float(delta.abs().max()))

            gt_xyxy = torch.tensor([[x, y, x+w, y+h] for x,y,w,h in
                                    (a["bbox"] for a in anns)], device=args.device)
            gt_xyxy = (gt_xyxy / gt_xyxy.new_tensor(
                [meta["width"], meta["height"], meta["width"], meta["height"]])).clamp(0, 1)
            labels = torch.tensor([id_to_index[a["category_id"]] for a in anns], device=args.device)
            good = (gt_xyxy[:, 2:] > gt_xyxy[:, :2]).all(dim=1)
            gt_xyxy, labels = gt_xyxy[good], labels[good]
            total_gt += labels.numel()
            if not labels.numel():
                continue
            pred_xyxy = box_cxcywh_to_xyxy(outputs["pred_boxes"][0].float()).clamp(0, 1)
            iou = box_iou(pred_xyxy, gt_xyxy)
            # One-to-one: prioritize the number of IoU >= .5 matched objects.
            quality = iou + (iou >= .5).float() * (len(labels) + 1)
            qi, gi = linear_sum_assignment(-quality.cpu().numpy())
            qi = torch.as_tensor(qi, device=args.device)
            gi = torch.as_tensor(gi, device=args.device)
            all_iou.append(iou[qi, gi].cpu())
            all_labels.append(labels[gi].cpu())
            all_scores.append({name: sc[qi].cpu() for name, sc in scores.items()})
            if (i+1) % 50 == 0:
                print(f"images {i+1}/{len(image_ids)}", flush=True)

        assert all_iou, "No valid GT matches"
        iou, labels = torch.cat(all_iou), torch.cat(all_labels)
        scores = {k: torch.cat([row[k] for row in all_scores]) for k in all_scores[0]}
        result.update(num_images=len(image_ids), image_ids=image_ids, total_gt=total_gt,
                      max_abs_qavpm_delta=max_delta, matching={})
        for threshold in (.5, .75):
            mask = iou >= threshold
            y = labels[mask]
            baseline_correct = scores["baseline"][mask].argmax(dim=1).eq(y)
            result["matching"][str(threshold)] = {
                "num_matches": int(mask.sum()),
                "num_matches_per_class": torch.bincount(y, minlength=len(ids)).tolist(),
                "scores": {k: summarize(sc[mask], y, baseline_correct) for k, sc in scores.items()},
            }
        if args.shot == 1:
            assert max_delta < 1e-6, "1-shot correction should be zero"

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}_{args.shot}shot_seed{args.seed}.json"
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()
