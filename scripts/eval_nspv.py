"""NSPV V1 (Native-Space Prototype Verification + Cross-Space Consistency) + DLQC formal evaluator."""
import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.nn import functional as F
from torchvision.ops import roi_align

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.box_ops import box_cxcywh_to_xyxy
from models.backbones import DINOv2Backbone
from models.detectors import DINOPrototypeFSODDetector
from scripts.evaluate_cdfsod_nap import batched_class_nms, predictions_to_coco
from scripts.evaluate_dino_fsod_coco import (
    load_checkpoint,
    preprocess_image,
    resolve_image_path,
)

SAMPLE_SEED = 20261225
SCORE_THRESHOLD = 0.001
NMS_THRESHOLD = 0.5
TOPK = 100
DLQC_STRONG_SCALE = 0.05
DINOV2_TEMP = 0.07
NSPV_ALPHA = 0.5
NSPV_GAMMA = 0.5


def paired_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[:, :2], b[:, :2])
    rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp_min(0).prod(dim=1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(dim=1)
    bb = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(dim=1)
    union = aa + bb - inter
    return torch.where(union > 0, inter / union.clamp_min(torch.finfo(a.dtype).tiny), 0.0).clamp(0, 1)


def postprocess_single(image_id, ids, scores, labels, boxes, image_size):
    keep = torch.nonzero(scores >= SCORE_THRESHOLD, as_tuple=False).flatten()
    if not keep.numel():
        return []
    xyxy = box_cxcywh_to_xyxy(boxes[keep]).clamp(0, 1)
    width, height = image_size
    xyxy = xyxy * xyxy.new_tensor([width, height, width, height])
    local = batched_class_nms(xyxy, scores[keep], labels[keep], NMS_THRESHOLD)[:TOPK]
    selected = keep[local]
    return [
        {
            "image_id": image_id,
            "category_id": int(ids[label]),
            "bbox": [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
            "score": float(score),
        }
        for (x1, y1, x2, y2), score, label in zip(
            xyxy[local].tolist(), scores[selected].tolist(), labels[selected].tolist()
        )
    ]


def postprocess_multilabel(image_id, ids, score_mat, boxes, image_size):
    _, num_c = score_mat.shape
    flat_scores = score_mat.reshape(-1)
    keep = torch.nonzero(flat_scores >= SCORE_THRESHOLD, as_tuple=False).flatten()
    if not keep.numel():
        return []
    q_idx = keep // num_c
    c_idx = keep % num_c
    scores = flat_scores[keep]
    xyxy = box_cxcywh_to_xyxy(boxes[q_idx]).clamp(0, 1)
    width, height = image_size
    xyxy = xyxy * xyxy.new_tensor([width, height, width, height])
    local = batched_class_nms(xyxy, scores, c_idx, NMS_THRESHOLD)[:TOPK]
    return [
        {
            "image_id": image_id,
            "category_id": int(ids[label]),
            "bbox": [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
            "score": float(score),
        }
        for (x1, y1, x2, y2), score, label in zip(
            xyxy[local].tolist(), scores[local].tolist(), c_idx[local].tolist()
        )
    ]


def extract_dinov2_rois(dinov2: DINOv2Backbone, img: torch.Tensor, boxes_cxcywh: torch.Tensor) -> torch.Tensor:
    features = dinov2.model.forward_features(img)
    fmap = dinov2._tokens_to_map(features["x_norm_patchtokens"])  # [1, 768, 37, 37]
    boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).clamp(0.0, 1.0) * float(img.shape[-1])
    batch_idx = torch.zeros((boxes_xyxy.shape[0], 1), device=img.device, dtype=boxes_xyxy.dtype)
    rois = torch.cat([batch_idx, boxes_xyxy.to(img.device)], dim=1)
    spatial_scale = fmap.shape[-1] / float(img.shape[-1])
    roi_feats = roi_align(
        fmap, rois, output_size=(7, 7), spatial_scale=spatial_scale, sampling_ratio=2, aligned=True
    )
    return F.normalize(roi_feats.mean(dim=(2, 3)), dim=-1, eps=1e-6).detach().cpu()


def fuse_log_probs(fg_prob, p_base, p_v2, alpha: float):
    fused_log = (1.0 - alpha) * p_base.clamp_min(1e-8).log() + alpha * p_v2.clamp_min(1e-8).log()
    return fg_prob[:, None] * fused_log.softmax(dim=-1)


def evaluate(coco, predictions, image_ids, ids, save_path: Path | None = None):
    if save_path is not None:
        save_path.write_text(json.dumps(predictions), encoding="utf-8")
    if predictions:
        dt = coco.loadRes([{**d} for d in predictions])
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
    keys = ["mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100"]
    idxs = [0, 1, 2, 3, 4, 5, 8]
    return {**{k: float(ev.stats[i]) for k, i in zip(keys, idxs)}, "num_predictions": len(predictions)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", type=int, choices=[1, 2, 5, 10], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all 4031 COCO novel val images.")
    parser.add_argument("--image-offset", type=int, default=0)
    parser.add_argument("--primary-only", action="store_true", help="Evaluate the 6 formal thesis table methods.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    tag = (
        f"full_{args.shot}shot_seed{args.seed}"
        if args.max_images == 0
        else f"offset{args.image_offset}_n{args.max_images}_{args.shot}shot_seed{args.seed}"
    )
    out_dir = Path(args.output_dir).resolve() / tag
    summary_path = out_dir / "summary.json"
    if args.skip_existing and summary_path.exists():
        print(f"Skipping existing: {summary_path}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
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

    dinov2 = DINOv2Backbone(
        weights_path=str(ROOT / "weights/dinov2_vitb14.pth"),
        repo_dir=str(ROOT / "dinov2-main"),
    ).to(args.device).eval()

    v = vp["prototypes"].float().to(args.device)
    t = tp["prototypes"].float().to(args.device)
    r = vp["role_subprototypes"].float().to(args.device)
    vp_norm_cpu = F.normalize(vp["prototypes"].float(), dim=-1, eps=1e-6)

    coco_root = ROOT / "MS-COCO"
    coco = COCO(str(coco_root / "annotations/novel_val.json"))
    all_ids = sorted(coco.getImgIds())
    if args.max_images == 0:
        image_ids = all_ids
    else:
        random.Random(SAMPLE_SEED).shuffle(all_ids)
        image_ids = all_ids[args.image_offset : args.image_offset + args.max_images]

    methods = [
        "baseline",
        "dlqc",
        "nspv_single_only",
        "nspv_only",
        "nspv_single_dlqc",
        "nspv_dlqc",
    ]
    if not args.primary_only:
        methods.extend(["nspv_g0_only", "nspv_g0_dlqc", "nspv_g10_ml_dlqc"])

    preds = {m: [] for m in methods}
    t_dino, t_v2 = 0.0, 0.0

    for i, image_id in enumerate(image_ids):
        meta = coco.loadImgs([image_id])[0]
        with Image.open(resolve_image_path(coco_root, meta["file_name"])) as im:
            image = im.convert("RGB")
        size = image.size
        img = preprocess_image(image, 518).unsqueeze(0).to(args.device)

        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        outputs = model(img, v, t, r)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        ts1 = time.perf_counter()
        t_dino += ts1 - ts0

        logits_z = outputs["class_logits_zhang"][0].detach().cpu()
        boxes = outputs["pred_boxes"][0].detach().cpu()
        aux = outputs["aux_outputs"]
        prev1 = aux[-1]["pred_boxes"][0].detach().cpu()
        prev2 = aux[-2]["pred_boxes"][0].detach().cpu()

        xy = [box_cxcywh_to_xyxy(b).clamp(0, 1) for b in (boxes, prev1, prev2)]
        q = 0.5 * (paired_iou(xy[0], xy[1]) + paired_iou(xy[0], xy[2]))
        exp_factor = torch.exp(-(1.0 - q) / DLQC_STRONG_SCALE)

        probs_z = logits_z.softmax(dim=-1)
        fg_prob = (1.0 - probs_z[:, -1]).clamp(1e-8, 1.0)
        p_base = logits_z[:, :-1].softmax(dim=-1)
        base_scores, base_labels = probs_z[:, :-1].max(dim=-1)

        if i < 5:
            ref_dets = predictions_to_coco(image_id, ids, logits_z, boxes, size, SCORE_THRESHOLD, NMS_THRESHOLD, TOPK)
            base_dets = postprocess_single(image_id, ids, base_scores, base_labels, boxes, size)
            assert base_dets == ref_dets, f"Baseline mismatch on image {image_id}"
        else:
            base_dets = postprocess_single(image_id, ids, base_scores, base_labels, boxes, size)
        preds["baseline"].extend(base_dets)
        preds["dlqc"].extend(postprocess_single(image_id, ids, base_scores * exp_factor, base_labels, boxes, size))

        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        ts2 = time.perf_counter()
        roi_vecs = extract_dinov2_rois(dinov2, img, boxes)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        ts3 = time.perf_counter()
        t_v2 += ts3 - ts2

        p_v2 = ((roi_vecs @ vp_norm_cpu.T) / DINOV2_TEMP).softmax(dim=-1)
        bhatt = (p_base.clamp_min(1e-8) * p_v2.clamp_min(1e-8)).sqrt().sum(dim=-1).clamp(1e-4, 1.0)
        b_factor = bhatt.pow(NSPV_GAMMA)
        m_fused = fuse_log_probs(fg_prob, p_base, p_v2, NSPV_ALPHA)

        sc_f, lb_f = m_fused.max(dim=-1)
        preds["nspv_single_only"].extend(postprocess_single(image_id, ids, sc_f * b_factor, lb_f, boxes, size))
        preds["nspv_only"].extend(postprocess_multilabel(image_id, ids, m_fused * b_factor[:, None], boxes, size))
        preds["nspv_single_dlqc"].extend(
            postprocess_single(image_id, ids, sc_f * b_factor * exp_factor, lb_f, boxes, size)
        )
        preds["nspv_dlqc"].extend(
            postprocess_multilabel(image_id, ids, m_fused * (b_factor * exp_factor)[:, None], boxes, size)
        )

        if not args.primary_only:
            preds["nspv_g0_only"].extend(postprocess_single(image_id, ids, sc_f, lb_f, boxes, size))
            preds["nspv_g0_dlqc"].extend(postprocess_single(image_id, ids, sc_f * exp_factor, lb_f, boxes, size))
            preds["nspv_g10_ml_dlqc"].extend(
                postprocess_multilabel(image_id, ids, m_fused * (bhatt * exp_factor)[:, None], boxes, size)
            )

        if (i + 1) % 200 == 0 or i + 1 == len(image_ids):
            print(f"[{args.shot}shot s{args.seed}] {i + 1}/{len(image_ids)} images ({time.time() - t_start:.1f}s)", flush=True)

    save_pred_names = {"nspv_only", "nspv_dlqc"}
    metrics = {}
    for name in methods:
        save_path = (out_dir / f"{name}_preds.json") if name in save_pred_names else None
        metrics[name] = evaluate(coco, preds[name], image_ids, ids, save_path=save_path)

    base_map = metrics["baseline"]["mAP"]
    dlqc_map = metrics["dlqc"]["mAP"]
    for m in metrics.values():
        m["delta_vs_base_pp"] = 100.0 * (m["mAP"] - base_map)
        m["delta_vs_dlqc_pp"] = 100.0 * (m["mAP"] - dlqc_map)

    n = len(image_ids)
    timing = {
        "dino_ms_per_img": round(1000.0 * t_dino / n, 2),
        "dinov2_roi_ms_per_img": round(1000.0 * t_v2 / n, 2),
        "dinov2_overhead_pct": round(100.0 * t_v2 / max(t_dino, 1e-6), 2),
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    result = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "shot": args.shot,
        "seed": args.seed,
        "num_images": n,
        "image_offset": args.image_offset,
        "config": {
            "alpha": NSPV_ALPHA,
            "gamma": NSPV_GAMMA,
            "dinov2_temp": DINOV2_TEMP,
            "dlqc_strong_scale": DLQC_STRONG_SCALE,
            "primary_only": args.primary_only,
        },
        "timing": timing,
        "metrics": metrics,
    }
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"NSPV V1 | {args.shot}-shot Seed {args.seed} | N={n} | {timing['total_elapsed_sec']}s")
    print("=" * 92)
    print(f"{'method':20s} {'mAP(%)':>8s} {'AP50':>8s} {'AP75':>8s} {'APs':>7s} {'vsBase':>8s} {'vsDLQC':>8s}")
    for name, m in metrics.items():
        print(
            f"{name:20s} {100*m['mAP']:8.3f} {100*m['AP50']:8.3f} {100*m['AP75']:8.3f} "
            f"{100*m['AP_small']:7.3f} {m['delta_vs_base_pp']:+8.3f} {m['delta_vs_dlqc_pp']:+8.3f}"
        )
    print("Saved:", summary_path, flush=True)


if __name__ == "__main__":
    main()