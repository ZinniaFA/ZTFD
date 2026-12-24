"""Prototype-guided Hard Negative Mining and Adaptive Ranking."""

import torch
from torch import nn
from torch.nn import functional as F

from .box_ops import box_cxcywh_to_xyxy, box_area


def pairwise_box_iou(boxes1, boxes2):
    """Compute ordinary IoU between two sets of xyxy boxes."""

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    left_top = torch.maximum(
        boxes1[:, None, :2],
        boxes2[None, :, :2],
    )

    right_bottom = torch.minimum(
        boxes1[:, None, 2:],
        boxes2[None, :, 2:],
    )

    wh = (right_bottom - left_top).clamp(min=0)

    intersection = wh[..., 0] * wh[..., 1]

    union = (
        area1[:, None]
        + area2[None, :]
        - intersection
    )

    return intersection / union.clamp(min=1e-8)


class PHNRLoss(nn.Module):
    """Prototype-guided hard negative ranking loss."""

    def __init__(
        self,
        topk=3,
        iou_min=0.1,
        iou_max=0.5,
        margin_min=0.02,
        margin_max=0.10,
        positive_iou_min=0.5,
    ):
        super().__init__()

        if topk < 1:
            raise ValueError("PHNR topk must be >= 1")

        if not 0 <= iou_min < iou_max <= 1:
            raise ValueError("Invalid PHNR IoU range")

        if not 0 <= margin_min <= margin_max:
            raise ValueError("Invalid PHNR margin range")

        if not 0 <= positive_iou_min <= 1:
            raise ValueError("Invalid positive IoU threshold")

        self.topk = topk
        self.iou_min = iou_min
        self.iou_max = iou_max
        self.margin_min = margin_min
        self.margin_max = margin_max
        self.positive_iou_min = positive_iou_min

    def forward(
        self,
        similarities,
        pred_boxes,
        targets,
        indices,
    ):
        """
        similarities: [B, Q, C], raw cosine similarities
        pred_boxes:   [B, Q, 4], normalized cxcywh
        targets:      list of target dictionaries
        indices:      Hungarian matching results
        """

        if similarities.ndim != 3:
            raise ValueError("Expected similarities [B, Q, C]")

        if similarities.shape[:2] != pred_boxes.shape[:2]:
            raise ValueError("Query dimensions do not match")

        zero = similarities.sum() * 0.0

        all_losses = []

        device = similarities.device

        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):

            if src_idx.numel() == 0:
                continue

            gt_boxes = targets[batch_idx]["boxes"].to(device)
            gt_labels = targets[batch_idx]["labels"].to(device)

            if gt_boxes.numel() == 0:
                continue

            src_idx = src_idx.to(device)
            tgt_idx = tgt_idx.to(device)

            scores = similarities[batch_idx]

            # Mining decisions do not require gradients.
            with torch.no_grad():

                query_boxes = box_cxcywh_to_xyxy(
                    pred_boxes[batch_idx].detach().float()
                )

                target_boxes = box_cxcywh_to_xyxy(
                    gt_boxes.float()
                )

                ious = pairwise_box_iou(
                    query_boxes,
                    target_boxes,
                )

                # Exclude every matched positive query.
                unmatched = torch.ones(
                    scores.shape[0],
                    dtype=torch.bool,
                    device=device,
                )

                unmatched[src_idx] = False

                # Protect all annotated ground-truth objects.
                safe_negative = (
                    unmatched
                    & (ious.amax(dim=1) < self.iou_max)
                )

            for positive_idx, gt_idx in zip(src_idx, tgt_idx):

                label = gt_labels[gt_idx].long()

                with torch.no_grad():

                    positive_iou = ious[positive_idx, gt_idx]

                    if positive_iou < self.positive_iou_min:
                        continue

                    current_ious = ious[:, gt_idx]

                    candidate_mask = (
                        safe_negative
                        & (current_ious >= self.iou_min)
                        & (current_ious < self.iou_max)
                    )

                    candidate_idx = torch.where(
                        candidate_mask
                    )[0]

                    if candidate_idx.numel() == 0:
                        continue

                    # Mine candidates by target prototype similarity.
                    mining_scores = scores.detach()[
                        candidate_idx, label
                    ]

                    k = min(self.topk, candidate_idx.numel())

                    selected = torch.topk(
                        mining_scores,
                        k=k,
                        largest=True,
                    ).indices

                    negative_idx = candidate_idx[selected]

                    negative_ious = current_ious[negative_idx]

                    adaptive_margin = (
                        self.margin_min
                        + (self.margin_max - self.margin_min)
                        * (self.iou_max - negative_ious)
                        / (self.iou_max - self.iou_min)
                    )

                # Keep gradients for ranking scores.
                positive_score = scores[positive_idx, label]

                negative_scores = scores[negative_idx, label]

                ranking_loss = F.relu(
                    adaptive_margin
                    + negative_scores
                    - positive_score
                )

                all_losses.append(ranking_loss)

        if not all_losses:
            return (
                zero,
                zero.detach(),
                zero.detach(),
            )

        losses = torch.cat(all_losses)

        loss_phnr = losses.mean()

        num_pairs = losses.new_tensor(
            float(losses.numel())
        )

        active_pairs = (
            losses.detach() > 0
        ).float().sum()

        return loss_phnr, num_pairs, active_pairs