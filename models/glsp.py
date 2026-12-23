"""Offline global-local subprototype refinement for masked Zentropy supports.

Operate on CPU, after feature extraction. No learned parameters or detector changes.
"""
import numpy as np


GRID = 4


def pool_regions(features: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool one padded [C,H,W] crop into at most GRID**2 valid local vectors."""
    if features.ndim != 3 or valid.shape != features.shape[1:] or weights.shape != features.shape[:1]:
        raise ValueError("Expected features [C,H,W], valid [H,W] and channel weights [C]")
    y, x = np.nonzero(valid)
    channels = features.shape[0]
    if len(y) < 2:
        return np.empty((0, channels), dtype=np.float32)

    # Each crop has its own grid, independent of other crops' padding.
    rows = (y - y.min()) * GRID // (y.max() - y.min() + 1)
    cols = (x - x.min()) * GRID // (x.max() - x.min() + 1)
    bins = rows * GRID + cols
    patches = features[:, y, x].T
    pooled = np.stack([patches[bins == i].mean(axis=0) for i in np.unique(bins)])
    pooled = pooled * weights
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    keep = lengths[:, 0] > 1e-8
    return pooled[keep] / lengths[keep]


def refine_subprototypes(centers, class_ids, labels, regions, strength):
    """Keep one global center and blend the others with distinct class-local regions.

    centers: normalized [classes, slots, channels] Sinkhorn output.
    regions: one [valid cells, channels] array per support, in labels order.
    """
    if not 0 <= strength <= 1:
        raise ValueError("GLSP strength must be in [0, 1]")
    if centers.ndim != 3 or len(centers) != len(class_ids) or len(labels) != len(regions):
        raise ValueError("Mismatched centers, classes or support regions")
    if not np.array_equal(np.unique(labels), class_ids):
        raise ValueError("GLSP requires the builder's sorted class IDs")
    result = centers.copy()
    stats = []
    for row, class_id in enumerate(class_ids):
        members = np.flatnonzero(labels == class_id)
        local = np.concatenate([regions[i] for i in members], axis=0)
        if not np.isfinite(local).all() or not np.isfinite(centers[row]).all():
            raise ValueError(f"Non-finite features for class {class_id}")
        count = 0
        if strength > 0 and len(local) >= 2:
            # Reward agreement with this slot and novelty relative to previous choices.
            closest = local @ centers[row, 0]
            for slot, anchor in enumerate(centers[row, 1:], start=1):
                agreement = np.clip(local @ anchor, 0, 1)
                scores = agreement * np.maximum(0, 1 - closest)
                best = int(np.argmax(scores))
                if scores[best] <= 1e-6:
                    continue
                gate = strength * agreement[best] / np.sqrt(len(members))
                mixed = (1 - gate) * anchor + gate * local[best]
                result[row, slot] = mixed / max(float(np.linalg.norm(mixed)), 1e-8)
                closest = np.maximum(closest, local @ local[best])
                closest[best] = 1.0
                count += 1
        stats.append({
            "class_id": int(class_id), "shots": len(members),
            "valid_regions": len(local), "refined_slots": count,
        })
    return result, stats
