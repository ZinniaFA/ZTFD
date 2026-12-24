
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.prototypes.text_prototype import (
    TextPrototypeModule,
    load_description_cache,
)


def aggregate_dctpa(x, alpha, beta, tau):
    # x: [20, 9, 512]
    n, m, dim = x.shape
    assert m == 9 and n >= 2

    # Only the first six descriptions are reweighted.
    first_six = x[:, :6]
    t = F.normalize(first_six, dim=-1)

    # Leave-one-view-out category centers.
    centers = F.normalize(
        first_six.sum(dim=1, keepdim=True) - first_six,
        dim=-1,
    )

    # Similarities: class, view, candidate class.
    sim = torch.einsum("cmd,kmd->cmk", t, centers)

    own = sim[torch.arange(n), :, torch.arange(n)]

    mask = torch.eye(n, dtype=torch.bool)[:, None, :]
    negative = sim.masked_fill(mask, float("-inf"))
    strongest, competitor = negative.max(dim=-1)

    discrimination = own - strongest

    # Redundancy among six standard views.
    pairwise = torch.einsum("cmd,cjd->cmj", t, t)
    diagonal = torch.eye(6, dtype=torch.bool)
    redundancy = (
        pairwise.clamp_min(0)
        .masked_fill(diagonal, 0)
        .sum(dim=-1) / 5
    )

    adaptive = torch.softmax(
        (discrimination - beta * redundancy) / tau,
        dim=-1,
    )

    weights = torch.full((n, 9), 1.0 / 9)

    weights[:, :6] = (6.0 / 9) * (
        (1.0 - alpha) / 6 + alpha * adaptive
    )

    # Fallback if no view has positive discrimination.
    fallback = discrimination.max(dim=1).values <= 0
    weights[fallback] = 1.0 / 9

    prototypes = F.normalize(
        (x * weights.unsqueeze(-1)).sum(dim=1),
        dim=-1,
    )

    return prototypes, weights, discrimination, redundancy, competitor, fallback


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=0.2)
    args = parser.parse_args()

    assert 0 <= args.alpha <= 1
    assert args.beta >= 0 and args.tau > 0

    baseline_path = Path(args.baseline)

    baseline = torch.load(
        baseline_path,
        map_location="cpu",
        weights_only=False,
    )

    records = load_description_cache(
        baseline["description_cache"]
    )

    assert len(records) == 20
    assert len({r.category_id for r in records}) == 20
    assert all(len(r.descriptions) == 9 for r in records)

    module = TextPrototypeModule(
        clip_model_name=baseline["clip_model_name"],
        clip_pretrained=baseline["clip_pretrained"],
        pca_components=baseline["pca_components"],
        use_global_decentering=baseline["use_global_decentering"],
    ).eval()

    original, class_ids, debug = module(records)

    original = original.cpu()
    class_ids = class_ids.cpu()
    reference = baseline["prototypes"].float()

    assert torch.equal(class_ids, baseline["class_ids"])

    error = (original - reference).abs().max().item()
    similarity = F.cosine_similarity(original, reference)

    print("Baseline max absolute error:", error)
    print("Baseline min cosine similarity:", similarity.min().item())

    if not torch.allclose(
        original, reference, atol=1e-5, rtol=1e-4
    ):
        raise RuntimeError(
            "Rebuilt prototypes do not match historical baseline."
        )

    projected = debug["projected_features"].cpu()

    by_id = {
        r.category_id: projected[i * 9:(i + 1) * 9]
        for i, r in enumerate(records)
    }

    x = torch.stack([
        by_id[int(cid)] for cid in class_ids
    ])

    assert torch.isfinite(x).all()
    assert (x.norm(dim=-1) > 1e-8).all()

    enhanced, weights, d, r, competitor, fallback = aggregate_dctpa(
        x, args.alpha, args.beta, args.tau
    )

    if args.alpha == 0:
        enhanced = reference.clone()

    enhanced[fallback] = reference[fallback]

    assert enhanced.shape == reference.shape
    assert torch.isfinite(enhanced).all()
    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(len(class_ids)),
        atol=1e-6,
    )

    cosine = F.cosine_similarity(enhanced, reference)

    print("\nDCTPA diagnostics")
    print("Prototype shape:", enhanced.shape)
    print("Weight min/max:", weights.min().item(), weights.max().item())
    print("Weight sums:", weights.sum(dim=1))
    print("Fallback classes:", int(fallback.sum()))
    print("New/old mean cosine:", cosine.mean().item())
    print("New/old min cosine:", cosine.min().item())

    print("\nFirst category weights:", weights[0].tolist())
    print("First category discrimination:", d[0].tolist())
    print("First category redundancy:", r[0].tolist())

    payload = dict(baseline)
    payload["prototypes"] = enhanced
    payload["dctpa"] = {
        "alpha": args.alpha,
        "beta": args.beta,
        "tau": args.tau,
        "weights": weights,
        "discrimination": d,
        "redundancy": r,
        "competitor_class_ids": class_ids[competitor],
        "fallback": fallback,
        "baseline_path": str(baseline_path),
        "baseline_max_error": error,
    }

    if args.output:
        output = Path(args.output)

        if output.exists() or output.resolve() == baseline_path.resolve():
            raise FileExistsError(output)

        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output)
        print("Saved:", output)


if __name__ == "__main__":
    main()
