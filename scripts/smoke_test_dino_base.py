
"""
DINO base detector single-batch smoke test.

This script is for reproduction debugging only.
It does not produce formal training results.
"""

import sys
import time
import random
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "DINO-main"))

from main import get_args_parser, build_model_main
from util.slconfig import SLConfig
from util.misc import collate_fn
from util.get_param_dicts import get_param_dict
from datasets import build_dataset
from torch.utils.data import DataLoader


def main():

    assert torch.cuda.is_available(), "CUDA unavailable"

    device = torch.device("cuda")

    # 1. Random seed
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print("\n[1/8] CUDA and random seed: OK")

    # 2. Load DINO configuration
    parser = get_args_parser()

    args = parser.parse_args([
        "-c",
        str(ROOT / "DINO-main/config/DINO/DINO_4scale.py"),
        "--coco_path",
        str(ROOT / "outputs/official_dino_base_coco"),
        "--device", "cuda",
        "--num_workers", "0",
    ])

    cfg = SLConfig.fromfile(args.config_file)

    for key, value in cfg._cfg_dict.to_dict().items():
        if key not in vars(args):
            setattr(args, key, value)

    args.backbone_weights = str(
        ROOT / "weights/resnet50-0676ba61.pth"
    )

    args.batch_size = 1
    args.distributed = False

    # Smaller images for smoke testing only.
    args.data_aug_scales = [400]
    args.data_aug_max_size = 667
    args.data_aug_scales2_resize = [400, 500, 600]
    args.data_aug_scales2_crop = [300, 400]

    print("\n[2/8] DINO configuration: OK")

    # 3. Build detector
    model, criterion, postprocessors = build_model_main(args)

    model = model.to(device)
    criterion = criterion.to(device)

    model.train()
    criterion.train()

    num_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("\n[3/8] DINO model built: OK")
    print("Parameters:", num_parameters)
    print("Queries:", args.num_queries)

    # 4. Load COCO base dataset
    dataset = build_dataset(
        image_set="train",
        args=args,
    )

    print("\n[4/8] COCO dataset loaded: OK")
    print("Base dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    for samples, targets in loader:
        if targets[0]["labels"].numel() > 0:
            break
    else:
        raise RuntimeError("No valid training sample")

    print("Input shape:", samples.tensors.shape)
    print("Labels:", targets[0]["labels"].tolist())
    print("Target boxes:", targets[0]["boxes"].shape)

    samples = samples.to(device)

    targets = [
        {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in target.items()
        }
        for target in targets
    ]

    # 5. Prepare optimizer
    optimizer = torch.optim.AdamW(
        get_param_dict(args, model),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    # 6. Forward
    outputs = model(samples, targets)

    assert torch.isfinite(outputs["pred_logits"]).all()
    assert torch.isfinite(outputs["pred_boxes"]).all()

    print("\n[5/8] DINO forward: OK")
    print("Pred logits:", outputs["pred_logits"].shape)
    print("Pred boxes:", outputs["pred_boxes"].shape)

    # 7. Loss
    loss_dict = criterion(outputs, targets)
    weight_dict = criterion.weight_dict

    loss = sum(
        loss_dict[k] * weight_dict[k]
        for k in loss_dict
        if k in weight_dict
    )

    assert torch.isfinite(loss), "Non-finite loss"

    print("\n[6/8] Loss calculation: OK")

    for name in ["loss_ce", "loss_bbox", "loss_giou"]:
        if name in loss_dict:
            print(name, "=", loss_dict[name].item())

    print("Total loss:", loss.item())

    # 8. Backward
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        args.clip_max_norm,
    )

    assert torch.isfinite(grad_norm), "Non-finite gradients"

    print("\n[7/8] Backward: OK")
    print("Gradient norm:", grad_norm.item())

    # 9. Update parameters
    optimizer.step()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print("\n[8/8] Optimizer step: OK")
    print("Iteration time:", round(elapsed, 3), "seconds")
    print(
        "Peak allocated GPU memory:",
        round(peak_memory, 3),
        "GiB",
    )

    print("\nALL DINO SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
