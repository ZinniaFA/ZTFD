
"""
DINO base detector multi-batch smoke test.

Temporary reproduction debugging script.
Remove after the formal training pipeline is validated.
"""

import argparse
import sys
import time
import random
import statistics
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


def parse_smoke_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=50
    )
    parser.add_argument(
        "--batch-size", type=int, default=1
    )
    parser.add_argument(
        "--full-size", action="store_true"
    )
    parser.add_argument(
        "--num-workers", type=int, default=2
    )

    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("Steps and batch size must be positive")

    if args.num_workers < 0:
        parser.error("Workers must be non-negative")

    return args


def main():

    smoke_args = parse_smoke_args()

    assert torch.cuda.is_available(), "CUDA unavailable"

    device = torch.device("cuda")

    # 1. Random seed
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # 2. Load DINO config
    parser = get_args_parser()

    args = parser.parse_args([
        "-c",
        str(ROOT / "DINO-main/config/DINO/DINO_4scale.py"),
        "--coco_path",
        str(ROOT / "outputs/official_dino_base_coco"),
        "--device", "cuda",
        "--num_workers", str(smoke_args.num_workers),
    ])

    cfg = SLConfig.fromfile(args.config_file)

    for key, value in cfg._cfg_dict.to_dict().items():
        if key not in vars(args):
            setattr(args, key, value)

    args.backbone_weights = str(
        ROOT / "weights/resnet50-0676ba61.pth"
    )

    args.batch_size = smoke_args.batch_size
    args.distributed = False
    args.amp = False

    if not smoke_args.full_size:
        args.data_aug_scales = [400]
        args.data_aug_max_size = 667
        args.data_aug_scales2_resize = [400, 500, 600]
        args.data_aug_scales2_crop = [300, 400]

    print("\n========== SMOKE TEST CONFIG ==========")
    print("Steps:", smoke_args.steps)
    print("Batch size:", args.batch_size)
    print("Full size:", smoke_args.full_size)
    print("Image scales:", args.data_aug_scales)
    print("Max image size:", args.data_aug_max_size)
    print("Learning rate:", args.lr)
    print("Backbone LR:", args.lr_backbone)
    print("AMP:", args.amp)

    # 3. Build model
    model, criterion, postprocessors = build_model_main(args)

    model = model.to(device)
    criterion = criterion.to(device)

    model.train()
    criterion.train()

    print("\nDINO model built: OK")

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # 4. Build dataset
    dataset = build_dataset(
        image_set="train",
        args=args,
    )

    print("Base dataset size:", len(dataset))

    generator = torch.Generator()
    generator.manual_seed(42)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=smoke_args.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        generator=generator,
        pin_memory=True,
    )

    # 5. Optimizer
    optimizer = torch.optim.AdamW(
        get_param_dict(args, model),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    loss_history = []
    grad_history = []
    time_history = []
    end_to_end_history = []

    skipped_batches = 0

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    total_start = time.perf_counter()
    batch_start = total_start

    print("\n========== TRAINING START ==========")

    # 6. Continuous training
    for samples, targets in loader:

        # Avoid empty-box batches in this smoke test.
        if any(t["labels"].numel() == 0 for t in targets):
            skipped_batches += 1
            continue

        samples = samples.to(device)

        targets = [
            {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        step_start = time.perf_counter()

        # Forward
        outputs = model(samples, targets)

        assert torch.isfinite(
            outputs["pred_logits"]
        ).all(), "Non-finite logits"

        assert torch.isfinite(
            outputs["pred_boxes"]
        ).all(), "Non-finite boxes"

        # Loss
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        loss = sum(
            loss_dict[k] * weight_dict[k]
            for k in loss_dict
            if k in weight_dict
        )

        assert torch.isfinite(loss), "Non-finite loss"

        # Backward
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            args.clip_max_norm,
        )

        assert torch.isfinite(
            grad_norm
        ), "Non-finite gradients"

        # Update parameters
        optimizer.step()

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - step_start

        loss_value = loss.item()
        grad_value = grad_norm.item()

        loss_history.append(loss_value)
        grad_history.append(grad_value)
        time_history.append(elapsed)

        step = len(loss_history)

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        print(
            f"Step [{step:03d}/{smoke_args.steps}] "
            f"Loss={loss_value:.4f} | "
            f"CE={loss_dict['loss_ce'].item():.4f} | "
            f"BBox={loss_dict['loss_bbox'].item():.4f} | "
            f"GIoU={loss_dict['loss_giou'].item():.4f} | "
            f"Grad={grad_value:.4f} | "
            f"Time={elapsed:.3f}s | "
            f"PeakMem={peak_memory:.3f}GiB"
        )

        now = time.perf_counter()
        end_to_end_history.append(now - batch_start)
        batch_start = now

        if step >= smoke_args.steps:
            break

    total_elapsed = time.perf_counter() - total_start

    # 7. Final summary
    completed = len(loss_history)

    assert completed == smoke_args.steps, (
        f"Only completed {completed} steps"
    )

    window = min(10, completed)

    first_loss = statistics.mean(
        loss_history[:window]
    )

    last_loss = statistics.mean(
        loss_history[-window:]
    )

    # Exclude first five warm-up steps for timing.
    stable_times = time_history[5:] or time_history
    stable_e2e = (
        end_to_end_history[5:] or end_to_end_history
    )

    mean_time = statistics.mean(stable_times)
    mean_e2e = statistics.mean(stable_e2e)

    print("\n========== TRAINING SUMMARY ==========")

    print("Completed steps:", completed)
    print("Skipped batches:", skipped_batches)

    print("Initial loss:", round(loss_history[0], 6))
    print("Final loss:", round(loss_history[-1], 6))

    print(
        f"First {window} steps mean loss:",
        round(first_loss, 6)
    )

    print(
        f"Last {window} steps mean loss:",
        round(last_loss, 6)
    )

    print("Min loss:", round(min(loss_history), 6))
    print("Max loss:", round(max(loss_history), 6))

    print(
        "Max gradient norm:",
        round(max(grad_history), 6)
    )

    print(
        "Mean compute iteration time:",
        round(mean_time, 3),
        "seconds"
    )

    print(
        "Mean end-to-end iteration time:",
        round(mean_e2e, 3),
        "seconds"
    )

    print(
        "Throughput:",
        round(args.batch_size / mean_e2e, 3),
        "images/s"
    )

    print(
        "Peak allocated GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            3
        ),
        "GiB"
    )

    print(
        "Peak reserved GPU memory:",
        round(
            torch.cuda.max_memory_reserved() / 1024**3,
            3
        ),
        "GiB"
    )

    print(
        "Total training time:",
        round(total_elapsed, 3),
        "seconds"
    )

    print("NaN / Inf checks: PASSED")
    print("ALL DINO MULTI-BATCH TESTS PASSED")


if __name__ == "__main__":
    main()
