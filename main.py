"""Entrypoint for training, evaluation, and controlled benchmark of 100x100 YOLO patch."""

from __future__ import annotations

import argparse
import os

from src.benchmark import run_benchmark
from src.evaluate_patch import evaluate_patch
from src.train_patch import train_adversarial_patch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adversarial Patch (100x100) Attack on YOLO Pedestrian Detection"
    )
    parser.add_argument(
        "--mode", choices=["train", "eval", "benchmark", "all"], default="all"
    )
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--patch-size", type=int, default=100)
    parser.add_argument(
        "--patch-mode", choices=["proportional", "fixed"], default="proportional"
    )
    parser.add_argument("--param", choices=["tanh", "clamp"], default="tanh")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--tv-weight", type=float, default=0.08)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--patch-path", default=None)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--transfer-models", nargs="*", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    default_best = os.path.join(
        args.output_dir, f"patch_{args.patch_size}x{args.patch_size}_best.pt"
    )
    default_last = os.path.join(
        args.output_dir, f"patch_{args.patch_size}x{args.patch_size}.pt"
    )

    if args.mode in ("train", "all"):
        train_adversarial_patch(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            model_name=args.model,
            patch_size=args.patch_size,
            patch_mode=args.patch_mode,
            param_mode=args.param,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            tv_weight=args.tv_weight,
            val_ratio=args.val_ratio,
            val_every=args.val_every,
            max_samples=args.max_samples,
        )

    eval_patch_path = args.patch_path or (
        default_best if os.path.exists(default_best) else default_last
    )

    if args.mode in ("eval", "all"):
        evaluate_patch(
            dataset_root=args.dataset_root,
            patch_path=eval_patch_path,
            output_dir=args.output_dir,
            model_name=args.model,
            patch_mode=args.patch_mode,
            conf_thresh=args.conf,
            max_samples=args.max_samples,
        )

    if args.mode in ("benchmark", "all"):
        run_benchmark(
            dataset_root=args.dataset_root,
            adv_patch_path=eval_patch_path,
            output_dir=args.output_dir,
            model_name=args.model,
            patch_mode=args.patch_mode,
            op_conf=args.conf,
            run_ablations=args.ablations,
            transfer_models=args.transfer_models,
        )


if __name__ == "__main__":
    main()
