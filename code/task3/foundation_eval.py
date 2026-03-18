#!/usr/bin/env python
from __future__ import annotations
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import math
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from metrics import abs_rel_metric, solve_scale_shift
from scannet_dataset import ScanNetDepthDataset

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ZOE_REPO = os.path.join(CURRENT_DIR, "ZoeDepth")

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate foundation depth models on ScanNet with aligned AbsRel.")
    parser.add_argument("--scannet_root", type=str, required=True)
    parser.add_argument("--split_file", type=str, required=True)
    parser.add_argument("--model", type=str, required=True, choices=["depth_anything_v2", "zoedepth"])
    parser.add_argument("--encoder", type=str, default="vitl")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_height", type=int, default=392)
    parser.add_argument("--image_width", type=int, default=518)
    parser.add_argument("--min_depth", type=float, default=0.1)
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--save_json", type=str, default=None)
    return parser.parse_args()


def _read_scene_file(path: str) -> List[str]:
    scenes: List[str] = []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        scenes.append(line)
    return scenes


def _build_eval_dataset(args: argparse.Namespace) -> ScanNetDepthDataset:
    scenes = _read_scene_file(args.split_file)
    return ScanNetDepthDataset(
        scannet_root=args.scannet_root,
        scenes=scenes,
        image_size=(args.image_height, args.image_width),
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        augment=False,
        max_samples=args.max_samples,
    )


def _load_model(args: argparse.Namespace, device: torch.device):
    if args.model == "depth_anything_v2":
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except Exception as e:
            raise ImportError(
                "Depth Anything V2 is not installed. Clone the official repo and add it to PYTHONPATH."
            ) from e

        encoder_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }
        if args.encoder not in encoder_configs:
            raise ValueError("Unsupported encoder for depth_anything_v2. Use vits/vitb/vitl.")
        model = DepthAnythingV2(**encoder_configs[args.encoder])
        return model.to(device).eval()

    if args.model == "zoedepth":
        try:
            model = torch.hub.load(
                ZOE_REPO,
                "ZoeD_N",
                source="local",
                pretrained=True
            )
        except Exception as e:
            raise ImportError(
                "ZoeDepth is not available via torch.hub in the current environment."
            ) from e
        return model.to(device).eval()

    raise ValueError(f"Unsupported model: {args.model}")


def _predict(model_name: str, model, image: torch.Tensor) -> torch.Tensor:
    if model_name == "zoedepth":
        pred = model.infer(image)
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        return pred

    pred = model(image)
    if isinstance(pred, dict):
        for key in ["metric_depth", "predicted_depth", "depth"]:
            if key in pred:
                pred = pred[key]
                break
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    return pred


@torch.no_grad()
def _evaluate(args: argparse.Namespace, dataset: ScanNetDepthDataset, device: torch.device) -> float:
    model = _load_model(args, device)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    total_abs_rel = 0.0
    count = 0
    for i, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        depth = batch["depth"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)

        pred = _predict(args.model, model, image)
        if pred.shape[-2:] != depth.shape[-2:]:
            pred = torch.nn.functional.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        pred = solve_scale_shift(pred, depth, valid_mask)
        abs_rel = abs_rel_metric(pred, depth, valid_mask)
        if math.isnan(abs_rel):
            continue
        total_abs_rel += abs_rel
        count += 1
        if i % 20 == 0:
            print(f"[{args.model}] step {i}/{len(loader)} abs_rel={abs_rel:.4f}")

    if count == 0:
        return float("inf")
    return total_abs_rel / count


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = _build_eval_dataset(args)
    abs_rel = _evaluate(args, dataset, device)
    print(json.dumps({"model": args.model, "abs_rel": abs_rel}, indent=2))
    if args.save_json is not None:
        save_path = Path(args.save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps({"model": args.model, "abs_rel": abs_rel}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
