"""Acquisition-Quality Augmentation V9 (Conditions E3 and E4).

Applies five deterministic global image degradations (down-sampling, Gaussian blur,
motion blur, Gaussian noise, exposure variations) to either E1 (producing E3) or
E2 (producing E4) with matched SHA-256 per-image seeds.

Usage (E3):
    python src/augment_aqa_e3_e4.py --mode E3 \
        --input-dir "data/Data Train E1 - PlantVillage" \
        --output-dir "data/Data Train E3 - PlantVillage + Acquisition Quality Augmentation"

Usage (E4):
    python src/augment_aqa_e3_e4.py --mode E4 \
        --input-dir "data/Data Train E2 - PlantVillage + Environmental Context Augmentation" \
        --output-dir "data/Data Train E4 - PlantVillage + ECA + AQA"
"""

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PARAM_RANGES = {
    "downsample_scale": (0.80, 0.95),
    "gaussian_sigma": (0.30, 0.70),
    "motion_kernel_sizes": (3, 5),
    "motion_angle_degrees": (0.0, 180.0),
    "noise_std": (2.0, 6.0),
    "brightness": (-10.0, 10.0),
    "contrast": (0.90, 1.10),
}
AUGMENTATION_ORDER = ["down_sampling", "gaussian_blur", "motion_blur", "noise", "exposure_variations"]


def stable_seed_for_image(relative_path: str, global_seed: int = 42, namespace: str = "PlantVillage") -> int:
    payload = f"{global_seed}|{namespace}|{relative_path}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def apply_down_sampling(image: np.ndarray, scale: float) -> np.ndarray:
    h, w = image.shape[:2]
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))


def apply_motion_blur(image: np.ndarray, kernel_size: int, angle_degrees: float) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    c = (kernel_size - 1) / 2.0
    ang = math.radians(angle_degrees)
    x1, y1 = int(round(c - c * math.cos(ang))), int(round(c - c * math.sin(ang)))
    x2, y2 = int(round(c + c * math.cos(ang))), int(round(c + c * math.sin(ang)))
    cv2.line(kernel, (x1, y1), (x2, y2), color=1.0, thickness=1)
    total = float(kernel.sum()) or 1.0
    return cv2.filter2D(image, ddepth=-1, kernel=kernel / total)


def apply_gaussian_noise(image: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(loc=0.0, scale=float(std), size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_exposure_variations(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    out = (image.astype(np.float32) - 127.5) * float(contrast) + 127.5 + float(brightness)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_aqa_v9(image: np.ndarray, seed: int) -> Tuple[np.ndarray, Dict]:
    rng = np.random.default_rng(seed)
    params = {
        "downsample_scale": float(rng.uniform(*PARAM_RANGES["downsample_scale"])),
        "gaussian_sigma": float(rng.uniform(*PARAM_RANGES["gaussian_sigma"])),
        "motion_kernel_size": int(rng.choice(PARAM_RANGES["motion_kernel_sizes"])),
        "motion_angle_degrees": float(rng.uniform(*PARAM_RANGES["motion_angle_degrees"])),
        "noise_std": float(rng.uniform(*PARAM_RANGES["noise_std"])),
        "brightness": float(rng.uniform(*PARAM_RANGES["brightness"])),
        "contrast": float(rng.uniform(*PARAM_RANGES["contrast"])),
    }
    res = apply_down_sampling(image, params["downsample_scale"])
    res = apply_gaussian_blur(res, params["gaussian_sigma"])
    res = apply_motion_blur(res, params["motion_kernel_size"], params["motion_angle_degrees"])
    res = apply_gaussian_noise(res, params["noise_std"], rng)
    res = apply_exposure_variations(res, params["brightness"], params["contrast"])
    return res, params


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply AQA V9 to generate E3 (from E1) or E4 (from E2).")
    parser.add_argument("--mode", choices=["E3", "E4"], required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes_17.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = json.loads(args.classes_config.read_text(encoding="utf-8"))
    expected_classes = [c["folder_name"] for c in cfg["classes"]]

    records = []
    for cls_name in expected_classes:
        cls_dir = args.input_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID_EXTS and "documentation_examples" not in p.parts:
                records.append((cls_name, p))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cls_name, img_p in tqdm(records, desc=f"AQA V9 ({args.mode})"):
        stem = img_p.stem[:-3] if img_p.stem.lower().endswith("_e2") else img_p.stem
        seed_key = (img_p.relative_to(args.input_dir).parent / f"{stem}.jpg").as_posix()
        img_seed = stable_seed_for_image(seed_key, global_seed=args.seed)

        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        aug, params = apply_aqa_v9(rgb, img_seed)

        out_dir = args.output_dir / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f"{stem}.jpg"
        Image.fromarray(aug, mode="RGB").save(out_p, format="JPEG", quality=95, optimize=True)
        manifest.append({"mode": args.mode, "class_name": cls_name, "input_path": str(img_p), "output_path": str(out_p), "seed_key": seed_key, "random_seed": img_seed, **params})

    pd.DataFrame(manifest).to_csv(args.output_dir / f"{args.mode}_aqa_v9_manifest.csv", index=False)
    (args.output_dir / f"{args.mode}_aqa_v9_config.json").write_text(json.dumps({
        "mode": args.mode, "version": "v9", "global_random_seed": args.seed,
        "parameter_ranges": PARAM_RANGES, "augmentation_order": AUGMENTATION_ORDER,
        "processed": len(manifest), "created_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print(f"Completed {args.mode} AQA V9: {len(manifest)} images saved to {args.output_dir}")


if __name__ == "__main__":
    main()
