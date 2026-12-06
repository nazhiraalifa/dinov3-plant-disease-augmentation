"""Environmental-Context Augmentation (ECA - Condition E2).

Applies mask-restricted VegAnn background replacement (p=1.00), mild frame-composition
variation (p=0.70), and multi-leaf background recomposition with core-lesion protection
(p=0.50) to PlantVillage images.

Usage:
    python src/augment_eca_e2.py \
        --e1-dir "data/Data Train E1 - PlantVillage" \
        --mask-dir "data/Masks E1 - PlantVillage" \
        --bg-pool-dir "data/Context Pools/Background Pool" \
        --output-dir "data/Data Train E2 - PlantVillage + Environmental Context Augmentation"
"""

import argparse
import csv
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VALID_EXTS


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_binary_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    return (mask > 127).astype(np.uint8)


def feather_alpha(binary_mask: np.ndarray, radius_px: int = 2) -> np.ndarray:
    alpha = binary_mask.astype(np.float32)
    ksize = 2 * radius_px + 1
    return np.clip(cv2.GaussianBlur(alpha, (ksize, ksize), 0), 0.0, 1.0)


def prepare_vegann_background(bg_rgb: np.ndarray, target_hw: Tuple[int, int], rng: random.Random) -> np.ndarray:
    target_h, target_w = target_hw
    h, w = bg_rgb.shape[:2]
    crop_scale = rng.uniform(0.60, 1.00)
    ch, cw = max(1, int(h * crop_scale)), max(1, int(w * crop_scale))
    top = rng.randint(0, max(0, h - ch))
    left = rng.randint(0, max(0, w - cw))
    bg_crop = cv2.resize(bg_rgb[top:top + ch, left:left + cw], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.50:
        bg_crop = cv2.flip(bg_crop, 1)
    return bg_crop


def transform_foreground_composition(
    leaf_rgb: np.ndarray, alpha: np.ndarray, apply_variation: bool, rng: random.Random
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = leaf_rgb.shape[:2]
    if not apply_variation:
        return leaf_rgb, alpha
    scale_factor = rng.uniform(0.65, 0.95) / 0.72
    angle_deg = rng.uniform(-15.0, 15.0)
    shift_x = rng.uniform(-0.15, 0.15) * W
    shift_y = rng.uniform(-0.15, 0.15) * H
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle_deg, scale_factor)
    M[0, 2] += shift_x
    M[1, 2] += shift_y
    leaf_warped = cv2.warpAffine(leaf_rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    alpha_warped = cv2.warpAffine(alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return leaf_warped, np.clip(alpha_warped, 0.0, 1.0)


def get_random_distractor_leaf(
    patch_pool_files: List[Path], e1_pair_pool: List[Tuple[Path, Path]], target_hw: Tuple[int, int],
    rng: random.Random, feather_radius: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = target_hw
    scale = rng.uniform(0.25, 0.50)
    angle = rng.uniform(-180.0, 180.0)
    if patch_pool_files:
        rgba = cv2.imread(str(rng.choice(patch_pool_files)), cv2.IMREAD_UNCHANGED)
        rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB)
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    else:
        img_p, msk_p = rng.choice(e1_pair_pool)
        rgb = load_rgb(img_p)
        alpha = feather_alpha(load_binary_mask(msk_p), radius_px=feather_radius)

    ys, xs = np.where(alpha > 0.1)
    if len(xs) > 0:
        rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alpha = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    new_w = max(16, int(W * scale))
    aspect = rgb.shape[0] / max(1, rgb.shape[1])
    new_h = max(16, int(new_w * aspect))
    rgb_res = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    alpha_res = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    diag = int(np.ceil(np.sqrt(new_w ** 2 + new_h ** 2)))
    px, py = (diag - new_w) // 2, (diag - new_h) // 2
    rgb_pad = cv2.copyMakeBorder(rgb_res, py, diag - new_h - py, px, diag - new_w - px, cv2.BORDER_REFLECT_101)
    alpha_pad = cv2.copyMakeBorder(alpha_res, py, diag - new_h - py, px, diag - new_w - px, cv2.BORDER_CONSTANT, value=0.0)
    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    rgb_rot = cv2.warpAffine(rgb_pad, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    alpha_rot = cv2.warpAffine(alpha_pad, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return rgb_rot, np.clip(alpha_rot, 0.0, 1.0)


def paste_patch_on_canvas(canvas: np.ndarray, patch_rgb: np.ndarray, patch_alpha: np.ndarray, cx: int, cy: int) -> np.ndarray:
    H, W = canvas.shape[:2]
    ph, pw = patch_rgb.shape[:2]
    x1, y1 = cx - pw // 2, cy - ph // 2
    x2, y2 = x1 + pw, y1 + ph
    ix1, iy1, ix2, iy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if ix1 >= ix2 or iy1 >= iy2:
        return canvas
    px1, py1 = ix1 - x1, iy1 - y1
    px2, py2 = px1 + (ix2 - ix1), py1 + (iy2 - iy1)
    a = patch_alpha[py1:py2, px1:px2, None]
    out = canvas.astype(np.float32)
    out[iy1:iy2, ix1:ix2] = patch_rgb[py1:py2, px1:px2].astype(np.float32) * a + out[iy1:iy2, ix1:ix2] * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_e2_image(
    leaf_rgb: np.ndarray, leaf_mask: np.ndarray, bg_rgb: np.ndarray,
    patch_pool_files: List[Path], e1_pair_pool: List[Tuple[Path, Path]], rng: random.Random,
    p_frame_comp: float = 0.70, p_bg_recomp: float = 0.50, feather_radius: int = 2, max_front_occlusion: float = 0.15
) -> np.ndarray:
    H, W = leaf_rgb.shape[:2]
    canvas = prepare_vegann_background(bg_rgb, (H, W), rng)
    alpha_main = feather_alpha(leaf_mask, radius_px=feather_radius)
    leaf_fg, alpha_fg = transform_foreground_composition(leaf_rgb, alpha_main, rng.random() < p_frame_comp, rng)

    front_distractors = []
    if rng.random() < p_bg_recomp:
        num_distractors = rng.randint(1, 2)
        main_bool = alpha_fg > 0.5
        main_area = float(np.sum(main_bool)) + 1e-6
        kernel_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        core_zone = cv2.erode(main_bool.astype(np.uint8), kernel_core, iterations=1) > 0

        for _ in range(num_distractors):
            d_rgb, d_alpha = get_random_distractor_leaf(patch_pool_files, e1_pair_pool, (H, W), rng, feather_radius)
            if rng.random() < 0.75:
                cx = rng.randint(int(W * 0.10), int(W * 0.90))
                cy = rng.randint(int(H * 0.10), int(H * 0.90))
                canvas = paste_patch_on_canvas(canvas, d_rgb, d_alpha, cx, cy)
            else:
                ph, pw = d_rgb.shape[:2]
                for _ in range(12):
                    cx = rng.choice([rng.randint(0, int(W * 0.25)), rng.randint(int(W * 0.75), W)])
                    cy = rng.choice([rng.randint(0, int(H * 0.25)), rng.randint(int(H * 0.75), H)])
                    test_alpha = np.zeros((H, W), dtype=np.float32)
                    x1, y1 = cx - pw // 2, cy - ph // 2
                    ix1, iy1, ix2, iy2 = max(0, x1), max(0, y1), min(W, x1 + pw), min(H, y1 + ph)
                    if ix1 >= ix2 or iy1 >= iy2:
                        continue
                    test_alpha[iy1:iy2, ix1:ix2] = d_alpha[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
                    d_bool = test_alpha > 0.3
                    if (np.sum(main_bool & d_bool) / main_area) <= max_front_occlusion and not np.any(core_zone & d_bool):
                        front_distractors.append((d_rgb, d_alpha, cx, cy))
                        break

    a_3c = alpha_fg[..., None]
    canvas = (leaf_fg.astype(np.float32) * a_3c + canvas.astype(np.float32) * (1.0 - a_3c)).astype(np.uint8)
    for d_rgb, d_alpha, cx, cy in front_distractors:
        canvas = paste_patch_on_canvas(canvas, d_rgb, d_alpha, cx, cy)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate E2 Environmental-Context Augmented dataset.")
    parser.add_argument("--e1-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--bg-pool-dir", type=Path, required=True)
    parser.add_argument("--patch-pool-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bg_files = sorted([p for p in args.bg_pool_dir.iterdir() if is_image(p)])
    if not bg_files:
        raise FileNotFoundError(f"No background images found in {args.bg_pool_dir}")
    patch_files = sorted([p for p in args.patch_pool_dir.iterdir() if p.suffix.lower() == ".png"]) if (args.patch_pool_dir and args.patch_pool_dir.exists()) else []

    class_names = sorted([p.name for p in args.e1_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    e1_pair_pool = []
    for cls_name in class_names:
        for img_p in sorted((args.e1_dir / cls_name).iterdir()):
            msk_p = args.mask_dir / cls_name / f"{img_p.stem}.png"
            if is_image(img_p) and msk_p.exists():
                e1_pair_pool.append((img_p, msk_p))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for cls_name in class_names:
        dst_cls = args.output_dir / cls_name
        dst_cls.mkdir(parents=True, exist_ok=True)
        for img_p in tqdm(sorted((args.e1_dir / cls_name).iterdir()), desc=f"ECA {cls_name}"):
            msk_p = args.mask_dir / cls_name / f"{img_p.stem}.png"
            if not (is_image(img_p) and msk_p.exists()):
                continue
            out_p = dst_cls / f"{img_p.stem}.jpg"
            aug = synthesize_e2_image(load_rgb(img_p), load_binary_mask(msk_p), load_rgb(rng.choice(bg_files)), patch_files, e1_pair_pool, rng)
            cv2.imwrite(str(out_p), cv2.cvtColor(aug, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            manifest_rows.append({"class_name": cls_name, "source_image": str(img_p), "output_image": str(out_p)})

    manifest_path = args.output_dir / "E2_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_name", "source_image", "output_image"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Saved {len(manifest_rows)} E2 images and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
