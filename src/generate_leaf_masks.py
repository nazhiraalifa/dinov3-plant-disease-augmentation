"""Generate binary leaf masks for PlantVillage (E1) using rembg (u2net).

Usage:
    python src/generate_leaf_masks.py \
        --input-dir "data/Data Train E1 - PlantVillage" \
        --output-dir "data/Masks E1 - PlantVillage"
"""

import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VALID_EXTS


def generate_masks(input_dir: Path, output_dir: Path, model_name: str = "u2net", threshold: int = 127) -> None:
    from rembg import new_session, remove

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    class_dirs = sorted([p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    session = new_session(model_name)

    created, skipped, failed = 0, 0, 0
    for cls_dir in class_dirs:
        dst_dir = output_dir / cls_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        imgs = sorted([p for p in cls_dir.iterdir() if is_image(p)])
        for img_path in tqdm(imgs, desc=f"Masking {cls_dir.name}"):
            mask_path = dst_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                skipped += 1
                continue
            try:
                image = Image.open(img_path).convert("RGB")
                mask = remove(image, session=session, only_mask=True)
                binary_mask = mask.point(lambda px: 255 if px > threshold else 0)
                binary_mask.save(mask_path)
                created += 1
            except Exception as exc:
                failed += 1
                print(f"[FAILED] {cls_dir.name}/{img_path.name}: {exc}")

    print(f"Done. Created: {created} | Skipped: {skipped} | Failed: {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate binary leaf masks with rembg (u2net).")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="u2net")
    parser.add_argument("--threshold", type=int, default=127)
    args = parser.parse_args()
    generate_masks(args.input_dir, args.output_dir, args.model, args.threshold)


if __name__ == "__main__":
    main()
