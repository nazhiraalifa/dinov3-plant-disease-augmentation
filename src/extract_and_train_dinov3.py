"""Frozen DINOv3 ViT-S/16 feature extraction and 17-class linear-probe benchmark (E1-E5).

Usage:
    python src/extract_and_train_dinov3.py \
        --data-root "data/" \
        --output-dir "results/runs/" \
        --conditions E1 E2 E3 E4 E5
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CHECKPOINT = "facebook/dinov3-vits16-pretrain-lvd1689m"


def collect_labeled_images(root: Path, class_names: List[str]) -> Tuple[List[Path], np.ndarray]:
    paths, labels = [], []
    cls_to_idx = {c.lower(): i for i, c in enumerate(class_names)}
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith(".") or sub.name == "documentation_examples":
            continue
        key = sub.name.lower()
        if key not in cls_to_idx:
            continue
        lbl = cls_to_idx[key]
        for p in sorted(sub.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                paths.append(p)
                labels.append(lbl)
    return paths, np.array(labels, dtype=np.int64)


@torch.no_grad()
def extract_cls_embeddings(
    paths: List[Path], processor, backbone, device: str, batch_size: int = 64
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    feats = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Extracting DINOv3 CLS", leave=False):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        out = backbone(**inputs)
        cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
        feats.append(cls_emb)
    return np.vstack(feats).astype(np.float32), time.perf_counter() - t0


def fit_linear_probe(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    num_classes: int, lr: float, wd: float, seed: int, epochs: int = 100, batch_size: int = 128, device: str = "cpu"
) -> Tuple[nn.Module, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    model = nn.Linear(X_tr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)

    best_val_f1, best_state = -1.0, None
    n = len(X_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_val_t).argmax(dim=1).cpu().numpy()
        vf1 = f1_score(y_val, preds, average="macro", zero_division=0)
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model.eval(), best_val_f1, time.perf_counter() - t0


def evaluate_model(model: nn.Module, X_te: np.ndarray, y_te: np.ndarray, device: str) -> Dict[str, float]:
    with torch.no_grad():
        preds = model(torch.from_numpy(X_te).to(device)).argmax(dim=1).cpu().numpy()
    present_labels = sorted(np.unique(y_te).tolist())
    return {
        "weighted_f1": f1_score(y_te, preds, labels=present_labels, average="weighted", zero_division=0) * 100.0,
        "macro_f1": f1_score(y_te, preds, labels=present_labels, average="macro", zero_division=0) * 100.0,
        "accuracy": accuracy_score(y_te, preds) * 100.0,
        "balanced_acc": balanced_accuracy_score(y_te, preds) * 100.0,
        "preds": preds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen DINOv3 ViT-S/16 linear-probe experiments E1-E5.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes_17.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--conditions", nargs="+", default=["E1", "E2", "E3", "E4", "E5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()

    cfg = json.loads(args.classes_config.read_text(encoding="utf-8"))
    class_names = [c["folder_name"] for c in cfg["classes"]]
    num_classes = len(class_names)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(CHECKPOINT)
    backbone = AutoModel.from_pretrained(CHECKPOINT).to(device).eval()

    folder_map = {
        "E1": args.data_root / "Data Train E1 - PlantVillage",
        "E2": args.data_root / "Data Train E2 - PlantVillage + Environmental Context Augmentation",
        "E3": args.data_root / "Data Train E3 - PlantVillage + Acquisition Quality Augmentation",
        "E4": args.data_root / "Data Train E4 - PlantVillage + ECA + AQA",
        "E5": args.data_root / "Data Train E5 - PlantSeg",
    }
    test_map = {
        "Test1_PlantDoc": args.data_root / "Data Test 1 - PlantDoc",
        "Test2_PlantCity": args.data_root / "Data Test 2 - PlantCity",
    }

    test_embeds = {}
    for tname, tpath in test_map.items():
        tp, ty = collect_labeled_images(tpath, class_names)
        tX, _ = extract_cls_embeddings(tp, processor, backbone, device)
        test_embeds[tname] = (tX, ty)

    e1_paths, e1_y = collect_labeled_images(folder_map["E1"], class_names)
    idx_all = np.arange(len(e1_paths))
    pv_tr_idx, pv_val_idx = train_test_split(idx_all, test_size=0.20, stratify=e1_y, random_state=42)
    X_pv_val, _ = extract_cls_embeddings([e1_paths[i] for i in pv_val_idx], processor, backbone, device)
    y_pv_val = e1_y[pv_val_idx]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for cond in args.conditions:
        cpaths, cy = collect_labeled_images(folder_map[cond], class_names)
        if cond in {"E1", "E2", "E3", "E4"}:
            tr_stems = {(e1_paths[i].parent.name.lower(), e1_paths[i].stem.lower()) for i in pv_tr_idx}
            tr_sel = [i for i, p in enumerate(cpaths) if (p.parent.name.lower(), p.stem.lower().removesuffix("_e2")) in tr_stems]
            X_tr, ext_sec = extract_cls_embeddings([cpaths[i] for i in tr_sel], processor, backbone, device)
            y_tr = cy[tr_sel]
            X_val, y_val = X_pv_val, y_pv_val
        else:
            tr_i, va_i = train_test_split(np.arange(len(cpaths)), test_size=0.20, stratify=cy, random_state=42)
            X_tr, ext_sec = extract_cls_embeddings([cpaths[i] for i in tr_i], processor, backbone, device)
            y_tr = cy[tr_i]
            X_val, _ = extract_cls_embeddings([cpaths[i] for i in va_i], processor, backbone, device)
            y_val = cy[va_i]

        best_cfg, best_vf1 = (0.005, 0.0), -1.0
        for lr in [0.001, 0.005, 0.01]:
            for wd in [0.0, 0.0001, 0.001, 0.01]:
                _, vf1, _ = fit_linear_probe(X_tr, y_tr, X_val, y_val, num_classes, lr, wd, seed=42, device=device)
                if vf1 > best_vf1:
                    best_vf1, best_cfg = vf1, (lr, wd)

        best_lr, best_wd = best_cfg
        for tname, (X_te, y_te) in test_embeds.items():
            runs = []
            for sd in args.seeds:
                mdl, _, tr_sec = fit_linear_probe(X_tr, y_tr, X_val, y_val, num_classes, best_lr, best_wd, seed=sd, device=device)
                res = evaluate_model(mdl, X_te, y_te, device)
                res["train_sec"] = tr_sec
                runs.append(res)
            summary_rows.append({
                "experiment": cond, "test_set": tname, "n_seeds": len(args.seeds),
                "n_train": len(y_tr), "n_val": len(y_val), "n_test": len(y_te),
                "best_lr": best_lr, "best_wd": best_wd,
                "weighted_f1_mean": round(float(np.mean([r["weighted_f1"] for r in runs])), 2),
                "weighted_f1_std": round(float(np.std([r["weighted_f1"] for r in runs], ddof=1)), 2),
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in runs])), 2),
                "accuracy_std": round(float(np.std([r["accuracy"] for r in runs], ddof=1)), 2),
                "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in runs])), 2),
                "macro_f1_std": round(float(np.std([r["macro_f1"] for r in runs], ddof=1)), 2),
                "balanced_acc_mean": round(float(np.mean([r["balanced_acc"] for r in runs])), 2),
                "balanced_acc_std": round(float(np.std([r["balanced_acc"] for r in runs], ddof=1)), 2),
                "avg_train_sec": round(float(np.mean([r["train_sec"] for r in runs])), 3),
                "extract_train_sec": round(ext_sec, 2),
                "checkpoint": CHECKPOINT,
            })

    out_csv = args.output_dir / "REKAP_ALL_EXPERIMENTS_E1_to_E5.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"Saved experiment summary to {out_csv}")


if __name__ == "__main__":
    main()
