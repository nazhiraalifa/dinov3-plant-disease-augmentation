# Environmental-Context vs. Acquisition-Quality Augmentation for Lab-to-Field Plant Disease Classification with Frozen DINOv3 Features

Final Group Paper Project for **Statistical Machine Learning (SML D)** — Department of Statistics, Faculty of Science and Data Analytics, **Institut Teknologi Sepuluh Nopember (ITS)**, Surabaya, Indonesia (2026).

---

## 1. Research Task & Overview

Deep learning models reach >99% accuracy on controlled laboratory leaf datasets (PlantVillage) but degrade sharply when evaluated on real-world field photos containing cluttered backgrounds, occlusions, and handheld capture artifacts. This repository contains the code, configuration manifests, archived experiment results, and paper source for a controlled five-condition ablation study using a **frozen pretrained DINOv3 ViT-S/16 backbone** (`facebook/dinov3-vits16-pretrain-lvd1689m`, 384-d CLS token) paired with a single trainable 17-class linear classifier:

- **E1 (Baseline):** Unmodified PlantVillage laboratory images (n_train = 1,868; n_val = 467).
- **E2 (+ECA):** PlantVillage with mask-restricted Environmental-Context Augmentation (`rembg` `u2net` leaf masks + 449 VegAnn natural vegetation backgrounds, mild framing, and lesion-protected multi-leaf recomposition).
- **E3 (+AQA):** PlantVillage with global Acquisition-Quality Augmentation (down-sampling, Gaussian blur, directional motion blur, Gaussian sensor noise, and brightness/contrast shifts).
- **E4 (+ECA -> AQA):** Sequential combination applying AQA onto E2 images using matched per-image SHA-256 seeds.
- **E5 (Field Reference):** Unaugmented real-field PlantSeg images (n_train = 1,488; n_val = 373).

All five conditions are evaluated over **3 random seeds** on two strictly unseen external field test sets — **PlantDoc** (17 classes, n = 1,174) and **PlantCity** (6 overlapping classes evaluated inside the full 17-class head, n = 428) — using Macro-F1 (primary), Weighted-F1, Accuracy, Balanced Accuracy, paired bootstrap 95% CIs, Holm–Bonferroni corrected McNemar tests, and pixel-level Wasserstein-1 shift analysis across 10,562 images.

---

## 2. Group Members & Contributions (Group 2 — SML D)

| Name | NRP | Primary Contributions |
| :--- | :--- | :--- |
| **Nazhira Alifa Prasetya** | 5003241052 | Frozen DINOv3 feature extraction, linear classifier training, shift & statistical evaluation |
| **Gregorius Sebastian Maitimo** | 5003241100 | Frozen DINOv3 feature extraction, linear classifier training, multi-seed experiments |
| **Prasasti Ratu Kinasih** | 5003241041 | Environmental-Context Augmentation (ECA) pipeline & leaf masking |
| **Stanislaus Wisnu Putra Yovianto** | 5003241170 | Acquisition-Quality Augmentation (AQA/EQA) & sequential E4 pipeline |

---

## 3. Repository Structure

```text
dinov3-plant-disease-augmentation/
├── README.md                                 # Project overview, setup, and exact reproduction commands
├── LICENSE                                   # MIT License
├── requirements.txt                          # Pinned Python dependencies (Python 3.10–3.11)
├── .gitignore                                # Excludes raw images, checkpoints, caches, and secrets
├── configs/
│   ├── classes_17.json                       # Canonical 17-class mapping (7 species) & split counts
│   ├── eca_e2_config.yaml                    # Exact E2 ECA hyperparameters
│   ├── aqa_v9_config.yaml                    # Exact E3/E4 AQA hyperparameters
│   └── experiment_config.yaml                # DINOv3 checkpoint, preprocessing, seeds, LR/WD grid
├── src/
│   ├── __init__.py
│   ├── generate_leaf_masks.py                # Stage 1: rembg (u2net) binary leaf mask generator
│   ├── augment_eca_e2.py                     # Stage 2: Offline E2 ECA generator
│   ├── augment_aqa_e3_e4.py                  # Stage 3: Offline E3 & E4 AQA generator
│   ├── extract_and_train_dinov3.py           # Stage 4: Frozen DINOv3 ViT-S/16 + 3-seed linear probe
│   ├── run_shift_and_significance.py         # Stage 5: Pixel-level Wasserstein shift & Spearman alignment
│   └── reproduce_tables_and_figures.py       # Stage 6: Regenerates all paper figures & tables from CSVs
├── notebooks/
│   ├── 01_masking_e1_and_eca_e2.ipynb        # Original Google Colab notebook (E1 masks + E2 ECA)
│   ├── 02_aqa_v9_e3.ipynb                    # Original Google Colab notebook (E3 AQA)
│   └── 03_aqa_v9_e4_combined.ipynb           # Original Google Colab notebook (E4 ECA -> AQA)
├── results/
│   ├── REKAP_ALL_EXPERIMENTS_E1_to_E5.csv    # Final 3-seed results (E1–E5 on PlantDoc & PlantCity)
│   ├── statistical_significance_tests.csv    # Paired bootstrap 95% CI, McNemar chi^2, Holm p-values
│   ├── shift_summary_stats.csv               # Descriptive HSV sat, border edge, Lab-Otsu fg occupancy
│   ├── shift_distance_vs_E1.csv              # Wasserstein-1 distances & % shift reductions
│   ├── alignment_shift_vs_f1.csv             # Joined shift reduction & F1 gains
│   ├── spearman_alignment_shift_vs_f1.csv    # Spearman rank correlations (E1–E5 and E1–E4)
│   ├── shift_metrics_per_image_lab_otsu.csv  # Per-image visual metrics across all 10,562 images
│   ├── figures/                              # Generated 300-DPI paper figures (Fig. 1–4)
│   └── tables/                               # Generated Markdown paper tables (Table I, IV, V, VI)
└── paper/
    ├── V4_Compact_DINOv3_PlantDisease_Revised.docx
    └── README.md
```

---

## 4. Environment Setup

Tested on **Python 3.10 / 3.11** (Google Colab and local macOS/Linux):

```bash
git clone https://github.com/nazhiraalifa/dinov3-plant-disease-augmentation
cd dinov3-plant-disease-augmentation

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on DINOv3 weights:** Accessing `facebook/dinov3-vits16-pretrain-lvd1689m` via Hugging Face `transformers` requires accepting the Meta DINOv3 license on Hugging Face and authenticating locally (`huggingface-cli login`). Never commit access tokens to GitHub.

---

## 5. Dataset Sources & Expected Directory Layout

Raw datasets are **not committed** to this repository due to size and licensing. Download them from their original published sources:

| Dataset | Role | Original Source / DOI |
| :--- | :--- | :--- |
| **PlantVillage** | Lab training & clean val (E1–E4) | Hughes & Salathé (2015), `arXiv:1511.08060` |
| **PlantSeg** | Real-field training reference (E5) | Wei et al. (2024), Zenodo `10.5281/zenodo.13293890` / `arXiv:2409.04038` |
| **PlantDoc** | Unseen external test set 1 (17 cls) | Singh et al. (2020), CoDS-COMAD `10.1145/3371158.3371196` |
| **PlantCity** | Unseen external test set 2 (6 cls) | Khan et al. (2025/2026), *Data in Brief* `10.1016/j.dib.2025.112130` & Mendeley Data V4 `10.17632/w8kh2xkspx.4` |
| **VegAnn** | 449 field backgrounds for E2/E4 | Madec et al. (2023), *Scientific Data* `10.1038/s41597-023-02098-y` |

After aligning class folders to the 17 names in `configs/classes_17.json`, place them under `data/`:

```text
data/
├── Data Train E1 - PlantVillage/
├── Data Train E5 - PlantSeg/
├── Data Test 1 - PlantDoc/
├── Data Test 2 - PlantCity/
└── Context Pools/
    └── Background Pool/          # 449 VegAnn natural field backgrounds
```

---

## 6. Exact Commands to Reproduce Every Table and Figure

### A. Fast Reproduction of All Paper Tables & Figures (No Raw Images Required)

All final experiment logs and per-image shift measurements (10,562 images) are archived in `results/`. Run these two commands from the repository root to verify all shift statistics and regenerate **Fig. 1–4** and **Tables I, IV, V, VI**:

```bash
# 1. Re-verify pixel-level summary stats, Wasserstein-1 distances, and Spearman rank correlations
python src/run_shift_and_significance.py \
    --per-image-csv results/shift_metrics_per_image_lab_otsu.csv \
    --results-csv results/REKAP_ALL_EXPERIMENTS_E1_to_E5.csv \
    --output-dir results/verified_shift

# 2. Reproduce Fig. 1–4 (results/figures/*.png) and Markdown tables (results/tables/*.md)
python src/reproduce_tables_and_figures.py --results-dir results
```

### B. Full End-to-End Pipeline Reproduction (From Raw Datasets)

```bash
# Step 1: Generate binary leaf masks for PlantVillage E1 using rembg (u2net)
python src/generate_leaf_masks.py \
    --input-dir "data/Data Train E1 - PlantVillage" \
    --output-dir "data/Masks E1 - PlantVillage"

# Step 2: Generate E2 (Environmental-Context Augmentation, seed=42)
python src/augment_eca_e2.py \
    --e1-dir "data/Data Train E1 - PlantVillage" \
    --mask-dir "data/Masks E1 - PlantVillage" \
    --bg-pool-dir "data/Context Pools/Background Pool" \
    --output-dir "data/Data Train E2 - PlantVillage + Environmental Context Augmentation" \
    --seed 42

# Step 3: Generate E3 (AQA on E1) and E4 (AQA on E2) with matched SHA-256 seeds
python src/augment_aqa_e3_e4.py --mode E3 \
    --input-dir "data/Data Train E1 - PlantVillage" \
    --output-dir "data/Data Train E3 - PlantVillage + Acquisition Quality Augmentation" \
    --seed 42

python src/augment_aqa_e3_e4.py --mode E4 \
    --input-dir "data/Data Train E2 - PlantVillage + Environmental Context Augmentation" \
    --output-dir "data/Data Train E4 - PlantVillage + ECA + AQA" \
    --seed 42

# Step 4: Extract frozen DINOv3 ViT-S/16 CLS embeddings & run 3-seed linear-probe benchmark
python src/extract_and_train_dinov3.py \
    --data-root data \
    --classes-config configs/classes_17.json \
    --output-dir results/runs \
    --conditions E1 E2 E3 E4 E5 \
    --seeds 42 43 44
```

---

## 7. Summary of Main Results (3-Seed Mean ± SD, %)

| Test Set | Exp. | Condition | Macro-F1 (Primary) | Weighted-F1 | Accuracy | Balanced Acc. |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **PlantDoc** (17 cls, n = 1,174) | E1 | PV Baseline | 44.92 ± 0.59 | 48.86 ± 0.46 | 50.03 ± 0.39 | 46.33 ± 0.51 |
| **PlantDoc** | E2 | PV + ECA | **46.37 ± 0.45** | **50.69 ± 0.38** | **51.65 ± 0.40** | **48.01 ± 0.56** |
| **PlantDoc** | E3 | PV + AQA | 44.43 ± 0.41 | 48.55 ± 0.26 | 49.49 ± 0.37 | 45.62 ± 0.62 |
| **PlantDoc** | E4 | PV + ECA → AQA | 45.20 ± 0.26 | 49.22 ± 0.29 | 49.86 ± 0.22 | 47.28 ± 0.10 |
| **PlantDoc** | E5 | PlantSeg (Field) | **65.85 ± 0.60** | **69.52 ± 0.50** | **70.02 ± 0.66** | **66.62 ± 0.86** |
| **PlantCity** (6 cls, n = 428) | E1 | PV Baseline | 21.49 ± 1.19 | 21.52 ± 1.10 | 23.60 ± 1.42 | 21.91 ± 1.40 |
| **PlantCity** | E2 | PV + ECA | 28.82 ± 0.60 | 26.77 ± 0.69 | 26.01 ± 1.35 | 26.75 ± 1.22 |
| **PlantCity** | E3 | PV + AQA | 14.27 ± 1.26 | 14.63 ± 1.44 | 16.90 ± 1.33 | 15.19 ± 1.10 |
| **PlantCity** | E4 | PV + ECA → AQA | **35.48 ± 0.56** | **33.73 ± 0.47** | **33.80 ± 0.36** | **34.15 ± 0.42** |
| **PlantCity** | E5 | PlantSeg (Field) | 31.66 ± 1.94 | 32.49 ± 1.64 | 31.85 ± 1.56 | 29.06 ± 1.66 |

---

## 8. Seeds, Hardware, and Runtime

- **Random Seeds:** Global split and augmentation seed `42`; per-image AQA seeds derived deterministically via SHA-256 (`42|PlantVillage|<relative_path>`); linear-probe training evaluated across 3 seeds.
- **Hardware:** Google Colab free tier — NVIDIA Tesla T4 GPU (16 GB VRAM) for E1 and E5 feature extraction and training; CPU runtime for offline E2–E4 extraction (`extract_train_sec = 490.42 s` for E2).
- **Training Speed:** Linear probe training averaged **0.620 s to 0.983 s per run** once 384-d CLS embeddings were extracted.

---

## 9. AI-Tool Usage Disclosure & License

AI coding and writing assistants were used during development to debug Python utilities, organize repository scripts, and check English grammar. All datasets, augmentation runs, model trainings, statistical tests, shift calculations, and literature verifications were executed and verified by the authors.

This repository is released under the **MIT License** (see `LICENSE`).
