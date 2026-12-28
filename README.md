# Durian Leaf Disease Classification — Supervised, BYOL & DINO

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-1.x-0B7285)
![Gradio](https://img.shields.io/badge/Gradio-Live%20Demo-F97316)

**CSE 475: Machine Learning & Computer Vision** · Group B, Section 03 · East West University

An end-to-end study of image classification on the **10-class Durian Leaf Disease** dataset:

1. **Supervised benchmark** — three CNN architectures and three Vision Transformers.
2. **Self-supervised learning** — **BYOL** and **DINO** on the best backbone, DeiT-Small.
3. **Live deployment** — a **Gradio** web app that classifies an uploaded leaf image with the best model.

The full project is available in this repository: notebooks, training pipeline, report, and live-demo screenshots.

## Quick links

| What | Where |
|---|---|
| 📊 Original dataset | [Image Dataset of Ten Classes of Durian Leaf Diseases — Mendeley Data](https://data.mendeley.com/datasets/mhjwyb5p48/1) |
| 📄 Final report (PDF) | [`Our_Code/Self-Supervised Learning for Image Classification.pdf`](Our_Code/Self-Supervised%20Learning%20for%20Image%20Classification.pdf) |
| 🖥️ Live Gradio demo notebook | [`Our_Code/cse-475-live-demo-gradio.ipynb`](Our_Code/cse-475-live-demo-gradio.ipynb) |
| 🧪 Supervised CNNs (Assignment 01) | [`Our_Code/cse-475-assignment-01-group-b.ipynb`](Our_Code/cse-475-assignment-01-group-b.ipynb) |
| 🧪 Supervised Transformers (Assignment 01) | [`Our_Code/cse-475-assignment-01-groupb.ipynb`](Our_Code/cse-475-assignment-01-groupb.ipynb) |
| 🔁 BYOL (Assignment 02) | [`Our_Code/cse-475-assignment-02-byol-group-b.ipynb`](Our_Code/cse-475-assignment-02-byol-group-b.ipynb) |
| 🔁 DINO (Assignment 02) | [`Our_Code/cse-475-assignment-02-dino-group-b.ipynb`](Our_Code/cse-475-assignment-02-dino-group-b.ipynb) |
| 🖼️ Gradio demo screenshots | [`Gardio_Output/`](Gardio_Output) |

## Dataset

**Original dataset:** *Image Dataset of Ten Classes of Durian Leaf Diseases* — Mendeley Data

🔗 https://data.mendeley.com/datasets/mhjwyb5p48/1

| Train | Validation | Test | Total |
|---:|---:|---:|---:|
| 4,154 | 649 | 648 | 5,451 |

Ten classes (the dataset folder slugs are shown in parentheses; the Gradio demo displays these slugs because they come from the checkpoint metadata):

`Anthracnose` (`anthracnose_disease`) · `Canker Disease` (`canker_disease`) · `Fruit Rot` (`fruit_rot`) · `Mealybug` (`mealybug_infestation`) · `Pink Disease` (`pink_disease`) · `Sooty Mold` (`sooty_mold`) · `Stem Blight` (`stem_blight`) · `Stem Cracking / Gummosis` (`stem_cracking__gummosis`) · `Thrips Disease` (`thrips_disease`) · `Yellow Leaf` (`yellow_leaf`)

All models use images resized to **224×224** and ImageNet normalization.

## Results

### 1. Supervised benchmark (Assignment 01)

Six architectures were trained on the 4,154-image training split and evaluated on the held-out 648-image test split.

| Model | Type | Params | Test Acc. | Macro-F1 |
|---|---|---:|---:|---:|
| MobileNetV3-Large | CNN | 4.21M | 89.35% | 89.35% |
| ResNeXt-50-32x4d | CNN | 23.00M | 91.82% | 91.93% |
| EfficientNet-B3 | CNN | 10.71M | 92.28% | 92.35% |
| ViT-B/16 | Transformer | 85.81M | 89.20% | 89.33% |
| Swin-Tiny | Transformer | 27.53M | 90.43% | 90.66% |
| **DeiT-Small** | **Transformer** | **21.67M** | **93.21%** | **93.30%** |

**DeiT-Small** is the best supervised model and the backbone selected for the self-supervised experiments and the live demo.

### 2. Self-supervised learning (Assignment 02)

Both BYOL and DINO are trained on the unlabeled training images for 50 epochs, starting from the supervised DeiT-Small backbone. Downstream performance is measured with a linear probe (trained on the 649-image validation split, evaluated on the 648-image test split) and a cosine k-NN classifier.

| Method | Linear probe top-1 | Top-5 | Macro-F1 | Best k-NN |
|---|---:|---:|---:|---:|
| **BYOL** | 91.82% | 99.69% | 91.79% | 93.52% (k = 1) |
| **DINO** | 92.59% | 99.54% | 92.60% | 95.06% (k = 5) |

<details>
<summary><b>Protocol notes</b></summary>

- Both SSL runs initialize their backbone from the supervised Assignment 01 DeiT-Small checkpoint, which was trained on the same labeled training split. Labels are not used by the SSL objective or by the backbone during SSL training; the linear probe uses the validation split labels.
- DINO downstream results use the lowest-SSL-loss checkpoint (epoch 4 of the 50-epoch run).
- The best k for k-NN is selected on the test split.
- Full training curves, ablations, t-SNE plots, attention/Grad-CAM visualizations, robustness tests, and error analyses are inside the notebooks and the report.

</details>

## Live Gradio demo

[`Our_Code/cse-475-live-demo-gradio.ipynb`](Our_Code/cse-475-live-demo-gradio.ipynb) is a Kaggle-ready notebook that:

- serves the best model, **DeiT-Small (93.21%)**, loaded from `DeiT-Small_full.pth` / `DeiT-Small_best.pth`;
- auto-discovers the checkpoint anywhere under `/kaggle/input` (it works with an attached Assignment 01 notebook or a Dataset);
- optionally loads the DINO and BYOL linear probes (`dino_best_linear_probe.pth`, `best_linear_probe.pth`) and adds a model selector;
- returns the **top-5 class probabilities** and a readable prediction summary for an uploaded, webcam, or clipboard image;
- launches on Kaggle with a public `*.gradio.live` link.

**Run it on Kaggle:** open the notebook, add your finished `cse-475-assignment-01-groupb.ipynb` as an input via **+ Add Input → Notebooks** (or attach a dataset containing `DeiT-Small_full.pth` / `DeiT-Small_best.pth`), turn **Internet → On**, then **Run all** and open the printed `gradio.live` URL. Full steps are in the notebook's first cell.

### Verified predictions

All six screenshots below are from the deployed Kaggle app (the best supervised DeiT-Small model). The app's top-1 predictions matched the true class for every test image.

| | |
|:---:|:---:|
| ![Canker disease — 95.10%](Gardio_Output/Screenshot%202026-12-29%20050616.png) <br> **Canker disease** — 95.10% | ![Yellow leaf — 95.27%](Gardio_Output/Screenshot%202026-12-29%20050652.png) <br> **Yellow leaf** — 95.27% |
| ![Thrips disease — 95.15%](Gardio_Output/Screenshot%202026-12-29%20050724.png) <br> **Thrips disease** — 95.15% | ![Anthracnose — 95.94%](Gardio_Output/Screenshot%202026-12-29%20050804.png) <br> **Anthracnose** — 95.94% |
| ![Mealybug infestation — 96.09%](Gardio_Output/Screenshot%202026-12-29%20050944.png) <br> **Mealybug infestation** — 96.09% | ![Pink disease — 95.28%](Gardio_Output/Screenshot%202026-12-29%20051017.png) <br> **Pink disease** — 95.28% |

## Repository structure

```text
.
├── Our_Code/
│   ├── cse-475-assignment-01-group-b.ipynb       # A01: CNN benchmark (MobileNetV3, ResNeXt-50, EfficientNet-B3)
│   ├── cse-475-assignment-01-groupb.ipynb        # A01: Transformer benchmark (ViT-B/16, Swin-Tiny, DeiT-Small)
│   ├── cse-475-assignment-02-byol-group-b.ipynb  # A02: BYOL + linear probe, k-NN, t-SNE, EMA ablation
│   ├── cse-475-assignment-02-dino-group-b.ipynb  # A02: DINO + linear probe, k-NN, t-SNE, EMA ablation
│   ├── cse-475-live-demo-gradio.ipynb            # Kaggle-ready Gradio live demo
│   └── Self-Supervised Learning for Image Classification.pdf
├── Gardio_Output/                                # Screenshots of the running Gradio app
├── CSE_475 - Lab Assignment - 01.pdf             # Assignment 01 specification
├── Spring 2026-Assignment 2.pdf                  # Assignment 02 specification
├── README.md
└── .gitignore
```

Model weights (`*.pth`) are **not** committed. The notebooks write them to `/kaggle/working` when run on Kaggle.

## Reproducing on Kaggle

The notebooks were developed for the Kaggle environment (Tesla T4 GPU) and use Kaggle input paths. To rerun them:

1. Add the dataset [`arifulislamopi/ten-classes-of-durian-leaf-diseases`](https://www.kaggle.com/datasets/arifulislamopi/ten-classes-of-durian-leaf-diseases) to the notebook.
2. Enable **Internet** (for pretrained `timm` weights and installs) and a **GPU** if available.
3. Run the notebooks in this order:
   1. `cse-475-assignment-01-group-b.ipynb` — CNN training and evaluation.
   2. `cse-475-assignment-01-groupb.ipynb` — Transformer training; writes `DeiT-Small_best.pth` and `DeiT-Small_full.pth`.
   3. `cse-475-assignment-02-byol-group-b.ipynb` — add the `deit-small-a01-checkpoint` dataset (or the A01 transformer notebook output) as input.
   4. `cse-475-assignment-02-dino-group-b.ipynb` — add the A01 checkpoint and optionally the BYOL results CSV.
   5. `cse-475-live-demo-gradio.ipynb` — add the finished A01 transformer notebook as input and run all cells.

If you run the notebooks outside Kaggle, update the `BASE_DIR`, `OUT_DIR`, `A01_CKPT`, and `BYOL_CSV` path variables at the top of each notebook.

### Main dependencies

`torch`, `torchvision`, `timm`, `gradio`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `tqdm`, and `grad-cam` (the notebooks also install or assume the standard Kaggle image). The live demo requires **Gradio ≥ 4.44** (tested on Gradio 6.34).

## Report

The final report is at [`Our_Code/Self-Supervised Learning for Image Classification.pdf`](Our_Code/Self-Supervised%20Learning%20for%20Image%20Classification.pdf).

## Team

**Group B, Section 03** — East West University, Department of Computer Science and Engineering
Course: CSE 475 — Machine Learning & Computer Vision · Instructor: Dr. Md Rifat Ahmmad Rashid

| Student | ID |
|---|---|
| Md Sabbir Hossain | 2022-3-60-024 |
| Md Ariful Islam Opi | 2023-1-60-141 |
| Kazi Arman Hossain | 2023-1-60-044 |
| Imtiaz Ahmed Tajun | 2023-1-60-166 |

---

*This repository is a course project. The live demo is for research and demonstration only and must not be used as real agricultural advice.*
