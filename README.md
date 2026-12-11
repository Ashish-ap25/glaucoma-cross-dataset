# Cross-dataset generalization of deep learning glaucoma detection

Code accompanying the manuscript:

> **Label definition rather than image appearance limits cross-dataset generalization of deep learning glaucoma detection from fundus photographs**
> Archana C, Ashish A P, Bhuvan R, Akshay S
> Amrita School of Computing, Amrita Vishwa Vidyapeetham, Mysuru, India
> *(submitted to Scientific Reports)*

## What this study does
Five CNN architectures (ResNet50, DenseNet121, EfficientNet-B0, ConvNeXt-Tiny, MobileNetV3-Large) were trained with three seeds on each of four public fundus datasets (G1020, ORIGA, Chákṣu, REFUGE) and evaluated once on the locked test sets of all four datasets under a pre-registered protocol (258 trained models + 40 linear probes). The study measures label-structure consistency (AUROC of the expert vertical cup-to-disc ratio against each dataset's labels) and tests input representations, label-free adaptation, comparison with five experts, Grad-CAM, and training on expert vote fractions.

## Repository contents
| Path | Contents |
|---|---|
| `code/glaucoma_pipeline.py` | Shared pipeline: data loading, augmentation, model construction (timm), training loop, validation predictions |
| `notebooks/Glaucoma_Claud.ipynb` | Full analysis notebook (all cells, outputs cleared) |
| `requirements.txt` | Python packages used |

**Being added:** `protocol/` (pre-registered protocol), `splits/` (frozen train/val/test lists with MD5 manifests), `reports/` (per-image predictions and result tables), `paper_tables/`, `app/` (prototype screening application), `requirements_freeze.txt` (exact package versions).

## Data
The fundus images are **not** redistributed here. Obtain them from the original sources:
- **G1020**: Bajwa et al., 2020 (arXiv:2006.09158)
- **ORIGA**: Zhang et al., 2010
- **REFUGE**: Orlando et al., *Medical Image Analysis* 59, 101570 (2020)
- **Chákṣu**: Kumar et al., *Scientific Data* 10, 70 (2023)

## Environment
Python 3.11.9, PyTorch 2.14.1 (CUDA 12.6), timm 1.0.31; trained on one NVIDIA GeForce RTX 2050 (4 GB) with mixed precision.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Reproducing
1. Download the four datasets and set `PROJECT_DIR` at the top of `code/glaucoma_pipeline.py` and in the notebook's first cell.
2. Run the notebook cells in order. Test sets are evaluated only once, after all models are frozen, as described in the protocol.

## Disclaimer
The prototype application is a research tool and **not a medical device**.

## Citation
If you use this code, please cite the article (citation will be added on publication).
