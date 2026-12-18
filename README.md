# Multi-Label Land-Cover Classification on BigEarthNet RGB 5K

EE708: Fundamentals of Data Science and Machine Intelligence, **Group 2 (Project 4)**, IIT Kanpur.

Authors: Amoort Jain, Devkinandan Sharma, Nikhil Mishra, Esha Singh, Tanuj Joshi

Given a 120x120 RGB Sentinel-2 patch, predict which of **19 land-cover classes** are present. Each class gets an independent sigmoid output (multi-label, about 3.35 labels per image).

## Results (test set)

Final model: ImageNet-pretrained **EfficientNet-B0** (4.03 M parameters), native 120x120 input.

| Metric | Threshold 0.5 | Tuned per-class |
|---|---|---|
| Macro F1 / Micro F1 | 0.604 / 0.654 | 0.609 / 0.652 |
| Weighted F1 | 0.659 | 0.661 |
| Macro precision / recall | 0.572 / 0.652 | 0.578 / 0.667 |
| Hamming loss | 0.139 | 0.142 |
| Subset accuracy | 0.176 | 0.174 |
| Macro mAP / ROC-AUC | 0.656 / 0.887 | 0.656 / 0.887 |

### Model comparison (threshold 0.5)

| Model | Params | Val F1 | Test F1 | Test mAP |
|---|---|---|---|---|
| Custom CNN (scratch) | 0.39 M | 0.527 | 0.491 | 0.504 |
| ResNet18 (scratch) | 11.19 M | 0.545 | 0.496 | 0.506 |
| ResNet18 (pretrained) | 11.19 M | 0.615 | 0.577 | 0.622 |
| ResNet18, no augmentation | 11.19 M | 0.507 | 0.519 | 0.580 |
| ResNet18, no positive weights | 11.19 M | 0.522 | 0.475 | 0.601 |
| ResNet18, 224x224 input | 11.19 M | 0.641 | 0.622 | 0.663 |
| MobileNetV3-Small (pretrained) | 1.54 M | 0.616 | 0.583 | 0.623 |
| **EfficientNet-B0 (pretrained)** | 4.03 M | 0.638 | 0.604 | 0.656 |

Main findings: pretraining gives the biggest gain (+0.081 Macro F1 over scratch), then augmentation (+0.058). Rare classes are hardest (Spearman rho = 0.69 between class frequency and F1). See the report for details.

## Repository layout

```
.
├── evaluate.py                  # evaluation script (loads model, prints metrics)
├── notebooks/
│   └── PROJECT_4_Group_2_CODE.ipynb   # full pipeline: EDA, training, ablations (Colab)
├── models/
│   └── final_model.pth          # trained EfficientNet-B0 checkpoint
├── docs/
│   ├── PROJECT_4_Group_2_Report_IEEE.pdf
│   └── EE708_Project_Presentation_Group2.pptx
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

## Dataset

The BigEarthNet RGB 5K subset (4,000 train / 500 val / 500 test PNGs plus `labels.csv`) is derived from BigEarthNet v2 / reBEN and is **not included** in this repo. Place the extracted `BigEarthNet_RGB_5K` folder (it contains `labels.csv`) anywhere and pass its path to the script.

## Evaluate the trained model

```bash
python evaluate.py --data_dir /path/to/BigEarthNet_RGB_5K --model_path models/final_model.pth --split test
```

This prints the model summary, metrics at threshold 0.5, metrics with validation-tuned per-class thresholds, and a class-wise report.

## Re-train / reproduce

Open `notebooks/PROJECT_4_Group_2_CODE.ipynb` in Google Colab, upload the dataset zip to the Colab Files section, and run all cells. Training protocol: BCE with per-class positive weights, AdamW, batch size 32, 20 epochs with cosine LR decay, seed 42.

## References

1. Sumbul et al., "BigEarthNet: A large-scale benchmark archive for remote sensing image understanding," IGARSS 2019.
2. Clasen et al., "reBEN: Refined BigEarthNet dataset for remote sensing image analysis," arXiv:2407.03653, 2024.
3. Tan and Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," ICML 2019.
