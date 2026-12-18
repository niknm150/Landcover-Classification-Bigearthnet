"""
EE708 evaluation script (Project 4: multi-label land-cover classification, BigEarthNet RGB 5K).

Usage:
    python evaluate.py --data_dir /path/to/BigEarthNet_RGB_5K --model_path final_model.pth [--split test]

It (1) loads the trained model and prints its summary, (2) reads labels.csv + images from the
given dataset path, (3) computes and prints the multi-label metrics.
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from sklearn.metrics import (f1_score, precision_score, recall_score, hamming_loss,
                             accuracy_score, average_precision_score, roc_auc_score,
                             classification_report)

LABEL_COLUMNS = [
    "urban_fabric", "industrial_commercial", "arable_land", "permanent_crops", "pastures",
    "complex_cultivation", "agriculture_with_natural_vegetation", "agroforestry",
    "broad_leaved_forest", "coniferous_forest", "mixed_forest",
    "natural_grassland_sparse_vegetation", "moors_heathland_sclerophyllous",
    "transitional_woodland_shrub", "beaches_dunes_sands", "inland_wetlands",
    "coastal_wetlands", "inland_waters", "marine_waters",
]
CLASS_NAMES = [
    "Urban fabric", "Industrial or commercial units", "Arable land", "Permanent crops",
    "Pastures", "Complex cultivation patterns", "Agriculture with natural vegetation",
    "Agro-forestry areas", "Broad-leaved forest", "Coniferous forest", "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation", "Transitional woodland, shrub",
    "Beaches, dunes, sands", "Inland wetlands", "Coastal wetlands", "Inland waters",
    "Marine waters",
]
N = 19
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class CustomCNN(nn.Module):
    """Small 4-block CNN trained from scratch (baseline)."""

    def __init__(self, num_classes=N):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, pretrained=False, num_classes=N):
    """Builds one of the supported architectures with a 19-output head."""
    if arch == "custom_cnn":
        return CustomCNN(num_classes)
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError("Unknown architecture: " + str(arch))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_split(data_dir, split, size=120):
    """Returns (image names, uint8 tensor [N,3,size,size], float32 label matrix [N,19])."""
    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    df["split"] = df["split"].astype(str).str.lower().str.strip()
    df[LABEL_COLUMNS] = df[LABEL_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0, 1)
    sub = df[df["split"] == split]
    names, imgs, labels = [], [], []
    for _, row in sub.iterrows():
        rel = str(row["image"]).strip()
        path = os.path.join(data_dir, rel)
        if not os.path.exists(path):
            path = os.path.join(data_dir, split, os.path.basename(rel))
        if not os.path.exists(path):
            continue
        im = Image.open(path).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        imgs.append(np.asarray(im, dtype=np.uint8))
        names.append(rel)
        labels.append(row[LABEL_COLUMNS].values.astype(np.float32))
    if not imgs:
        raise ValueError("No labelled images found for split: " + split)
    X = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
    return names, X, np.stack(labels).astype(np.float32)


def preprocess(x_uint8, img_size):
    """uint8 batch [B,3,H,W] (already on device) -> normalised float batch, resized if needed."""
    x = x_uint8.float() / 255.0
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict_logits(model, X, img_size, device, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = preprocess(X[i:i + batch_size].to(device), img_size)
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def compute_metrics(y_true, y_prob, thr=0.5):
    """thr can be a scalar or a length-19 array of per-class thresholds."""
    y_pred = (y_prob >= np.asarray(thr)).astype(int)
    m = {
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Micro F1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Hamming Loss": hamming_loss(y_true, y_pred),
        "Subset Accuracy": accuracy_score(y_true, y_pred),
    }
    try:
        m["Macro mAP"] = average_precision_score(y_true, y_prob, average="macro")
    except ValueError:
        m["Macro mAP"] = float("nan")
    try:
        m["Macro ROC-AUC"] = roc_auc_score(y_true, y_prob, average="macro")
    except ValueError:
        m["Macro ROC-AUC"] = float("nan")
    return m


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained land-cover model")
    parser.add_argument("--data_dir", required=True, help="Path to extracted BigEarthNet_RGB_5K folder (contains labels.csv)")
    parser.add_argument("--model_path", required=True, help="Path to final_model.pth")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.model_path, map_location=device)

    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    img_size = int(ckpt["image_size"])
    thresholds = np.array(ckpt.get("thresholds", [0.5] * N), dtype=np.float32)

    print("\n================ MODEL SUMMARY ================")
    print("Model name       :", ckpt["model_name"])
    print("Architecture     :", ckpt["arch"])
    print("Input shape      : 3 x %d x %d" % (img_size, img_size))
    print("Output classes   :", N, "(sigmoid, multi-label)")
    print("Trainable params : {:,}".format(count_params(model)))
    print(model)
    try:
        from torchinfo import summary
        summary(model, input_size=(1, 3, img_size, img_size), verbose=1)
    except Exception:
        pass

    print("\nLoading '%s' split from %s ..." % (args.split, args.data_dir))
    names, X, Y = load_split(args.data_dir, args.split)
    print("Evaluated images:", len(names))

    prob = 1.0 / (1.0 + np.exp(-predict_logits(model, X, img_size, device, args.batch_size)))

    print("\n================ METRICS (threshold 0.5) ================")
    for k, v in compute_metrics(Y, prob, 0.5).items():
        print("%-18s %.4f" % (k, v))

    print("\n================ METRICS (validation-tuned per-class thresholds) ================")
    for k, v in compute_metrics(Y, prob, thresholds).items():
        print("%-18s %.4f" % (k, v))

    print("\n================ CLASS-WISE REPORT (tuned thresholds) ================")
    print(classification_report(Y, (prob >= thresholds).astype(int), target_names=CLASS_NAMES, zero_division=0))


if __name__ == "__main__":
    main()
