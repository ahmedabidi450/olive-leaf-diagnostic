"""Transfert d'apprentissage MobileNetV2 (backbone gelé), 3 époques, CPU.

Lit data/splits.json, entraîne sur train, suit val à chaque époque,
puis évalue UNE fois sur test. Sauvegarde le modèle dans model.pt.
"""
import json
import os
from pathlib import Path

# Poids pré-entraînés téléchargés sur D: (pas dans le cache par défaut sur C:)
os.environ.setdefault("TORCH_HOME", str(Path(__file__).parent / ".torch"))

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

EPOCHS = 3
BATCH = 32
torch.manual_seed(42)

# Normalisation ImageNet : celle avec laquelle MobileNetV2 a été pré-entraîné
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), NORM,
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), NORM,
])


class LeafDataset(Dataset):
    def __init__(self, items, classes, tf):
        self.items, self.tf = items, tf
        self.idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, c = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), self.idx[c]


def build_model(n_classes, pretrained=True):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False  # backbone gelé
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)  # nouvelle tête
    return model


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    data = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    classes = data["classes"]
    loaders = {
        s: DataLoader(LeafDataset(data[s], classes, TRAIN_TF if s == "train" else EVAL_TF),
                      batch_size=BATCH, shuffle=(s == "train"), num_workers=2)
        for s in ("train", "val", "test")
    }

    model = build_model(len(classes))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], loss_fn, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], loss_fn)
        print(f"Époque {epoch}/{EPOCHS} | train perte={tr_loss:.4f} préc={tr_acc:.4f}"
              f" | val perte={va_loss:.4f} préc={va_acc:.4f}", flush=True)

    _, test_acc = run_epoch(model, loaders["test"], loss_fn)
    print(f"PRÉCISION TEST : {test_acc:.4f} ({len(data['test'])} images)")

    torch.save({"state_dict": model.state_dict(), "classes": classes}, "model.pt")
    Path("results").mkdir(exist_ok=True)
    Path("results/test_accuracy.txt").write_text(
        f"{test_acc:.4f} sur {len(data['test'])} images de test\n", encoding="utf-8")


if __name__ == "__main__":
    main()
