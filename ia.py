import os
import random
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import models

# ---------- Réglages ----------
DATA_DIR = "garbage"
IMG = 96
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
SEED = 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device :", device)

# ---------- 1. Chargement ----------
classes = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
paths, labels = [], []
for idx, c in enumerate(classes):
    for f in os.listdir(os.path.join(DATA_DIR, c)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(DATA_DIR, c, f))
            labels.append(idx)
labels = np.array(labels)
print("Classes :", classes, "| images :", len(paths))

# ---------- 2. Exploration ----------
counts = Counter(labels.tolist())
print("\nImages par classe :")
for i, c in enumerate(classes):
    print(f"  {c:10s} {counts[i]:4d}  ({counts[i] / len(labels):.1%})")
print(f"Ratio plus grosse / plus petite classe : {max(counts.values()) / min(counts.values()):.1f}")

plt.figure(figsize=(9, 4))
plt.bar(classes, [counts[i] for i in range(len(classes))])
plt.xticks(rotation=45, ha="right")
plt.title("Nombre d'images par classe")
plt.tight_layout(); plt.savefig("explo_classes.png"); plt.close()

fig, axes = plt.subplots(len(classes), 5, figsize=(10, 2 * len(classes)))
for i, c in enumerate(classes):
    for j, p in enumerate(random.sample([p for p, l in zip(paths, labels) if l == i], 5)):
        axes[i, j].imshow(Image.open(p).convert("RGB"))
        axes[i, j].axis("off")
        if j == 0:
            axes[i, j].set_title(c, fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("explo_exemples.png"); plt.close()

# ---------- 3. Split stratifié (mêmes proportions de classes partout) ----------
idx = np.arange(len(paths))
tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, stratify=labels[tmp_idx], random_state=SEED)
print(f"\nTrain {len(tr_idx)} | Val {len(va_idx)} | Test {len(te_idx)}")

def load_images(indices):
    X = np.stack([np.array(Image.open(paths[i]).convert("RGB").resize((IMG, IMG))) for i in indices])
    return torch.from_numpy(X).permute(0, 3, 1, 2)   # uint8 (N,3,H,W)

print("Chargement des images...")
X_tr, X_va, X_te = load_images(tr_idx), load_images(va_idx), load_images(te_idx)
y_tr, y_va, y_te = (torch.tensor(labels[i], dtype=torch.long) for i in (tr_idx, va_idx, te_idx))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # stats ImageNet (utiles pour le transfer learning)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class Imgs(Dataset):
    def __init__(self, X, y, train=False):
        self.X, self.y, self.train = X, y, train
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.X[i].float() / 255
        if self.train and random.random() < 0.5:
            x = torch.flip(x, dims=[2])                     # flip horizontal (augmentation simple)
        return (x - MEAN) / STD, self.y[i]

train_loader = DataLoader(Imgs(X_tr, y_tr, train=True), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(Imgs(X_va, y_va), batch_size=BATCH_SIZE)
test_loader = DataLoader(Imgs(X_te, y_te), batch_size=BATCH_SIZE)

# ---------- 4. Les modèles ----------
def make_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * IMG * IMG, 256), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(128, len(classes)),
    )

def make_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16 x 48 x 48
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32 x 24 x 24
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 64 x 12 x 12
        nn.AdaptiveAvgPool2d(4),                                        # 64 x 4 x 4
        nn.Flatten(), nn.Dropout(DROPOUT),
        nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
        nn.Linear(128, len(classes)),
    )

def make_resnet():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)        # pré-entraîné sur ImageNet
    for p in m.parameters():
        p.requires_grad = False                                         # on gèle tout le backbone
    m.fc = nn.Linear(m.fc.in_features, len(classes))                    # seule la dernière couche s'entraîne
    return m

def make_resnet_finetune():
    m = make_resnet()
    for p in m.layer4.parameters():                                     # on dégèle le dernier bloc
        p.requires_grad = True
    return m

# ---------- 5. Entraînement / évaluation ----------
criterion = nn.CrossEntropyLoss()

# poids de classes calculés sur le TRAIN uniquement (inversement proportionnels à la taille des classes)
class_counts = np.bincount(y_tr.numpy(), minlength=len(classes))
class_weights = torch.tensor(len(y_tr) / (len(classes) * class_counts), dtype=torch.float32).to(device)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, n = 0.0, 0
    all_preds, all_true = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        n += x.size(0)
        all_preds.append(out.argmax(dim=1).cpu())
        all_true.append(y.cpu())
    preds, true = torch.cat(all_preds).numpy(), torch.cat(all_true).numpy()
    return total_loss / n, (preds == true).mean(), preds, true

def plot_confusion(cm, title, fname):
    plt.figure(figsize=(9, 8))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title(title)
    plt.tight_layout(); plt.savefig(fname); plt.close()

def make_optimizer(model, lr, backbone_lr=None):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if backbone_lr is None:
        return torch.optim.Adam(trainable, lr=lr, weight_decay=WEIGHT_DECAY)
    # fine-tuning : lr normal pour la tête (fc), lr plus petit pour le backbone dégelé
    head_ids = {id(p) for p in model.fc.parameters()}
    head = [p for p in trainable if id(p) in head_ids]
    body = [p for p in trainable if id(p) not in head_ids]
    return torch.optim.Adam(
        [{"params": head, "lr": lr}, {"params": body, "lr": backbone_lr}],
        weight_decay=WEIGHT_DECAY,
    )

results = {}

def run(name, model, epochs, lr, train_criterion=None, backbone_lr=None):
    train_crit = train_criterion or criterion      # l'évaluation garde toujours la loss normale
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n===== {name} ({n_params:,} paramètres entraînables) =====")
    optimizer = make_optimizer(model, lr, backbone_lr)
    writer = SummaryWriter(f"runs_dechets/{name}_{datetime.now():%H%M%S}")
    best_acc, best_state = -1, None

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = train_crit(model(x), y)
            loss.backward()
            optimizer.step()

        tl, ta, _, _ = evaluate(model, train_loader)
        vl, va, _, _ = evaluate(model, val_loader)
        writer.add_scalars("Loss", {"train": tl, "val": vl}, epoch)
        writer.add_scalars("Accuracy", {"train": ta, "val": va}, epoch)
        print(f"Epoch {epoch+1:02d} | train {tl:.3f}/{ta:.3f} | val {vl:.3f}/{va:.3f}")
        if va > best_acc:                                   # on garde les meilleurs poids selon la VAL
            best_acc = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_loss, test_acc, preds, true = evaluate(model, test_loader)   # test : une seule fois
    f1 = f1_score(true, preds, average="macro", zero_division=0)
    f1_classes = f1_score(true, preds, average=None, zero_division=0)
    print(f"\nTEST {name} | loss {test_loss:.3f} | acc {test_acc:.3f} | F1 macro {f1:.3f}")
    print(classification_report(true, preds, target_names=classes, digits=3, zero_division=0))
    plot_confusion(confusion_matrix(true, preds), f"Matrice de confusion - {name}", f"confusion_{name}.png")
    writer.add_scalar("Accuracy/test", test_acc, epochs)
    writer.close()
    results[name] = (n_params, test_acc, f1, f1_classes[classes.index("trash")])

# ---------- 6. Expériences (commente une ligne pour ne pas la relancer) ----------
#run("mlp", make_mlp(), epochs=10, lr=LR)
#run("cnn", make_cnn(), epochs=10, lr=LR)
#run("resnet18_transfer", make_resnet(), epochs=5, lr=LR)

#run("cnn_20ep", make_cnn(), epochs=20, lr=LR)
run("cnn_weighted", make_cnn(), epochs=10, lr=LR,
    train_criterion=nn.CrossEntropyLoss(weight=class_weights))
#run("resnet_finetune", make_resnet_finetune(), epochs=5, lr=LR, backbone_lr=1e-4)

# ---------- 7. Comparatif ----------
print("\n===== COMPARATIF =====")
header = f"{'modèle':20s} {'params':>12s} {'test acc':>9s} {'F1 macro':>9s} {'F1 trash':>9s}"
print(header)
lines = [header]
for name, (p, acc, f1, f1_trash) in results.items():
    line = f"{name:20s} {p:12,d} {acc:9.3f} {f1:9.3f} {f1_trash:9.3f}"
    print(line)
    lines.append(line)
with open("comparatif.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))