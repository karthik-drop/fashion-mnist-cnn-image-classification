"""
Image Classification on Fashion-MNIST using a Convolutional Neural Network (PyTorch)
22DS52E1OJ - Live Project

Pipeline: load data -> explore -> preprocess/augment -> build CNN -> train -> evaluate -> predict
Run:  python fashion_mnist_classifier.py
Cells are marked with '# %%' so the file also works as a notebook in VS Code / Jupytext.
"""
# %% 1. Imports and setup
import os, time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch {torch.__version__} | device: {device}")

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
EPOCHS, BATCH, LR = 12, 128, 1e-3

# %% 2. Load dataset (downloaded automatically, public dataset)
MEAN, STD = 0.2860, 0.3530
train_tf = transforms.Compose([transforms.RandomHorizontalFlip(),
                               transforms.RandomRotation(8),
                               transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
root = os.path.join(os.path.dirname(OUT), "data")
full_train = datasets.FashionMNIST(root, train=True, download=True, transform=train_tf)
full_train_eval = datasets.FashionMNIST(root, train=True, download=True, transform=test_tf)
test_set = datasets.FashionMNIST(root, train=False, download=True, transform=test_tf)
n_val = 6000
g = torch.Generator().manual_seed(SEED)
train_idx, val_idx = random_split(range(len(full_train)), [len(full_train) - n_val, n_val], generator=g)
train_set = torch.utils.data.Subset(full_train, train_idx.indices)
val_set = torch.utils.data.Subset(full_train_eval, val_idx.indices)
print(f"Train: {len(train_set)} | Validation: {len(val_set)} | Test: {len(test_set)}")
print(f"Image shape: {tuple(test_set[0][0].shape)} | Classes: {len(CLASSES)}")

train_loader = DataLoader(train_set, BATCH, shuffle=True)
val_loader = DataLoader(val_set, 512)
test_loader = DataLoader(test_set, 512)

# %% 3. Explore data: sample images and class balance
raw = datasets.FashionMNIST(root, train=True, download=False)
fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
for c in range(10):
    idxs = (raw.targets == c).nonzero().flatten()[:2]
    for r, i in enumerate(idxs):
        axes[r, c].imshow(raw.data[i], cmap="gray"); axes[r, c].axis("off")
        if r == 0: axes[r, c].set_title(CLASSES[c], fontsize=9)
plt.suptitle("Sample images from each class (Fashion-MNIST)"); plt.tight_layout()
plt.savefig(f"{OUT}/01_samples.png", dpi=130); plt.close()
counts = np.bincount(raw.targets.numpy())
print("Training images per class:", dict(zip(CLASSES, counts.tolist())))

# %% 4. Model: CNN
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Dropout(0.25))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(),
                                        nn.Dropout(0.4), nn.Linear(256, 10))
    def forward(self, x):
        return self.classifier(self.features(x))

model = CNN().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(model)
print(f"Trainable parameters: {n_params:,}")

# %% 5. Train
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=EPOCHS,
                                                steps_per_epoch=len(train_loader))

def run_epoch(loader, train=False):
    model.train(train)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x); loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
            loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); total += len(y)
    return loss_sum / total, correct / total

hist = {"tl": [], "ta": [], "vl": [], "va": []}
best_va, t0 = 0, time.time()
print(f"\nTraining for {EPOCHS} epochs (batch {BATCH}, Adam, OneCycleLR)")
for ep in range(1, EPOCHS + 1):
    tl, ta = run_epoch(train_loader, True)
    vl, va = run_epoch(val_loader)
    for k, v in zip(["tl", "ta", "vl", "va"], [tl, ta, vl, va]): hist[k].append(v)
    if va > best_va:
        best_va = va; torch.save(model.state_dict(), f"{OUT}/best_model.pt")
    print(f"Epoch {ep:2d}/{EPOCHS} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}"
          f"{'  *best*' if va == best_va else ''}")
print(f"Training time: {time.time() - t0:.0f}s | best val acc: {best_va:.4f}")

ep_range = range(1, EPOCHS + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep_range, hist["tl"], "o-", label="Train"); ax[0].plot(ep_range, hist["vl"], "s-", label="Validation")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ep_range, hist["ta"], "o-", label="Train"); ax[1].plot(ep_range, hist["va"], "s-", label="Validation")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/02_training_curves.png", dpi=130); plt.close()

# %% 6. Evaluate on the test set
model.load_state_dict(torch.load(f"{OUT}/best_model.pt", map_location=device))
model.eval()
preds, labels, probs = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        p = F.softmax(model(x.to(device)), 1).cpu()
        probs.append(p); preds.append(p.argmax(1)); labels.append(y)
preds, labels, probs = torch.cat(preds).numpy(), torch.cat(labels).numpy(), torch.cat(probs).numpy()
acc = accuracy_score(labels, preds)
print(f"\nTEST ACCURACY: {acc:.4f} ({(preds == labels).sum()}/{len(labels)} correct)\n")
report = classification_report(labels, preds, target_names=CLASSES, digits=3)
print(report)
open(f"{OUT}/classification_report.txt", "w").write(f"Test accuracy: {acc:.4f}\n\n{report}")

cm = confusion_matrix(labels, preds)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix (test accuracy {acc:.2%})")
plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(f"{OUT}/03_confusion_matrix.png", dpi=130); plt.close()

pc = cm.diagonal() / cm.sum(1)
order = np.argsort(pc)
print("Hardest classes:", [(CLASSES[i], round(float(pc[i]), 3)) for i in order[:3]])
mis = [(CLASSES[a], CLASSES[b], int(cm[a, b])) for a in range(10) for b in range(10) if a != b]
print("Most common confusions:", sorted(mis, key=lambda t: -t[2])[:3])

# %% 7. Prediction on sample test images
raw_test = datasets.FashionMNIST(root, train=False, download=False)
rng = np.random.RandomState(7)
sel = rng.choice(len(raw_test), 15, replace=False)
fig, axes = plt.subplots(3, 5, figsize=(11, 7.5))
print("\nSample predictions:")
for ax, i in zip(axes.flat, sel):
    ok = preds[i] == labels[i]
    ax.imshow(raw_test.data[i], cmap="gray"); ax.axis("off")
    ax.set_title(f"Pred: {CLASSES[preds[i]]} ({probs[i].max():.0%})\nTrue: {CLASSES[labels[i]]}",
                 color="green" if ok else "red", fontsize=9)
    print(f"  image #{i:5d}  predicted: {CLASSES[preds[i]]:12s} conf {probs[i].max():.1%} | actual: {CLASSES[labels[i]]:12s} {'OK' if ok else 'WRONG'}")
plt.suptitle("Predictions (green = correct, red = wrong)"); plt.tight_layout()
plt.savefig(f"{OUT}/04_predictions.png", dpi=130); plt.close()

wrong = np.where(preds != labels)[0][:10]
fig, axes = plt.subplots(2, 5, figsize=(11, 5.2))
for ax, i in zip(axes.flat, wrong):
    ax.imshow(raw_test.data[i], cmap="gray"); ax.axis("off")
    ax.set_title(f"Pred: {CLASSES[preds[i]]}\nTrue: {CLASSES[labels[i]]}", color="red", fontsize=9)
plt.suptitle("Misclassified examples"); plt.tight_layout()
plt.savefig(f"{OUT}/05_misclassified.png", dpi=130); plt.close()

import json
json.dump({"test_acc": float(acc), "best_val_acc": float(best_va), "params": n_params,
           "epochs": EPOCHS, "hist": hist, "per_class_acc": {CLASSES[i]: float(pc[i]) for i in range(10)}},
          open(f"{OUT}/metrics.json", "w"), indent=2)
print("\nDone. Outputs saved in", OUT)
