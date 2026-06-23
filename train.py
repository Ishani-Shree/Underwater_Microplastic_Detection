import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import time

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_DIR     = Path(r"C:\microplastic\dataset")
MODEL_DIR       = Path(r"C:\microplastic\models")
RESULTS_DIR     = Path(r"C:\microplastic\results")
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES     = ["alkyd", "bead", "cellophane", "degraded", "fiber"]
NUM_CLASSES     = 5
BATCH_SIZE      = 16
EPOCHS          = 60
LR              = 3e-4
IMG_SIZE        = 260          # EfficientNet-B2 native resolution
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────

print("="*55)
print("  UNDERWATER MICROPLASTIC DETECTION — TRAINING")
print("="*55)
print(f"  Device     : {DEVICE}")
print(f"  Classes    : {CLASS_NAMES}")
print(f"  Epochs     : {EPOCHS}")
print(f"  Batch size : {BATCH_SIZE}")
print(f"  Model      : EfficientNet-B2")
print("="*55)


# ── DATASET ──────────────────────────────────────────────────────────────────
class MicroplasticDataset(Dataset):
    def __init__(self, split, transform=None):
        self.transform = transform
        self.samples   = []

        img_dir = DATASET_DIR / split / "images"
        lbl_dir = DATASET_DIR / split / "labels"

        if not img_dir.exists():
            raise FileNotFoundError(f"Folder not found: {img_dir}")

        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue
            try:
                # Supports both plain "0" and YOLO "0 cx cy w h" label format
                first_line = lbl_path.read_text().strip().split('\n')[0]
                label = int(first_line.split()[0])
            except (ValueError, IndexError):
                continue
            if 0 <= label < NUM_CLASSES:
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── TRANSFORMS ───────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ── DATALOADERS ──────────────────────────────────────────────────────────────
print("\n  Loading dataset...")
train_ds     = MicroplasticDataset("train", train_transform)
val_ds       = MicroplasticDataset("valid", val_transform)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)
val_loader   = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"  Train samples : {len(train_ds)}")
print(f"  Val samples   : {len(val_ds)}")

print("\n  Class distribution (train):")
counts = [0] * NUM_CLASSES
for _, lbl in train_ds.samples:
    counts[lbl] += 1
for i, (name, cnt) in enumerate(zip(CLASS_NAMES, counts)):
    bar = "█" * (cnt // 5)
    print(f"    [{i}] {name:12} {cnt:4}  {bar}")


# ── MODEL ────────────────────────────────────────────────────────────────────
print("\n  Loading EfficientNet-B2 (pretrained on ImageNet)...")
model = models.efficientnet_b2(weights="IMAGENET1K_V1")

in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, NUM_CLASSES)
)
model = model.to(DEVICE)
print("  Model ready!")
total_params = sum(p.numel() for p in model.parameters())
print(f"  Total parameters: {total_params:,}")


# ── TRAINING SETUP ───────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-6
)

history = {
    "train_loss": [], "train_acc": [],
    "val_loss":   [], "val_acc":   []
}

best_val_acc    = 0.0
best_model_path = MODEL_DIR / "best_model.pth"


# ── TRAINING LOOP ────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  EPOCH RESULTS")
print("="*55)

for epoch in range(1, EPOCHS + 1):
    start = time.time()

    # ── Train phase ──
    model.train()
    train_loss    = 0.0
    train_correct = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item() * images.size(0)
        preds          = outputs.argmax(dim=1)
        train_correct += (preds == labels).sum().item()

    scheduler.step()

    # ── Validation phase ──
    model.eval()
    val_loss    = 0.0
    val_correct = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            val_loss    += loss.item() * images.size(0)
            preds        = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()

    # ── Compute metrics ──
    t_loss  = train_loss / len(train_ds)
    t_acc   = train_correct / len(train_ds) * 100
    v_loss  = val_loss / len(val_ds)
    v_acc   = val_correct / len(val_ds) * 100
    elapsed = time.time() - start

    history["train_loss"].append(t_loss)
    history["train_acc"].append(t_acc)
    history["val_loss"].append(v_loss)
    history["val_acc"].append(v_acc)

    # ── Save best model ──
    if v_acc > best_val_acc:
        best_val_acc = v_acc
        torch.save(model.state_dict(), best_model_path)
        tag = " ★ BEST"
    else:
        tag = ""

    cur_lr = scheduler.get_last_lr()[0]
    print(
        f"  Epoch {epoch:02d}/{EPOCHS} | "
        f"Train {t_acc:5.1f}% loss {t_loss:.3f} | "
        f"Val {v_acc:5.1f}% loss {v_loss:.3f} | "
        f"LR {cur_lr:.2e} | {elapsed:.0f}s{tag}"
    )


# ── SAVE PLOTS ───────────────────────────────────────────────────────────────
print("\n  Saving training curves...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["train_acc"],  label="Train", color="#1D9E75", linewidth=2)
ax1.plot(history["val_acc"],    label="Val",   color="#D85A30", linewidth=2)
ax1.set_title("Accuracy over epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy (%)")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(history["train_loss"], label="Train", color="#1D9E75", linewidth=2)
ax2.plot(history["val_loss"],   label="Val",   color="#D85A30", linewidth=2)
ax2.set_title("Loss over epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "training_curves.png", dpi=150)
plt.close()
print(f"  Saved → {RESULTS_DIR / 'training_curves.png'}")


# ── CONFUSION MATRIX ─────────────────────────────────────────────────────────
print("  Saving confusion matrix...")

model.load_state_dict(
    torch.load(best_model_path, map_location=DEVICE)
)
model.eval()

all_preds  = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images  = images.to(DEVICE)
        outputs = model(images)
        preds   = outputs.argmax(dim=1).cpu()
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=ax
)
ax.set_title("Confusion Matrix — Validation Set")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
plt.close()
print(f"  Saved → {RESULTS_DIR / 'confusion_matrix.png'}")


# ── FINAL REPORT ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  TRAINING COMPLETE!")
print("="*55)
print(f"  Best val accuracy : {best_val_acc:.1f}%")
print(f"  Model saved to    : {best_model_path}")
print(f"  Plots saved to    : {RESULTS_DIR}")
print("\n  Per-class report:")
print(classification_report(
    all_labels, all_preds,
    target_names=CLASS_NAMES,
    digits=3
))