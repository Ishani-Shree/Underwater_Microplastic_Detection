import torch
import torch.nn as nn
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import random

DATASET_DIR = Path(r"C:\microplastic\dataset")
MODEL_PATH  = Path(r"C:\microplastic\models\best_model.pth")
CLASS_NAMES = ["alkyd", "bead", "cellophane", "degraded", "fiber"]
IMG_SIZE    = 224
DEVICE      = torch.device("cpu")

# Load model
model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, 5)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# Pick 10 random images from validation
val_images = list((DATASET_DIR / "valid" / "images").glob("*.jpg"))
random.shuffle(val_images)
samples = val_images[:10]

print("="*60)
print("  RANDOM VALIDATION SAMPLE CHECK")
print("="*60)
print(f"  {'Filename':<45} {'Actual':<12} {'Predicted':<12} {'Conf':>6}")
print("-"*60)

correct = 0
for img_path in samples:
    # Get actual class from filename prefix
    prefix = img_path.name[0].lower()
    prefix_map = {"a": 0, "b": 1, "c": 2, "d": 3, "f": 4}
    actual_id  = prefix_map.get(prefix, -1)
    actual     = CLASS_NAMES[actual_id] if actual_id >= 0 else "unknown"

    # Predict
    image  = Image.open(img_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        out   = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
        pred_id   = probs.argmax().item()
        confidence = probs[pred_id].item() * 100

    predicted = CLASS_NAMES[pred_id]
    match     = "✓" if pred_id == actual_id else "✗"
    if pred_id == actual_id:
        correct += 1

    short_name = img_path.name[:42] + "..." if len(img_path.name) > 42 else img_path.name
    print(f"  {match} {short_name:<44} {actual:<12} {predicted:<12} {confidence:5.1f}%")

print("-"*60)
print(f"  Score: {correct}/10 correct")
print("="*60)

# Show confidence breakdown on one image
print("\n  Confidence breakdown for last image:")
print(f"  File: {samples[-1].name}")
image  = Image.open(samples[-1]).convert("RGB")
tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    out   = model(tensor)
    probs = torch.softmax(out, dim=1)[0]
for i, (name, prob) in enumerate(zip(CLASS_NAMES, probs)):
    bar = "█" * int(prob.item() * 30)
    print(f"  [{i}] {name:<12} {prob.item()*100:5.1f}%  {bar}")