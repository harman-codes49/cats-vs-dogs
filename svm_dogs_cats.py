import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE = 64          # resize every image to IMG_SIZE × IMG_SIZE
MAX_PER_CLASS = 1000   # cap samples per class to keep training fast
RANDOM_STATE = 42

# Dataset already on disk (PetImages layout: Cat/ and Dog/ sub-folders)
DATA_ROOT = os.path.expanduser(
    "~/.local/share/Trash/files/kagglecatsanddogs_5340/PetImages"
)
print("Dataset path:", DATA_ROOT)

# ── 2. Load & pre-process images ─────────────────────────────────────────────
def load_images_from_dir(root, img_size, max_per_class):
    """Load images from PetImages/{Cat,Dog} folder layout."""
    images, labels = [], []
    class_map = {"Cat": 0, "Dog": 1}

    for class_name, label in class_map.items():
        class_dir = os.path.join(root, class_name)
        files = sorted(f for f in os.listdir(class_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        count = 0
        for fname in tqdm(files, desc=f"Loading {class_name}", leave=False):
            if count >= max_per_class:
                break
            img = cv2.imread(os.path.join(class_dir, fname))
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img.flatten().astype(np.float32) / 255.0)
            labels.append(label)
            count += 1
        print(f"Loaded {count} {class_name} images")

    return np.array(images), np.array(labels)


X, y = load_images_from_dir(DATA_ROOT, IMG_SIZE, MAX_PER_CLASS)
print(f"Feature matrix: {X.shape}  |  Labels: {y.shape}")

# ── 3. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ── 4. Feature scaling ───────────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 5. Train SVM ─────────────────────────────────────────────────────────────
print("\nTraining SVM (RBF kernel) …")
svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE, verbose=True)
svm.fit(X_train, y_train)
print("Training complete.")

# ── 5b. Save model & scaler ───────────────────────────────────────────────────
import joblib
MODEL_DIR = "/home/arjun3@oll.co.in/Documents/svm dogs and cats"
joblib.dump(svm,    os.path.join(MODEL_DIR, "svm_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("Model saved → svm_model.pkl  |  scaler.pkl")

# ── 6. Evaluate ──────────────────────────────────────────────────────────────
y_pred = svm.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {acc:.4f} ({acc*100:.2f}%)")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

# ── 7. Confusion matrix plot ─────────────────────────────────────────────────
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cat", "Dog"])

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"SVM Confusion Matrix  (acc = {acc*100:.2f}%)")
plt.tight_layout()
out_path = "/home/arjun3@oll.co.in/Documents/svm dogs and cats/confusion_matrix.png"
plt.savefig(out_path, dpi=150)
print(f"\nConfusion matrix saved → {out_path}")
plt.show()

# ── 8. Sample predictions grid ───────────────────────────────────────────────
# Re-load raw (unscaled) test images for display
X_raw, y_raw = load_images_from_dir(DATA_ROOT, IMG_SIZE, MAX_PER_CLASS)
_, X_test_raw, _, y_test_raw = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=RANDOM_STATE, stratify=y_raw
)

n_show = 16
indices = np.random.default_rng(RANDOM_STATE).choice(len(X_test_raw), n_show, replace=False)
label_map = {0: "Cat", 1: "Dog"}

fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for ax, idx in zip(axes.flat, indices):
    img     = X_test_raw[idx].reshape(IMG_SIZE, IMG_SIZE, 3)
    true_l  = label_map[y_test_raw[idx]]
    pred_l  = label_map[y_pred[idx]]
    color   = "green" if true_l == pred_l else "red"
    ax.imshow(img)
    ax.set_title(f"True:{true_l}\nPred:{pred_l}", color=color, fontsize=9)
    ax.axis("off")

plt.suptitle("Sample Predictions  (green=correct, red=wrong)", fontsize=13)
plt.tight_layout()
grid_path = "/home/arjun3@oll.co.in/Documents/svm dogs and cats/sample_predictions.png"
plt.savefig(grid_path, dpi=150)
print(f"Sample predictions saved → {grid_path}")
plt.show()
