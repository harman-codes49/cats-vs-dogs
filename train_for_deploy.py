"""
Train SVM with HOG features → small model suitable for git commit.
Run once locally: python train_for_deploy.py
Saves: model.pkl (~5-10 MB, safe for GitHub)
"""
import os
import cv2
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skimage.feature import hog
from tqdm import tqdm

IMG_SIZE      = 64
MAX_PER_CLASS = 1000
RANDOM_STATE  = 42
DATA_ROOT     = os.path.expanduser(
    "~/.local/share/Trash/files/kagglecatsanddogs_5340/PetImages"
)
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "model.pkl")


def extract_hog(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return features


def load_dataset(root, img_size, max_per_class):
    X, y = [], []
    for label, class_name in enumerate(["Cat", "Dog"]):
        class_dir = os.path.join(root, class_name)
        files = sorted(f for f in os.listdir(class_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        count = 0
        for fname in tqdm(files, desc=class_name, leave=False):
            if count >= max_per_class:
                break
            img = cv2.imread(os.path.join(class_dir, fname))
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(extract_hog(img))
            y.append(label)
            count += 1
        print(f"  {class_name}: {count} images")
    return np.array(X, dtype=np.float32), np.array(y)


print("Loading dataset …")
X, y = load_dataset(DATA_ROOT, IMG_SIZE, MAX_PER_CLASS)
print(f"Feature shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("Training SVM (RBF kernel) …")
svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True,
          random_state=RANDOM_STATE, verbose=True)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

bundle = {"svm": svm, "scaler": scaler, "img_size": IMG_SIZE, "accuracy": acc}
joblib.dump(bundle, MODEL_PATH)
size_mb = os.path.getsize(MODEL_PATH) / 1e6
print(f"Saved → model.pkl  ({size_mb:.1f} MB)")
