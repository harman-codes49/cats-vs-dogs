import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, font as tkfont
import cv2
import numpy as np
import joblib
from PIL import Image, ImageTk, ImageDraw, ImageFont

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = "/home/arjun3@oll.co.in/Documents/svm dogs and cats"
MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
SCALER_PATH= os.path.join(BASE_DIR, "scaler.pkl")
DATA_ROOT  = os.path.expanduser(
    "~/.local/share/Trash/files/kagglecatsanddogs_5340/PetImages"
)
IMG_SIZE   = 64

# ── Color palette ────────────────────────────────────────────────────────────
BG       = "#1e1e2e"
PANEL    = "#2a2a3e"
ACCENT   = "#7c6af7"
SUCCESS  = "#50fa7b"
DANGER   = "#ff5555"
TEXT     = "#cdd6f4"
SUBTEXT  = "#6c7086"
BORDER   = "#45475a"

# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.flatten().astype(np.float32) / 255.0


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


# ─────────────────────────────────────────────────────────────────────────────
class SVMApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SVM  ·  Dogs vs Cats  Classifier")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._svm    = None
        self._scaler = None
        self._img_path = None
        self._photo    = None   # keep reference

        self._build_ui()
        self._try_load_model()

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        pad = {"padx": 16, "pady": 10}

        # ── Title bar ──────────────────────────────────────────────────────────
        title_frame = tk.Frame(self, bg=PANEL)
        title_frame.pack(fill="x")
        tk.Label(
            title_frame, text="  Dogs vs Cats  —  SVM Classifier",
            bg=PANEL, fg=TEXT,
            font=("Helvetica", 14, "bold"), anchor="w", pady=12, padx=16
        ).pack(side="left")

        self._status_dot = tk.Label(title_frame, text="●", bg=PANEL, fg=SUBTEXT,
                                    font=("Helvetica", 12))
        self._status_dot.pack(side="right", padx=16)
        self._status_lbl = tk.Label(title_frame, text="Loading model…",
                                    bg=PANEL, fg=SUBTEXT, font=("Helvetica", 10))
        self._status_lbl.pack(side="right")

        # ── Main body ──────────────────────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=16)

        # Left: image preview
        left = tk.Frame(body, bg=PANEL, bd=0, relief="flat",
                        highlightthickness=1, highlightbackground=BORDER)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self._canvas = tk.Canvas(left, width=320, height=320,
                                 bg=PANEL, highlightthickness=0)
        self._canvas.pack(padx=16, pady=16)
        self._draw_placeholder()

        btn_frame = tk.Frame(left, bg=PANEL)
        btn_frame.pack(pady=(0, 16))

        self._open_btn = tk.Button(
            btn_frame, text="Browse Image", command=self._browse,
            bg=ACCENT, fg="white", font=("Helvetica", 11, "bold"),
            relief="flat", padx=20, pady=8, cursor="hand2",
            activebackground="#6a58e5", activeforeground="white"
        )
        self._open_btn.pack(side="left", padx=4)

        self._clear_btn = tk.Button(
            btn_frame, text="Clear", command=self._clear,
            bg=PANEL, fg=SUBTEXT, font=("Helvetica", 11),
            relief="flat", padx=14, pady=8, cursor="hand2",
            highlightthickness=1, highlightbackground=BORDER,
            activebackground=BORDER, activeforeground=TEXT
        )
        self._clear_btn.pack(side="left", padx=4)

        # Right: result panel
        right = tk.Frame(body, bg=PANEL, bd=0,
                         highlightthickness=1, highlightbackground=BORDER,
                         width=280)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="Prediction", bg=PANEL, fg=SUBTEXT,
                 font=("Helvetica", 10, "bold"), anchor="w"
                 ).pack(fill="x", padx=18, pady=(18, 0))

        # Big emoji label
        self._emoji_lbl = tk.Label(right, text="?", bg=PANEL, fg=TEXT,
                                   font=("Helvetica", 72))
        self._emoji_lbl.pack(pady=(10, 0))

        # Class name
        self._class_lbl = tk.Label(right, text="—", bg=PANEL, fg=TEXT,
                                   font=("Helvetica", 22, "bold"))
        self._class_lbl.pack()

        # Confidence bar
        bar_outer = tk.Frame(right, bg=BORDER, height=10, width=220)
        bar_outer.pack(pady=(16, 4))
        bar_outer.pack_propagate(False)
        self._bar_inner = tk.Frame(bar_outer, bg=SUBTEXT, height=10, width=0)
        self._bar_inner.place(x=0, y=0, height=10, width=0)

        self._conf_lbl = tk.Label(right, text="", bg=PANEL, fg=SUBTEXT,
                                  font=("Helvetica", 10))
        self._conf_lbl.pack()

        # Divider
        tk.Frame(right, bg=BORDER, height=1).pack(fill="x", padx=18, pady=16)

        # Detail rows
        self._detail_frame = tk.Frame(right, bg=PANEL)
        self._detail_frame.pack(fill="x", padx=18)

        self._classify_btn = tk.Button(
            right, text="Classify", command=self._classify,
            bg=ACCENT, fg="white", font=("Helvetica", 12, "bold"),
            relief="flat", padx=24, pady=10, cursor="hand2",
            state="disabled",
            activebackground="#6a58e5", activeforeground="white"
        )
        self._classify_btn.pack(pady=20)

        # ── Training panel ────────────────────────────────────────────────────
        self._train_frame = tk.Frame(self, bg=PANEL,
                                     highlightthickness=1,
                                     highlightbackground=BORDER)
        self._train_frame.pack(fill="x", padx=20, pady=(0, 16))

        self._train_info = tk.Label(
            self._train_frame,
            text="No saved model found. Click Train to build the SVM (takes ~1 min).",
            bg=PANEL, fg=SUBTEXT, font=("Helvetica", 10), anchor="w", pady=10, padx=16
        )
        self._train_info.pack(side="left", fill="x", expand=True)

        self._train_btn = tk.Button(
            self._train_frame, text="Train Model", command=self._start_training,
            bg="#f38ba8", fg="white", font=("Helvetica", 10, "bold"),
            relief="flat", padx=14, pady=8, cursor="hand2",
            activebackground="#e07070", activeforeground="white"
        )
        self._train_btn.pack(side="right", padx=12, pady=8)

        self._train_progress = tk.Label(
            self._train_frame, text="", bg=PANEL, fg=ACCENT,
            font=("Helvetica", 10), pady=10, padx=8
        )
        self._train_progress.pack(side="right")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _draw_placeholder(self):
        self._canvas.delete("all")
        self._canvas.create_rectangle(0, 0, 320, 320, fill=PANEL, outline="")
        self._canvas.create_text(
            160, 145, text="🐾", font=("Helvetica", 60), fill=BORDER
        )
        self._canvas.create_text(
            160, 220, text="Drop or browse an image", fill=SUBTEXT,
            font=("Helvetica", 11)
        )

    def _set_status(self, text, color=SUBTEXT):
        self._status_lbl.config(text=text)
        self._status_dot.config(fg=color)

    def _detail_row(self, label, value):
        row = tk.Frame(self._detail_frame, bg=PANEL)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, bg=PANEL, fg=SUBTEXT,
                 font=("Helvetica", 9), width=12, anchor="w").pack(side="left")
        tk.Label(row, text=value, bg=PANEL, fg=TEXT,
                 font=("Helvetica", 9, "bold"), anchor="w").pack(side="left")

    def _clear_details(self):
        for w in self._detail_frame.winfo_children():
            w.destroy()

    # ── Model loading ─────────────────────────────────────────────────────────
    def _try_load_model(self):
        svm, scaler = load_model()
        if svm is not None:
            self._svm    = svm
            self._scaler = scaler
            self._set_status("Model ready", SUCCESS)
            self._train_info.config(
                text=f"Loaded: svm_model.pkl  |  kernel=rbf  C=10",
                fg=SUBTEXT
            )
            self._train_btn.config(text="Re-train", bg=ACCENT)
        else:
            self._set_status("No model", DANGER)

    # ── Image browsing ────────────────────────────────────────────────────────
    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")]
        )
        if not path:
            return
        self._load_image(path)

    def _load_image(self, path):
        self._img_path = path
        pil_img = Image.open(path).convert("RGB")

        # Fit to 320×320
        pil_img.thumbnail((320, 320), Image.LANCZOS)
        w, h = pil_img.size
        canvas_img = Image.new("RGB", (320, 320), color=tuple(
            int(PANEL.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)))
        canvas_img.paste(pil_img, ((320 - w) // 2, (320 - h) // 2))

        self._photo = ImageTk.PhotoImage(canvas_img)
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=self._photo)

        self._class_lbl.config(text="—", fg=TEXT)
        self._emoji_lbl.config(text="?")
        self._conf_lbl.config(text="")
        self._bar_inner.place(width=0)
        self._clear_details()

        if self._svm is not None:
            self._classify_btn.config(state="normal")

    def _clear(self):
        self._img_path = None
        self._photo    = None
        self._draw_placeholder()
        self._class_lbl.config(text="—", fg=TEXT)
        self._emoji_lbl.config(text="?")
        self._conf_lbl.config(text="")
        self._bar_inner.place(width=0)
        self._clear_details()
        self._classify_btn.config(state="disabled")

    # ── Classification ────────────────────────────────────────────────────────
    def _classify(self):
        if not self._img_path or self._svm is None:
            return
        self._classify_btn.config(state="disabled", text="Classifying…")
        self.update_idletasks()

        try:
            feat  = preprocess_image(self._img_path)
            feat  = self._scaler.transform(feat.reshape(1, -1))
            pred  = self._svm.predict(feat)[0]
            # decision_function gives signed distance from hyperplane
            score = float(self._svm.decision_function(feat)[0])
            # Map score to a soft confidence via sigmoid
            conf  = 1 / (1 + np.exp(-abs(score)))
        except Exception as e:
            self._set_status(f"Error: {e}", DANGER)
            self._classify_btn.config(state="normal", text="Classify")
            return

        label = "Dog" if pred == 1 else "Cat"
        emoji = "🐶" if pred == 1 else "🐱"
        color = "#7eb8f7" if pred == 0 else "#f4a460"

        self._class_lbl.config(text=label, fg=color)
        self._emoji_lbl.config(text=emoji)

        bar_w = int(220 * conf)
        self._bar_inner.config(bg=color)
        self._bar_inner.place(x=0, y=0, height=10, width=bar_w)
        self._conf_lbl.config(text=f"Confidence  {conf*100:.1f}%")

        self._clear_details()
        fname = os.path.basename(self._img_path)
        self._detail_row("File", fname[:24] + ("…" if len(fname) > 24 else ""))
        self._detail_row("Prediction", label)
        self._detail_row("SVM score", f"{score:+.3f}")
        self._detail_row("Confidence", f"{conf*100:.1f}%")

        self._classify_btn.config(state="normal", text="Classify")

    # ── Training ──────────────────────────────────────────────────────────────
    def _start_training(self):
        self._train_btn.config(state="disabled")
        self._classify_btn.config(state="disabled")
        self._set_status("Training…", ACCENT)
        t = threading.Thread(target=self._train_worker, daemon=True)
        t.start()

    def _train_worker(self):
        try:
            import cv2
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score
            from tqdm import tqdm

            self._update_progress("Loading images…")
            images, labels = [], []
            class_map = {"Cat": 0, "Dog": 1}
            for class_name, label in class_map.items():
                class_dir = os.path.join(DATA_ROOT, class_name)
                files = sorted(f for f in os.listdir(class_dir)
                               if f.lower().endswith((".jpg", ".jpeg", ".png")))
                count = 0
                for fname in files:
                    if count >= 1000:
                        break
                    img = cv2.imread(os.path.join(class_dir, fname))
                    if img is None:
                        continue
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img.flatten().astype(np.float32) / 255.0)
                    labels.append(label)
                    count += 1

            X = np.array(images)
            y = np.array(labels)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            self._update_progress("Scaling features…")
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test  = scaler.transform(X_test)

            self._update_progress("Training SVM (RBF)…")
            svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
            svm.fit(X_train, y_train)

            acc = accuracy_score(y_test, svm.predict(X_test))

            joblib.dump(svm,    MODEL_PATH)
            joblib.dump(scaler, SCALER_PATH)

            self._svm    = svm
            self._scaler = scaler

            self.after(0, self._training_done, acc)
        except Exception as e:
            self.after(0, self._training_error, str(e))

    def _update_progress(self, msg):
        self.after(0, lambda: self._train_progress.config(text=msg))

    def _training_done(self, acc):
        self._train_btn.config(state="normal", text="Re-train")
        self._train_info.config(
            text=f"Loaded: svm_model.pkl  |  kernel=rbf  C=10  |  acc={acc*100:.1f}%",
            fg=SUBTEXT
        )
        self._train_progress.config(text="")
        self._set_status("Model ready", SUCCESS)
        if self._img_path:
            self._classify_btn.config(state="normal")

    def _training_error(self, err):
        self._train_btn.config(state="normal")
        self._train_progress.config(text="")
        self._set_status(f"Training failed: {err}", DANGER)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = SVMApp()
    app.mainloop()
