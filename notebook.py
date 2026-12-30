import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import json
import joblib
from collections import Counter
from torch.utils.data import Dataset, DataLoader

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""## PHASE 1: Dataset inspection, EDA, and splits(stratified)"""

df = pd.read_csv("/kaggle/input/datasets/adisongoh/it-service-ticket-classification-dataset/all_tickets_processed_improved_v3.csv")
TEXT_COL, LABEL_COL = "Document", "Topic_group"

print("shape:", df.shape)
print("columns:", df.columns.tolist())
print("nulls:\n", df.isna().sum())
print("duplicates:", df.duplicated().sum())
print("\nlabel counts:\n", df[LABEL_COL].value_counts())
print("\nnum classes:", df[LABEL_COL].nunique())

df["n_chars"] = df[TEXT_COL].str.len()
df["n_words"] = df[TEXT_COL].str.split().str.len()
print("\ntext stats:\n", df[["n_chars", "n_words"]].describe().round(1))
print("under 5 words:", (df["n_words"] < 5).sum(), "| over 100 words:", (df["n_words"] > 100).sum())

print("\n--- 15 random samples ---")
for _, row in df.sample(15, random_state=RANDOM_STATE).iterrows():
    print(f"[{row[LABEL_COL]}] {row[TEXT_COL][:180]}")
    print("-" * 80)

# CLEAN STRATIFIED SPLIT
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

df["clean_text"] = df[TEXT_COL].map(clean_text)
print("empty after cleaning:", (df["clean_text"] == "").sum())
print("dupes after cleaning:", df["clean_text"].duplicated().sum())

X = df["clean_text"]
y = df[LABEL_COL]

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1765, stratify=y_trainval, random_state=RANDOM_STATE
)

split_df = pd.concat([
    pd.DataFrame({"clean_text": X_train, "label": y_train, "split": "train"}),
    pd.DataFrame({"clean_text": X_val,   "label": y_val,   "split": "val"}),
    pd.DataFrame({"clean_text": X_test,  "label": y_test,  "split": "test"}),
], ignore_index=True)

print("split sizes:", len(X_train), len(X_val), len(X_test))
print(split_df["split"].value_counts())

print(split_df.groupby(["split", "label"]).size().unstack(fill_value=0))

print("\nRows:", len(split_df), "| Classes:", split_df["label"].nunique())
print("Dupes:", split_df["clean_text"].duplicated().sum(), "| Nulls:", split_df["clean_text"].isna().sum())
print("Seed:", RANDOM_STATE)

# optional export (download only; do NOT reload later)
split_df.to_csv("tickets_split_clean.csv", index=False)
print("exported tickets_split_clean.csv")

"""## PHASE 2: Baseline train with LogReg"""

# TRAIN / VAL (TEST FROZEN)
train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
val_df   = split_df[split_df["split"] == "val"].reset_index(drop=True)

X_train_txt, y_train = train_df["clean_text"], train_df["label"]
X_val_txt,   y_val   = val_df["clean_text"],   val_df["label"]

print("train:", X_train_txt.shape, "val:", X_val_txt.shape)
print("train classes:\n", y_train.value_counts())

# TF-IDF VECTORIZATION
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
)
X_train_vec = tfidf.fit_transform(X_train_txt)
X_val_vec   = tfidf.transform(X_val_txt)
print("TF-IDF shape train:", X_train_vec.shape, "val:", X_val_vec.shape)

baseline_trials = []
for C in [0.1, 1.0, 10.0]:
    for cw in [None, "balanced"]:
        clf = LogisticRegression(
            C=C,
            class_weight=cw,
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train_vec, y_train)
        val_pred = clf.predict(X_val_vec)
        baseline_trials.append({
            "C": C,
            "class_weight": str(cw),
            "accuracy": accuracy_score(y_val, val_pred),
            "weighted_f1": f1_score(y_val, val_pred, average="weighted"),
            "macro_f1": f1_score(y_val, val_pred, average="macro"),
        })

trials_df = pd.DataFrame(baseline_trials).sort_values("weighted_f1", ascending=False)
print(trials_df.to_string(index=False))

best_row = trials_df.iloc[0]
best_C  = float(best_row["C"])
best_cw = None if best_row["class_weight"] == "None" else best_row["class_weight"]
print(f"\nSelected: C={best_C}, class_weight={best_cw}")

baseline = LogisticRegression(
    C=best_C,
    class_weight=best_cw,
    max_iter=1000,
    random_state=RANDOM_STATE,
)
baseline.fit(X_train_vec, y_train)

val_pred  = baseline.predict(X_val_vec)
val_proba = baseline.predict_proba(X_val_vec)

val_acc = accuracy_score(y_val, val_pred)
val_wf1 = f1_score(y_val, val_pred, average="weighted")
val_mf1 = f1_score(y_val, val_pred, average="macro")

print(f"Val Accuracy    : {val_acc:.4f}")
print(f"Val Weighted F1 : {val_wf1:.4f}")
print(f"Val Macro F1    : {val_mf1:.4f}")
print("\nClassification report:\n")
print(classification_report(y_val, val_pred, digits=4))

# Confusion matrix
labels_sorted = sorted(y_train.unique())
cm = confusion_matrix(y_val, val_pred, labels=labels_sorted)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels_sorted, yticklabels=labels_sorted)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Baseline Validation Confusion Matrix")
plt.tight_layout()
plt.show()

# ===== PHASE 2: SAVE VAL ARTIFACTS FOR LATER PHASES =====
mis_mask = val_pred != y_val.values
val_misclassified = val_df.loc[mis_mask, ["clean_text", "label"]].copy()
val_misclassified["predicted"] = val_pred[mis_mask]
val_misclassified.to_csv("baseline_val_misclassified.csv", index=False)

val_pred_scores = pd.DataFrame(val_proba, columns=baseline.classes_)
val_pred_scores["y_true"] = y_val.values
val_pred_scores["y_pred"] = val_pred
val_pred_scores["max_proba"] = val_proba.max(axis=1)
val_pred_scores.to_csv("baseline_val_probas.csv", index=False)

joblib.dump(baseline, "baseline_logreg.joblib")
joblib.dump(tfidf, "tfidf_vectorizer.joblib")

baseline_metrics = pd.DataFrame([{
    "model": "TF-IDF + LogisticRegression",
    "C": best_C,
    "class_weight": str(best_cw),
    "val_accuracy": val_acc,
    "val_weighted_f1": val_wf1,
    "val_macro_f1": val_mf1,
}])
baseline_metrics.to_csv("baseline_val_metrics.csv", index=False)
print(baseline_metrics.to_string(index=False))
print("misclassified saved:", len(val_misclassified))

"""## PHASE 3 Training CNN model"""

# VOCAB + ENCODING (TRAIN ONLY)
PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
MAX_LEN = 100
MIN_FREQ = 2

counter = Counter()
for text in X_train_txt:
    counter.update(text.split())

vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
for word, freq in counter.most_common():
    if freq >= MIN_FREQ:
        vocab[word] = len(vocab)

print("vocab size:", len(vocab))

def encode(text: str):
    ids = [vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))

X_train_ids = [encode(t) for t in X_train_txt]
X_val_ids   = [encode(t) for t in X_val_txt]

# Encode labels to contiguous 0..K-1
classes = sorted(y_train.unique())
class_to_idx = {c: i for i, c in enumerate(classes)}
idx_to_class = {i: c for c, i in class_to_idx.items()}

y_train_idx = y_train.map(class_to_idx).values
y_val_idx   = y_val.map(class_to_idx).values

print("classes:", classes)

class TicketDataset(Dataset):
    def __init__(self, ids, labels):
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.ids[idx], self.labels[idx]

BATCH_SIZE = 64

train_ds = TicketDataset(X_train_ids, y_train_idx)
val_ds   = TicketDataset(X_val_ids, y_val_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# Class weights from train distribution
counts = np.bincount(y_train_idx, minlength=len(classes))
class_weights = torch.tensor(len(y_train_idx) / (len(classes) * counts), dtype=torch.float).to(device)
print("counts:", counts)
print("class_weights:", class_weights)

# ===== CNN MODEL =====
class TicketClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, num_classes=8, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, 128, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)   # [B, emb, L]
        h = F.relu(self.conv(emb))
        h = h.max(dim=2).values                   # global max pool
        h = self.dropout(h)
        return self.fc(h)

model = TicketClassifier(len(vocab)).to(device)
print(model)

# TRAIN + TUNE ON VAL
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, preds, trues = 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds.extend(logits.argmax(dim=1).cpu().numpy())
        trues.extend(y.cpu().numpy())
    return total_loss / len(loader.dataset), np.array(preds), np.array(trues)

EPOCHS = 5
LR = 1e-3
WEIGHT_DECAY = 1e-4

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

best_val_wf1 = -1
best_state = None

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_pred_idx, val_true_idx = evaluate(model, val_loader, criterion)

    val_acc = accuracy_score(val_true_idx, val_pred_idx)
    val_wf1 = f1_score(val_true_idx, val_pred_idx, average="weighted")
    val_mf1 = f1_score(val_true_idx, val_pred_idx, average="macro")

    print(f"Epoch {epoch}: train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
          f"acc={val_acc:.4f} | wf1={val_wf1:.4f} | mf1={val_mf1:.4f}")

    if val_wf1 > best_val_wf1:
        best_val_wf1 = val_wf1
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
print("Best val weighted F1:", best_val_wf1)

# FINAL VAL EVAL + SAVE
val_loss, val_pred_idx, val_true_idx = evaluate(model, val_loader, criterion)

# probabilities for Phase 4
model.eval()
with torch.no_grad():
    all_logits = []
    for x, _ in val_loader:
        all_logits.append(model(x.to(device)).cpu())
    val_proba_nn = F.softmax(torch.cat(all_logits), dim=1).numpy()

val_true_labels = pd.Series(val_true_idx).map(idx_to_class).values
val_pred_labels = pd.Series(val_pred_idx).map(idx_to_class).values

print(f"Val Accuracy    : {accuracy_score(val_true_labels, val_pred_labels):.4f}")
print(f"Val Weighted F1 : {f1_score(val_true_labels, val_pred_labels, average='weighted'):.4f}")
print(f"Val Macro F1    : {f1_score(val_true_labels, val_pred_labels, average='macro'):.4f}")
print("\nClassification report:\n")
print(classification_report(val_true_labels, val_pred_labels, digits=4))

labels_sorted = classes
cm = confusion_matrix(val_true_labels, val_pred_labels, labels=labels_sorted)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels_sorted, yticklabels=labels_sorted)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("PyTorch Validation Confusion Matrix")
plt.tight_layout()
plt.show()

# Save artifacts for Phase 4/5
torch.save(model.state_dict(), "pytorch_model.pt")
with open("vocab.json", "w") as f:
    json.dump({"vocab": vocab, "classes": classes, "max_len": MAX_LEN}, f)

nn_scores = pd.DataFrame(val_proba_nn, columns=classes)
nn_scores["y_true"] = val_true_labels
nn_scores["y_pred"] = val_pred_labels
nn_scores["max_proba"] = val_proba_nn.max(axis=1)
nn_scores.to_csv("pytorch_val_probas.csv", index=False)

pd.DataFrame([{
    "model": "PyTorch CNN",
    "val_accuracy": accuracy_score(val_true_labels, val_pred_labels),
    "val_weighted_f1": f1_score(val_true_labels, val_pred_labels, average="weighted"),
    "val_macro_f1": f1_score(val_true_labels, val_pred_labels, average="macro"),
}]).to_csv("pytorch_val_metrics.csv", index=False)
print("saved pytorch artifacts")

# QUICK TUNING PASS (VAL ONLY)
class TicketClassifierV2(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, num_classes=8, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, 128, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        h = F.relu(self.conv(emb))
        max_pool = h.max(dim=2).values
        mean_pool = h.mean(dim=2)
        h = torch.cat([max_pool, mean_pool], dim=1)
        h = self.dropout(h)
        return self.fc(h)

base_w = torch.tensor(len(y_train_idx) / (len(classes) * counts), dtype=torch.float)
damp_w = base_w ** 0.5

def run_config(use_v2, weights, lr=1e-3, weight_decay=1e-4, epochs=6, dropout=0.3):
    m = (TicketClassifierV2 if use_v2 else TicketClassifier)(len(vocab), dropout=dropout).to(device)
    crit = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
    best = (-1, None)

    for ep in range(1, epochs + 1):
        tr_loss = train_one_epoch(m, train_loader, opt, crit)
        va_loss, va_pred, va_true = evaluate(m, val_loader, crit)
        wf1 = f1_score(va_true, va_pred, average="weighted")
        acc = accuracy_score(va_true, va_pred)
        if wf1 > best[0]:
            best = (wf1, {k: v.cpu().clone() for k, v in m.state_dict().items()})
        print(f"v2={use_v2} w={'damp' if weights is not None else 'none'} ep{ep}: acc={acc:.4f} wf1={wf1:.4f}")

    m.load_state_dict({k: v.to(device) for k, v in best[1].items()})
    return m, best[0]

candidates = []
for use_v2 in [False, True]:
    for w_name, w in [("damp", damp_w), ("none", None)]:
        m, best_wf1 = run_config(use_v2, w)
        candidates.append((best_wf1, use_v2, w_name, m))
        print(f"--> best wf1={best_wf1:.4f} | v2={use_v2} | weights={w_name}\n")

best_wf1, best_v2, best_wname, best_model = max(candidates, key=lambda x: x[0])
print(f"BEST: wf1={best_wf1:.4f}, v2={best_v2}, weights={best_wname}")
model = best_model

# val_loss, val_pred_idx, val_true_idx = evaluate(model, val_loader, criterion)

# probabilities for Phase 4
model.eval()
with torch.no_grad():
    all_logits = []
    for x, _ in val_loader:
        all_logits.append(model(x.to(device)).cpu())
    val_proba_nn = F.softmax(torch.cat(all_logits), dim=1).numpy()

val_true_labels = pd.Series(val_true_idx).map(idx_to_class).values
val_pred_labels = pd.Series(val_pred_idx).map(idx_to_class).values

print(f"Val Accuracy    : {accuracy_score(val_true_labels, val_pred_labels):.4f}")
print(f"Val Weighted F1 : {f1_score(val_true_labels, val_pred_labels, average='weighted'):.4f}")
print(f"Val Macro F1    : {f1_score(val_true_labels, val_pred_labels, average='macro'):.4f}")
print("\nClassification report:\n")
print(classification_report(val_true_labels, val_pred_labels, digits=4))

labels_sorted = classes
cm = confusion_matrix(val_true_labels, val_pred_labels, labels=labels_sorted)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels_sorted, yticklabels=labels_sorted)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("PyTorch Validation Confusion Matrix")
plt.tight_layout()
plt.show()

# Save artifacts for Phase 4/5
torch.save(model.state_dict(), "pytorch_model.pt")
with open("vocab.json", "w") as f:
    json.dump({"vocab": vocab, "classes": classes, "max_len": MAX_LEN}, f)

nn_scores = pd.DataFrame(val_proba_nn, columns=classes)
nn_scores["y_true"] = val_true_labels
nn_scores["y_pred"] = val_pred_labels
nn_scores["max_proba"] = val_proba_nn.max(axis=1)
nn_scores.to_csv("pytorch_val_probas.csv", index=False)

pd.DataFrame([{
    "model": "PyTorch CNN",
    "val_accuracy": accuracy_score(val_true_labels, val_pred_labels),
    "val_weighted_f1": f1_score(val_true_labels, val_pred_labels, average="weighted"),
    "val_macro_f1": f1_score(val_true_labels, val_pred_labels, average="macro"),
}]).to_csv("pytorch_val_metrics.csv", index=False)
print("saved pytorch artifacts")

# SAVE the FINAL Model
torch.save(model.state_dict(), "pytorch_model.pt")

with open("vocab.json", "w") as f:
    json.dump({
        "vocab": vocab,
        "classes": classes,
        "max_len": MAX_LEN,
        "model_type": "v2" if best_v2 else "v1",
        "class_weight": best_wname,
    }, f)

model.eval()
with torch.no_grad():
    all_logits = []
    for x, _ in val_loader:
        all_logits.append(model(x.to(device)).cpu())
    val_proba_nn = F.softmax(torch.cat(all_logits), dim=1).numpy()

val_true_idx_eval = []
val_pred_idx_eval = []
with torch.no_grad():
    for x, y in val_loader:
        logits = model(x.to(device))
        val_pred_idx_eval.extend(logits.argmax(1).cpu().numpy())
        val_true_idx_eval.extend(y.numpy())

val_true_labels = pd.Series(val_true_idx_eval).map(idx_to_class).values
val_pred_labels = pd.Series(val_pred_idx_eval).map(idx_to_class).values

nn_scores = pd.DataFrame(val_proba_nn, columns=classes)
nn_scores["y_true"] = val_true_labels
nn_scores["y_pred"] = val_pred_labels
nn_scores["max_proba"] = val_proba_nn.max(axis=1)
nn_scores.to_csv("pytorch_val_probas.csv", index=False)

pd.DataFrame([{
    "model": "PyTorch CNN (tuned)",
    "model_type": "v2" if best_v2 else "v1",
    "class_weight": best_wname,
    "val_accuracy": accuracy_score(val_true_labels, val_pred_labels),
    "val_weighted_f1": f1_score(val_true_labels, val_pred_labels, average="weighted"),
    "val_macro_f1": f1_score(val_true_labels, val_pred_labels, average="macro"),
}]).to_csv("pytorch_val_metrics.csv", index=False)

print("saved tuned PyTorch artifacts | model_type:", "v2" if best_v2 else "v1", "| weights:", best_wname)

"""## Phase 4 — Confidence-aware selective routing"""

baseline_path = "baseline_val_probas.csv"

baseline_proba_df = pd.read_csv(baseline_path)
nn_proba_df = pd.read_csv("pytorch_val_probas.csv")

class_cols = [c for c in nn_proba_df.columns if c not in ("y_true", "y_pred", "max_proba")]

print("baseline shape:", baseline_proba_df.shape)
print("pytorch shape :", nn_proba_df.shape)
print("class cols    :", class_cols)

assert len(baseline_proba_df) == len(nn_proba_df)
assert (baseline_proba_df["y_true"].values == nn_proba_df["y_true"].values).all()
print("Alignment OK")

# SELECTIVE ROUTING METRICS
def selective_metrics(proba_df, threshold):
    auto_mask = proba_df["max_proba"].values >= threshold
    n = len(proba_df)
    coverage = auto_mask.mean()

    if auto_mask.sum() == 0:
        return {
            "threshold": threshold,
            "coverage": 0.0,
            "review_rate": 1.0,
            "auto_accuracy": np.nan,
            "auto_weighted_f1": np.nan,
            "auto_macro_f1": np.nan,
            "auto_errors": 0,
            "auto_count": 0,
        }

    y_t = proba_df.loc[auto_mask, "y_true"]
    y_p = proba_df.loc[auto_mask, "y_pred"]

    return {
        "threshold": threshold,
        "coverage": coverage,
        "review_rate": 1.0 - coverage,
        "auto_accuracy": accuracy_score(y_t, y_p),
        "auto_weighted_f1": f1_score(y_t, y_p, average="weighted", zero_division=0),
        "auto_macro_f1": f1_score(y_t, y_p, average="macro", zero_division=0),
        "auto_errors": int((y_t != y_p).sum()),
        "auto_count": int(auto_mask.sum()),
    }

thresholds = np.round(np.arange(0.30, 0.996, 0.01), 3)

def sweep_selective(proba_df):
    return pd.DataFrame([selective_metrics(proba_df, t) for t in thresholds])

baseline_sweep = sweep_selective(baseline_proba_df)
nn_sweep = sweep_selective(nn_proba_df)

print("baseline sweep rows:", len(baseline_sweep))
print("pytorch sweep rows :", len(nn_sweep))

# COVERAGE VS AUTO-ROUTED QUALITY
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for name, sw in [("Baseline (TF-IDF+LR)", baseline_sweep), ("PyTorch CNN", nn_sweep)]:
    axes[0].plot(sw["coverage"], sw["auto_accuracy"], label=name)
    axes[1].plot(sw["coverage"], sw["auto_weighted_f1"], label=name)

axes[0].set_title("Coverage vs Auto-routed Accuracy")
axes[0].set_xlabel("Coverage (auto-routed fraction)")
axes[0].set_ylabel("Accuracy on auto-routed tickets")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].set_title("Coverage vs Auto-routed Weighted F1")
axes[1].set_xlabel("Coverage (auto-routed fraction)")
axes[1].set_ylabel("Weighted F1 on auto-routed tickets")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()

# THRESHOLD SELECTION ON VAL
def pick_threshold(sw, target_auto_acc):
    valid = sw[sw["auto_accuracy"] >= target_auto_acc]
    if valid.empty:
        return None
    # maximize coverage subject to auto accuracy target
    return valid.sort_values("coverage", ascending=False).iloc[0]

rows = []
for model_name, sw in [("Baseline", baseline_sweep), ("PyTorch CNN", nn_sweep)]:
    for target in [0.90, 0.92, 0.95]:
        row = pick_threshold(sw, target)
        if row is None:
            rows.append({
                "model": model_name,
                "target_auto_acc": target,
                "threshold": np.nan,
                "coverage": 0.0,
                "review_rate": 1.0,
                "auto_accuracy": np.nan,
                "auto_weighted_f1": np.nan,
                "auto_errors": np.nan,
            })
        else:
            rows.append({
                "model": model_name,
                "target_auto_acc": target,
                "threshold": row["threshold"],
                "coverage": row["coverage"],
                "review_rate": row["review_rate"],
                "auto_accuracy": row["auto_accuracy"],
                "auto_weighted_f1": row["auto_weighted_f1"],
                "auto_errors": int(row["auto_errors"]),
            })

threshold_table = pd.DataFrame(rows)
print(threshold_table.to_string(index=False))

# SAVE ROUTING DECISIONS + CONFIG
selected_model = "PyTorch CNN"
selected_target = 0.90

selected_row = threshold_table[
    (threshold_table["model"] == selected_model) &
    (threshold_table["target_auto_acc"] == selected_target)
].iloc[0]

selected_threshold = float(selected_row["threshold"])
print("Selected:", selected_model, "| target:", selected_target, "| threshold:", selected_threshold)
print(selected_row)

proba_df = nn_proba_df if selected_model == "PyTorch CNN" else baseline_proba_df

routing_df = val_df[["clean_text", "label"]].copy()
routing_df["model_pred"] = proba_df["y_pred"].values
routing_df["max_proba"] = proba_df["max_proba"].values
routing_df["route"] = np.where(
    proba_df["max_proba"].values >= selected_threshold, "auto_route", "human_review"
)

routing_df.to_csv("selective_routing_val.csv", index=False)

config = {
    "selected_model": selected_model,
    "selected_target_auto_acc": selected_target,
    "threshold": selected_threshold,
    "coverage": float(selected_row["coverage"]),
    "review_rate": float(selected_row["review_rate"]),
    "auto_accuracy": float(selected_row["auto_accuracy"]),
    "auto_weighted_f1": float(selected_row["auto_weighted_f1"]),
}
with open("routing_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\nRouting distribution:")
print(routing_df["route"].value_counts())
print("\nAuto-routed errors:")
auto_df = routing_df[routing_df["route"] == "auto_route"]
print((auto_df["model_pred"] != auto_df["label"]).sum())

"""## Final test on frozen out test set"""

# PREDICTIONS (PYTORCH + BASELINE)
tfidf_vectorizer = globals().get("tfidf_vectorizer", globals().get("tfidf"))
baseline_model   = globals().get("baseline_model", globals().get("baseline"))

test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
X_test_txt = test_df["clean_text"]
y_test = test_df["label"]
print("test shape:", test_df.shape)

# PyTorch CNN predictions (reuse encode() and model from Phase 3)
X_test_ids = [encode(t) for t in X_test_txt]
y_test_idx = [class_to_idx[c] for c in y_test]

test_ds = TicketDataset(X_test_ids, y_test_idx)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

model.eval()
all_logits = []
with torch.no_grad():
    for x, _ in test_loader:
        all_logits.append(model(x.to(device)).cpu())

test_proba_nn = F.softmax(torch.cat(all_logits), dim=1).numpy()
test_pred_nn  = [classes[i] for i in test_proba_nn.argmax(axis=1)]

nn_test_scores = pd.DataFrame(test_proba_nn, columns=classes)
nn_test_scores["y_true"] = y_test.values
nn_test_scores["y_pred"] = test_pred_nn
nn_test_scores["max_proba"] = test_proba_nn.max(axis=1)
nn_test_scores.to_csv("pytorch_test_probas.csv", index=False)

# Baseline predictions
X_test_vec_base = tfidf_vectorizer.transform(X_test_txt)
base_test_pred  = baseline_model.predict(X_test_vec_base)
base_test_proba = baseline_model.predict_proba(X_test_vec_base)

base_test_scores = pd.DataFrame(base_test_proba, columns=baseline_model.classes_)
base_test_scores["y_true"] = y_test.values
base_test_scores["y_pred"] = base_test_pred
base_test_scores["max_proba"] = base_test_proba.max(axis=1)
base_test_scores.to_csv("baseline_test_probas.csv", index=False)

print("saved pytorch_test_probas.csv, baseline_test_probas.csv")

labels_sorted = sorted(y_test.unique())

for name, scores in [("Baseline", base_test_scores), ("PyTorch CNN", nn_test_scores)]:
    yt, yp = scores["y_true"], scores["y_pred"]
    print(f"\n===== {name} | FULL TEST =====")
    print(f"Accuracy    : {accuracy_score(yt, yp):.4f}")
    print(f"Weighted F1 : {f1_score(yt, yp, average='weighted'):.4f}")
    print(f"Macro F1    : {f1_score(yt, yp, average='macro'):.4f}")
    print("\n", classification_report(yt, yp, digits=4))

    cm = confusion_matrix(yt, yp, labels=labels_sorted)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels_sorted, yticklabels=labels_sorted)
    plt.title(f"{name} Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# SELECTIVE ROUTING + COMPARISON
with open("routing_config.json") as f:
    routing_cfg = json.load(f)
print("Saved routing config:", routing_cfg)

pytorch_threshold = float(routing_cfg["threshold"])

base_row = threshold_table[
    (threshold_table["model"] == "Baseline") &
    (threshold_table["target_auto_acc"] == 0.90)
].iloc[0]
baseline_threshold = float(base_row["threshold"])

base_sel = selective_metrics(base_test_scores, baseline_threshold)
nn_sel   = selective_metrics(nn_test_scores, pytorch_threshold)

sel_df = pd.DataFrame([
    {"model": "Baseline", **base_sel},
    {"model": "PyTorch CNN", **nn_sel},
])
print("\nSelective routing on TEST:")
print(sel_df.to_string(index=False))

full_df = pd.DataFrame([
    {
        "model": name,
        "accuracy": accuracy_score(s["y_true"], s["y_pred"]),
        "weighted_f1": f1_score(s["y_true"], s["y_pred"], average="weighted"),
        "macro_f1": f1_score(s["y_true"], s["y_pred"], average="macro"),
    }
    for name, s in [("Baseline", base_test_scores), ("PyTorch CNN", nn_test_scores)]
])
print("\nFull-coverage TEST metrics:")
print(full_df.to_string(index=False))

full_df.to_csv("test_full_metrics.csv", index=False)
sel_df.to_csv("test_selective_metrics.csv", index=False)
print("\nsaved test_full_metrics.csv, test_selective_metrics.csv")

# ===== FINAL TEST: ERROR ANALYSIS =====
test_eval = test_df[["clean_text", "label"]].copy()
test_eval["pytorch_pred"] = nn_test_scores["y_pred"].values
test_eval["pytorch_max_proba"] = nn_test_scores["max_proba"].values
test_eval["route"] = np.where(
    test_eval["pytorch_max_proba"].values >= pytorch_threshold,
    "auto_route", "human_review"
)

auto_df = test_eval[test_eval["route"] == "auto_route"]
auto_errors = auto_df[auto_df["pytorch_pred"] != auto_df["label"]]

print("Auto-routed count:", len(auto_df), "| auto errors:", len(auto_errors))
print("\nTop auto-routed error pairs:")
print(auto_errors.groupby(["label", "pytorch_pred"]).size()
      .sort_values(ascending=False).head(10))

hc_err = auto_errors[auto_errors["pytorch_max_proba"] >= 0.90]
print("\nHigh-confidence auto-routed errors (max_proba >= 0.90):")
print("count:", len(hc_err))
print(hc_err.sort_values("pytorch_max_proba", ascending=False)
      [["label", "pytorch_pred", "pytorch_max_proba", "clean_text"]]
      .head(10).to_string(index=False))

auto_errors.to_csv("test_auto_routed_errors.csv", index=False)
print("\nsaved test_auto_routed_errors.csv")

