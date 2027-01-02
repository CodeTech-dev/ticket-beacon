import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

import pandas as pd

from model import (
    PAD_TOKEN,
    UNK_TOKEN,
    clean_text,
    encode_text,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "all_tickets_processed_improved_v3.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
MAX_LEN = 100
MIN_FREQ = 2
BATCH_SIZE = 64
EPOCHS = 6
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
TARGET_AUTO_ACC = 0.90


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


class TicketDataset(Dataset):
    def __init__(self, ids, labels):
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.ids[idx], self.labels[idx]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Document": "text", "Topic_group": "label"})
    df["clean_text"] = df["text"].map(clean_text)
    df = df.dropna(subset=["clean_text", "label"]).reset_index(drop=True)

    X, y = df["clean_text"], df["label"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.1765, stratify=y_trainval, random_state=SEED
    )

    return pd.concat([
        pd.DataFrame({"clean_text": X_train.values, "label": y_train.values, "split": "train"}),
        pd.DataFrame({"clean_text": X_val.values, "label": y_val.values, "split": "val"}),
        pd.DataFrame({"clean_text": X_test.values, "label": y_test.values, "split": "test"}),
    ], ignore_index=True)


def build_vocab(texts) -> dict:
    counter = Counter()
    for text in texts:
        counter.update(str(text).split())

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common():
        if freq >= MIN_FREQ:
            vocab[word] = len(vocab)
    return vocab


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    logits_all = []
    for x, _ in loader:
        logits_all.append(model(x.to(device)).cpu())
    return F.softmax(torch.cat(logits_all), dim=1).numpy()


def predict_labels(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.extend(model(x.to(device)).argmax(1).cpu().numpy())
            trues.extend(y.numpy())
    return np.array(preds), np.array(trues)


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def selective(y_true, y_pred, max_proba, threshold: float) -> dict:
    mask = max_proba >= threshold
    if mask.sum() == 0:
        return {"threshold": threshold, "coverage": 0.0, "auto_accuracy": None,
                "auto_weighted_f1": None, "auto_count": 0, "auto_errors": 0}
    yt, yp = np.array(y_true)[mask], np.array(y_pred)[mask]
    return {
        "threshold": float(threshold),
        "coverage": float(mask.mean()),
        "auto_accuracy": float(accuracy_score(yt, yp)),
        "auto_weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "auto_count": int(mask.sum()),
        "auto_errors": int((yt != yp).sum()),
    }


def choose_threshold(y_true, y_pred, max_proba, target: float) -> dict:
    best = None
    for t in np.round(np.arange(0.30, 0.996, 0.01), 3):
        m = selective(y_true, y_pred, max_proba, float(t))
        if m["auto_accuracy"] is None or m["auto_accuracy"] < target:
            continue
        if best is None or m["coverage"] > best["coverage"]:
            best = m
    if best is None:
        raise RuntimeError(f"No threshold reaches target auto_accuracy={target}")
    return best


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    split_df = load_split_df(DATA_PATH)
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    print("split sizes:", len(train_df), len(val_df), len(test_df))

    classes = sorted(train_df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    vocab = build_vocab(train_df["clean_text"])
    print("vocab size:", len(vocab))

    X_train_ids = [encode_text(t, vocab, MAX_LEN) for t in train_df["clean_text"]]
    X_val_ids = [encode_text(t, vocab, MAX_LEN) for t in val_df["clean_text"]]
    X_test_ids = [encode_text(t, vocab, MAX_LEN) for t in test_df["clean_text"]]

    y_train_idx = train_df["label"].map(class_to_idx).values
    y_val_idx = val_df["label"].map(class_to_idx).values
    y_test_idx = test_df["label"].map(class_to_idx).values

    train_loader = DataLoader(TicketDataset(X_train_ids, y_train_idx),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TicketDataset(X_val_ids, y_val_idx),
                            batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TicketDataset(X_test_ids, y_test_idx),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = TicketClassifierV2(len(vocab), num_classes=len(classes), dropout=DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_wf1, best_state = -1.0, None
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_pred_idx, val_true_idx = predict_labels(model, val_loader, device)
        wf1 = f1_score(val_true_idx, val_pred_idx, average="weighted")
        acc = accuracy_score(val_true_idx, val_pred_idx)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} | val_acc={acc:.4f} | val_wf1={wf1:.4f}")
        if wf1 > best_wf1:
            best_wf1 = wf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print("best val weighted F1:", best_wf1)

    # Validation routing threshold
    val_proba = predict_proba(model, val_loader, device)
    val_pred_idx, val_true_idx = predict_labels(model, val_loader, device)
    val_max_proba = val_proba.max(axis=1)
    routing = choose_threshold(val_true_idx, val_pred_idx, val_max_proba, TARGET_AUTO_ACC)
    print("selected threshold:", routing["threshold"], "| coverage:", routing["coverage"])

    # Test evaluation
    test_proba = predict_proba(model, test_loader, device)
    test_pred_idx, test_true_idx = predict_labels(model, test_loader, device)
    test_pred_labels = pd.Series(test_pred_idx).map(idx_to_class).values
    test_true_labels = pd.Series(test_true_idx).map(idx_to_class).values

    print("test full:", metrics(test_true_labels, test_pred_labels))
    print("test selective:", selective(test_true_idx, test_pred_idx,
                                       test_proba.max(axis=1), routing["threshold"]))

    # Save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ARTIFACTS_DIR / "pytorch_model.pt")

    model_cpu = model.to("cpu").eval()
    dummy = torch.randint(0, len(vocab), (1, MAX_LEN), dtype=torch.long)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(ARTIFACTS_DIR / "ticket-classifier.onnx"),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print("exported ticket-classifier.onnx")

    onnx_session = ort.InferenceSession(
        str(ARTIFACTS_DIR / "ticket-classifier.onnx"),
        providers=["CPUExecutionProvider"],
    )
    parity_ids = np.asarray(X_val_ids[:5], dtype=np.int64)
    with torch.no_grad():
        torch_proba = torch.softmax(
            model_cpu(torch.as_tensor(parity_ids, dtype=torch.long)),
            dim=1,
        ).numpy()
    onnx_logits = onnx_session.run(
        None,
        {onnx_session.get_inputs()[0].name: parity_ids},
    )[0]
    onnx_exp = np.exp(onnx_logits - np.max(onnx_logits, axis=1, keepdims=True))
    onnx_proba = onnx_exp / np.sum(onnx_exp, axis=1, keepdims=True)
    max_probability_diff = float(np.max(np.abs(torch_proba - onnx_proba)))
    print("max ONNX/PyTorch probability difference:", max_probability_diff)
    assert max_probability_diff < 1e-4, (
        f"ONNX/PyTorch parity check failed: max probability difference "
        f"{max_probability_diff} is not below 1e-4"
    )

    with open(ARTIFACTS_DIR / "vocab.json", "w") as f:
        json.dump({
            "vocab": vocab,
            "classes": classes,
            "max_len": MAX_LEN,
            "model_type": "v2",
            "class_weight": "none",
        }, f)

    config = {
        "selected_model": "PyTorch CNN",
        "selected_target_auto_acc": TARGET_AUTO_ACC,
        "threshold": routing["threshold"],
        "coverage": routing["coverage"],
        "auto_accuracy": routing["auto_accuracy"],
        "auto_weighted_f1": routing["auto_weighted_f1"],
    }
    with open(ARTIFACTS_DIR / "routing_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("saved artifacts to", ARTIFACTS_DIR)
    print("routing_config:", config)


if __name__ == "__main__":
    main()