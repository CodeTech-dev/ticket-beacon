import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
DEFAULT_MAX_LEN = 100


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def encode_text(text: str, vocab: dict, max_len: int = DEFAULT_MAX_LEN):
    ids = [vocab.get(w, 1) for w in str(text).split()[:max_len]]
    return ids + [0] * (max_len - len(ids))


def softmax(logits):
    logits = np.asarray(logits)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def load_inference_artifacts(artifacts_dir: str | Path):
    artifacts_dir = Path(artifacts_dir)

    with open(artifacts_dir / "vocab.json") as f:
        meta = json.load(f)
    with open(artifacts_dir / "routing_config.json") as f:
        routing = json.load(f)

    vocab = meta["vocab"]
    classes = meta["classes"]
    max_len = int(meta.get("max_len", DEFAULT_MAX_LEN))
    model_type = meta.get("model_type", "v2")

    session = ort.InferenceSession(
        str(artifacts_dir / "ticket-classifier.onnx"),
        providers=["CPUExecutionProvider"],
    )

    return {
        "session": session,
        "input_name": session.get_inputs()[0].name,
        "vocab": vocab,
        "classes": classes,
        "max_len": max_len,
        "routing_config": routing,
        "model_type": model_type,
    }