import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model import clean_text, encode_text, load_inference_artifacts, softmax

_default_dir = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", str(_default_dir)))

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts = load_inference_artifacts(ARTIFACTS_DIR)
    state.update(artifacts)
    yield
    state.clear()


app = FastAPI(title="TicketBeacon", version="1.0.0", lifespan=lifespan)


class TicketRequest(BaseModel):
    text: str


class TopKItem(BaseModel):
    category: str
    confidence: float


class TicketResponse(BaseModel):
    category: str
    confidence: float
    route: str
    threshold: float
    top_k: list[TopKItem]


@app.get("/health")
def health():
    if "session" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model": "TicketBeacon CNN",
        "threshold": float(state["routing_config"]["threshold"]),
        "num_classes": len(state["classes"]),
    }


@app.get("/config")
def config():
    if "session" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    rc = state["routing_config"]
    return {
        "model_type": state["model_type"],
        "max_len": state["max_len"],
        "classes": state["classes"],
        "threshold": float(rc["threshold"]),
        "selected_model": rc.get("selected_model"),
        "selected_target_auto_acc": rc.get("selected_target_auto_acc"),
    }


@app.post("/predict", response_model=TicketResponse)
def predict(req: TicketRequest):
    if "session" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not req.text or not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    if len(req.text) > 5000:
        raise HTTPException(status_code=422, detail="text too long (max 5000 chars)")

    cleaned = clean_text(req.text)
    if not cleaned:
        raise HTTPException(status_code=422, detail="text is empty after cleaning")

    vocab = state["vocab"]
    classes = state["classes"]
    max_len = state["max_len"]
    session = state["session"]
    input_name = state["input_name"]
    threshold = float(state["routing_config"]["threshold"])

    ids = encode_text(cleaned, vocab, max_len)
    logits = session.run(
        None,
        {input_name: np.array([ids], dtype=np.int64)},
    )[0][0]
    proba = softmax(logits)

    idx = int(proba.argmax())
    category = classes[idx]
    confidence = float(proba[idx])
    route = "auto_route" if confidence >= threshold else "human_review"

    order = proba.argsort()[::-1][:3]
    top_k = [
        TopKItem(category=classes[int(i)], confidence=round(float(proba[int(i)]), 4))
        for i in order
    ]

    return TicketResponse(
        category=category,
        confidence=round(confidence, 4),
        route=route,
        threshold=threshold,
        top_k=top_k,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)