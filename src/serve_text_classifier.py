"""FastAPI server for the lightweight PyTorch text classifier."""

import json
import os
import sys
from contextlib import asynccontextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from src.train_text_classifier import SimpleClassifier

model = None
vocab = None
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
MAX_LENGTH = 32


@asynccontextmanager
async def lifespan(app):
    global model, vocab
    model_path = os.path.join(ROOT, "models", "text_classifier", "model.pt")
    vocab_path = os.path.join(ROOT, "models", "text_classifier", "vocab.json")

    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    model = SimpleClassifier(vocab_size=len(vocab))
    model.load_state_dict(torch.load(model_path, weights_only=False))
    model.eval()
    print("Text classifier loaded and ready", flush=True)
    yield


app = FastAPI(title="Text Classifier API", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    tokens = req.text.lower().split()
    input_ids = [vocab.get(t, UNK_TOKEN_ID) for t in tokens]
    input_ids = input_ids[:MAX_LENGTH] + [PAD_TOKEN_ID] * (MAX_LENGTH - len(input_ids))
    input_tensor = torch.tensor([input_ids], dtype=torch.long)

    with torch.no_grad():
        logits = model(input_tensor, None)
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1).item()
        confidence = probs[0][pred].item()

    label = "spam" if pred == 1 else "ham"
    return PredictResponse(label=label, confidence=round(confidence, 4))
