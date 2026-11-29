"""Minimal local HTTP inference API for a trained Kero checkpoint."""
import os
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from kero_ai.model import KeroConfig, KeroLM
from kero_ai.tokenizer import load_tokenizer

CHECKPOINT = os.getenv("KERO_CHECKPOINT", "checkpoints/latest.pt")
TOKENIZER = os.getenv("KERO_TOKENIZER", "artifacts/tokenizer.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Kero AI 50M", version="0.1.0")
model = None
tokenizer = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    max_new_tokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


@app.on_event("startup")
def load_model():
    global model, tokenizer
    checkpoint_path = Path(CHECKPOINT)
    tokenizer_path = Path(TOKENIZER)
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        return
    state = torch.load(checkpoint_path, map_location=DEVICE)
    config = KeroConfig(**state["config"])
    model = KeroLM(config).to(DEVICE)
    model.load_state_dict(state["model"])
    model.eval()
    tokenizer = load_tokenizer(str(tokenizer_path))


@app.get("/health")
def health():
    return {"status": "ready" if model is not None else "model_not_loaded",
            "device": DEVICE}


@app.post("/generate")
@torch.no_grad()
def generate_text(request: GenerateRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503,
                            detail="No trained checkpoint/tokenizer loaded.")
    ids = tokenizer.encode(request.prompt).ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    for _ in range(request.max_new_tokens):
        context = input_ids[:, -model.config.max_seq_len:]
        logits, _ = model(context)
        logits = logits[:, -1, :] / request.temperature
        probabilities = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1)
        input_ids = torch.cat((input_ids, next_id), dim=1)
    return {"text": tokenizer.decode(input_ids[0].tolist())}
