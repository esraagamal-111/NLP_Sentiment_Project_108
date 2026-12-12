import re
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from model.model import SentimentLSTM


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "artifacts" / "sentiment_model.pth"
FORNTEND_DIR = ROOT_DIR / "frontend"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

app = FastAPI(title="Sentiment Analysis API 108", version= "1.0.0")

if not MODEL_PATH.exists():
    raise RuntimeError("checkpoint not found. RUN python train.py first")

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
vocab = checkpoint["vocab"]
config = checkpoint["config"]

model = SentimentLSTM(
    vocab_size =  len(vocab),
    emedding_dim= config["embedding_dim"],
    hidden_dim= config["hidden_dim"],
    dropout= config["dropout"] 
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
MAX_LEN = config["max_len"]


class ReviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

def preprocess(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    ids = [vocab.get(token,vocab["<unk>"]) for token in tokens[:MAX_LEN]]

    if not ids:
        ids = [vocab["<unk>"]]
    length = len(ids)
    ids += [vocab["<pad>"]] * (MAX_LEN - length)
    x = torch.tensor([ids], dtype=torch.long, device = device)
    lengths = torch.tensor([length], dtype=torch.long)
    return x , lengths

@app.get("/health")
def health(): 
    return {"status": "healthy", "model_loaded": True, "device":str(device)}


@app.post("/predict")
def predict(request: ReviewRequest):
    try:
        x, lengths = preprocess(request.text)

        with torch.inference_mode():
            logit = model(x, lengths)
            positive_probability = torch.sigmoid(logit).item()  

        prediction = "Positive" if positive_probability >= 0.5 else "Negative"

        confidence = (
            positive_probability if prediction == "Positive" else 1.0 - positive_probability
        )
        return {
            "prediction": prediction,
            "confidence": round(confidence,4),  
            "positive_probability": round(positive_probability, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail={e})

app.mount("/static", StaticFiles(directory=FORNTEND_DIR), name = "static")

@app.get("/")
def home():
    return FileResponse(FORNTEND_DIR / "index.html")
    # return {"message":"Sentiment Analysis API is Running"}






# uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload