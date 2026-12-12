import re
import random
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset 

from model.model import SentimentLSTM


SEED = 42
MAX_VOCAB = 20000
MAX_LEN = 200
BATCH_SIZE = 64
EPOCHS = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

print("Loading IMDB Dataset...")
dataset = load_dataset("stanfordnlp/imdb")


train_data = dataset["train"].shuffle(seed=SEED).select(range(8000))
test_data = dataset["test"].shuffle(seed=SEED).select(range(2000))


counter = Counter()
for item in train_data:
    counter.update(tokenize(item['text']))


vocab = {"<pad>":0, "<unk>":1}
for word, _ in counter.most_common(MAX_VOCAB-2):
    vocab[word] = len(vocab)

print(f"Vocabulary size: {len(vocab)}")

def encode_text(text):
    tokens = tokenize(text)
    ids = [vocab.get(token,vocab["<unk>"]) for token in tokens[:MAX_LEN]]
    if not ids:
        ids = [vocab["<unk>"]]
    length = len(ids)
    ids += [vocab["<pad>"]] * (MAX_LEN - length)

    return ids, length


def prepare_data(data):
    x_values, lengths, labels = [],[],[]

    for item in data:
        ids, length = encode_text(item["text"])
        x_values.append(ids)
        lengths.append(length)
        labels.append(item["label"])

    return TensorDataset(
        torch.tensor(x_values, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32)
    )

train_loader = DataLoader(
    prepare_data(train_data), batch_size=BATCH_SIZE, shuffle=True
)

test_loader = DataLoader(
    prepare_data(test_data), batch_size=BATCH_SIZE
)


model = SentimentLSTM(vocab_size=len(vocab)).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)


for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for x, lengths, labels in train_loader:
        x = x.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(x, lengths)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+ 1} / {EPOCHS} - loss: {total_loss / len(train_loader):0.4f}")


model.eval()
correct = 0
total = 0
with torch.inference_mode():
    for x, lengths, labels in test_loader:
        x = x.to(device)
        logits = model(x, lengths)
        predictions = (torch.sigmoid(logits)>=0.5).float().cpu()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

print(f"Test Accuracy: {correct / total:0.4f}")


checkpoint = {
    "model_state_dict": model.cpu().state_dict(), 
    "vocab": vocab,
    "config":{
        "embedding_dim":64,
        "hidden_dim":64,
        "dropout":0.3,
        "max_len": MAX_LEN
    }
}

torch.save(checkpoint, "artifacts/sentiment_model.pth")
print(f"Saved artifacts/sentiment_model.pth")