import torch
import torch.nn as nn
import pickle
from nltk.tokenize import word_tokenize

# ------------------------------
# Load vocab & max_len
# ------------------------------
with open("vocab_sentiment.pkl", "rb") as f:
    vocab = pickle.load(f)

with open("max_len_sentiment.pkl", "rb") as f:
    max_len = pickle.load(f)

PAD_IDX = vocab["<pad>"]

# ------------------------------
# Model (SAME AS TRAIN)
# ------------------------------
class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, emb=100, hidden=64, out=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out)

    def forward(self, x):
        x = self.embedding(x)
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

model = SentimentRNN(len(vocab))
model.load_state_dict(torch.load("sentiment.pth", map_location="cpu"))
model.eval()

# ------------------------------
# Helpers
# ------------------------------
def text_to_indices(tokens):
    return [vocab.get(t, vocab["<unk>"]) for t in tokens]

def predict(text):
    tokens = word_tokenize(text.lower())
    nums = text_to_indices(tokens)[:max_len]
    padded = nums + [PAD_IDX] * (max_len - len(nums))
    x = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()

    print("Prediction:", "positive" if pred == 1 else "negative")

# ------------------------------
# Run
# ------------------------------
while True:
    text = input("Enter text (q to quit): ")
    if text.lower() == "q":
        break
    predict(text)
