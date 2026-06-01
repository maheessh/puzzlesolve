"""Extract embeddings, layer-2 activations, logits, labels for train+test. Cache to .npz."""
import json, os
import numpy as np
import torch, torch.nn as nn
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(384, 64), nn.ReLU(),
            nn.Linear(64, 64),  nn.ReLU(),
            nn.Linear(64, 64),  nn.ReLU(),
            nn.Linear(64, 64),  nn.ReLU(),
            nn.Linear(64, 8),
        )
    def forward(self, x):
        return self.layers(x)

def load_split(name):
    texts, labels = [], []
    with open(os.path.join(ROOT, "data", f"{name}.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            texts.append(o["text"])
            labels.append(o["labels"])
    return texts, np.array(labels, dtype=np.int64)

def main():
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    m = Head()
    m.load_state_dict(torch.load(os.path.join(ROOT, "model.pt"), map_location="cpu", weights_only=False))
    m.eval()

    out = {}
    for split in ["train", "test"]:
        texts, labels = load_split(split)
        with torch.no_grad():
            emb = torch.from_numpy(enc.encode(texts, convert_to_numpy=True, batch_size=128, show_progress_bar=True))
            l2 = m.layers[:6](emb)          # post-ReLU hidden 2 (64)
            l1 = m.layers[:4](emb)          # post-ReLU hidden 1
            l3 = m.layers[:8](emb)          # post-ReLU hidden 3
            logits = m(emb)
        out[f"{split}_emb"] = emb.numpy()
        out[f"{split}_l1"] = l1.numpy()
        out[f"{split}_l2"] = l2.numpy()
        out[f"{split}_l3"] = l3.numpy()
        out[f"{split}_logits"] = logits.numpy()
        out[f"{split}_labels"] = labels
        with open(os.path.join(os.path.dirname(__file__), f"{split}_texts.json"), "w", encoding="utf-8") as f:
            json.dump(texts, f)
        print(split, "done:", labels.shape)

    np.savez_compressed(os.path.join(os.path.dirname(__file__), "cache.npz"), **out)
    print("saved cache.npz")

if __name__ == "__main__":
    main()
