"""Fine-tune a small transformer (DistilBERT) for intent classification with a plain PyTorch loop."""
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "distilbert-base-uncased"


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TransformerIntent:
    def __init__(self, labels: list[str], epochs: int = 12, lr: float = 5e-5, batch_size: int = 8, seed: int = 0):
        self.labels, self.epochs, self.lr, self.batch_size, self.seed = sorted(set(labels)), epochs, lr, batch_size, seed

    def fit(self, texts, labels):
        set_seed(self.seed)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(self.labels))
        y = torch.tensor([self.labels.index(l) for l in labels])
        enc = self.tok(list(texts), padding=True, truncation=True, return_tensors="pt")
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(y))
            for i in range(0, len(y), self.batch_size):
                idx = perm[i : i + self.batch_size]
                out = self.model(input_ids=enc["input_ids"][idx], attention_mask=enc["attention_mask"][idx], labels=y[idx])
                out.loss.backward()
                opt.step()
                opt.zero_grad()
        return self

    @torch.no_grad()
    def predict(self, texts) -> list[str]:
        self.model.eval()
        enc = self.tok(list(texts), padding=True, truncation=True, return_tensors="pt")
        logits = self.model(**enc).logits
        return [self.labels[i] for i in logits.argmax(-1).tolist()]
