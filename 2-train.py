"""
Text classification in PyTorch: a small neural bag-of-embeddings model
vs a classical TF-IDF baseline.

Practice project: classify newsgroup posts into 4 topics using
  A) TF-IDF + logistic regression  (the strong, cheap baseline)
  B) EmbeddingBag classifier in PyTorch (mean of learned word vectors
     -> linear layer), trained from scratch on the same data

The point is the comparison, not the ceiling: on small text datasets the
classical baseline is hard to beat, and knowing when that is true is a
real engineering skill.

Run:  python train.py
"""

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

SEED = 42
CATEGORIES = ["sci.space", "comp.graphics", "rec.autos", "sci.med"]
MAX_FEATURES = 20000
VOCAB_SIZE = 20000
EMBED_DIM = 64
EPOCHS = 20
BATCH_SIZE = 64
LR = 5e-3

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_data():
    train = fetch_20newsgroups(subset="train", categories=CATEGORIES,
                               remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", categories=CATEGORIES,
                              remove=("headers", "footers", "quotes"))
    return train.data, train.target, test.data, test.target, list(train.target_names)


def tokenize(texts):
    """Lowercase + split on non-letters. Deliberately simple."""
    import re
    pattern = re.compile(r"[a-z]+")
    return [pattern.findall(t.lower()) for t in texts]


def build_vocab(token_lists, max_size):
    counts = {}
    for toks in token_lists:
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
    # index 0 is reserved for padding / unknown
    words = sorted(counts, key=counts.get, reverse=True)[: max_size - 1]
    return {w: i + 1 for i, w in enumerate(words)}


def encode(token_lists, vocab):
    """Turn token lists into flat index tensors + offsets for EmbeddingBag."""
    flat, offsets = [], []
    for toks in token_lists:
        ids = [vocab[t] for t in toks if t in vocab][:400]  # cap length
        if not ids:
            ids = [0]
        offsets.append(len(flat))
        flat.extend(ids)
    return torch.tensor(flat, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class EmbeddingBagClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.fc = nn.Linear(embed_dim, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, flat, offsets):
        return self.fc(self.dropout(self.embedding(flat, offsets)))


def train_neural(Xtr, ytr, Xte, yte):
    model = EmbeddingBagClassifier(VOCAB_SIZE, EMBED_DIM, len(CATEGORIES))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    n = len(ytr)
    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            flat = torch.cat([Xtr[0][Xtr[1][j]: (Xtr[1][j + 1] if j + 1 < len(Xtr[1]) else len(Xtr[0]))] for j in idx])
            # rebuild offsets for this batch
            offsets, pos = [], 0
            for j in idx:
                end = Xtr[1][j + 1].item() if j + 1 < len(Xtr[1]) else len(Xtr[0])
                offsets.append(pos)
                pos += end - Xtr[1][j].item()
            optimizer.zero_grad()
            out = model(flat, torch.tensor(offsets))
            loss = criterion(out, ytr[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        print(f"  epoch {epoch + 1}/{EPOCHS}  train loss {total_loss / n:.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(Xte[0], Xte[1])
        pred = logits.argmax(dim=1).numpy()
    return pred, time.time() - start


def main():
    print("Loading 20 newsgroups (4 categories)...")
    Xtr_txt, ytr, Xte_txt, yte, names = load_data()
    print(f"Train: {len(Xtr_txt)} docs, test: {len(Xte_txt)} docs, classes: {names}")

    # --- A) TF-IDF + logistic regression ---
    t0 = time.time()
    vec = TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english", ngram_range=(1, 2))
    Xtr = vec.fit_transform(Xtr_txt)
    Xte = vec.transform(Xte_txt)
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(Xtr, ytr)
    pred_lr = clf.predict(Xte)
    lr_time = time.time() - t0

    # --- B) PyTorch EmbeddingBag ---
    print("\nTraining the neural model...")
    tok_tr, tok_te = tokenize(Xtr_txt), tokenize(Xte_txt)
    vocab = build_vocab(tok_tr, VOCAB_SIZE)
    print(f"Vocabulary size: {len(vocab)}")
    Xtr_nn, Xte_nn = encode(tok_tr, vocab), encode(tok_te, vocab)
    pred_nn, nn_time = train_neural(Xtr_nn, torch.tensor(ytr), Xte_nn, torch.tensor(yte))

    # --- Results ---
    print("\n=== Results (test set) ===")
    rows = [
        ("TF-IDF + logistic regression", pred_lr, lr_time),
        ("PyTorch EmbeddingBag (scratch)", pred_nn, nn_time),
    ]
    print(f"{'Model':34s} {'Accuracy':>9s} {'Macro-F1':>9s} {'Train time':>11s}")
    for name, pred, secs in rows:
        print(f"{name:34s} {accuracy_score(yte, pred):9.4f} "
              f"{f1_score(yte, pred, average='macro'):9.4f} {secs:9.1f}s")

    print("\nPer-class report - neural model:")
    print(classification_report(yte, pred_nn, target_names=names, digits=3))


if __name__ == "__main__":
    main()
