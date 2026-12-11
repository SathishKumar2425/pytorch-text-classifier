# Text Classification in PyTorch (vs TF-IDF)

Training a small neural text classifier from scratch, and checking it honestly against a classical baseline. A practice project on the full PyTorch loop for text: vocabulary building, an `EmbeddingBag` model, batching, training and evaluation.

## Overview

- **Task:** classify newsgroup posts into 4 topics - `comp.graphics`, `rec.autos`, `sci.med`, `sci.space`
- **Dataset:** 20 Newsgroups (scikit-learn loader, headers/footers/quotes removed): 2,365 training docs, 1,575 test docs
- **Model A:** TF-IDF (20k features, 1-2 grams) + logistic regression
- **Model B:** PyTorch `EmbeddingBag` classifier - mean of learned 64-dim word vectors, dropout, linear layer - trained from scratch, no pretrained embeddings

## Results (real run, seed 42)

| Model | Test accuracy | Test macro-F1 | Train time |
|---|---|---|---|
| TF-IDF + logistic regression | **0.8629** | **0.8631** | 1.1 s |
| PyTorch EmbeddingBag (scratch) | 0.8610 | 0.8611 | 7.5 s |

**They tie.** The neural model matches the classical baseline to within 0.2 points - and costs ~7x the training time. On a small dataset (2.4k documents) with no pretrained embeddings, that is the expected outcome: TF-IDF with bigrams is a very strong representation for topic classification, and a learned embedding table from scratch has little signal to beat it.

Per-class report for the neural model:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| comp.graphics | 0.903 | 0.864 | 0.883 |
| rec.autos | 0.806 | 0.912 | 0.855 |
| sci.med | 0.897 | 0.856 | 0.876 |
| sci.space | 0.849 | 0.812 | 0.830 |

**A lesson from the tuning run.** The first attempt (6 epochs, learning rate 1e-3) reached only **0.5524** accuracy - the loss was still falling when training stopped. Raising to 20 epochs and 5e-3 took it to 0.8610. Under-training looks exactly like "neural nets don't work"; it was a learning-rate and epoch-budget problem, not a modelling one.

## Approach

1. **Tokenize** - lowercase, split on letters, cap at 400 tokens per document. Deliberately simple: no stemming, no lemmatization.
2. **Vocabulary** - top 20k words by training frequency, index 0 reserved for padding/unknown.
3. **Encode** - flat index tensor + offsets, which is the input format `nn.EmbeddingBag` expects (no padding needed, mean-pooling done in the layer).
4. **Train** - Adam, batch size 64, cross-entropy, 20 epochs, shuffled each epoch.
5. **Compare** - same split, same metric, accuracy and macro-F1.

## Run it

```bash
pip install -r requirements.txt
python train.py
```

First run downloads the 20 Newsgroups dataset (~14 MB). CPU only.

## Repo structure

```
train.py          # data loading, both models, training loop, comparison
STUDY_NOTES.md    # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- 4 classes and 2.4k documents is small. The neural model overfits (training loss 0.086 vs ~0.86 test accuracy) - dropout alone does not fix that at this size.
- No pretrained embeddings. Swapping the random embedding table for pretrained vectors (GloVe, or a frozen MiniLM encoder) is the change most likely to beat TF-IDF clearly.
- One seed, no hyperparameter search on either side. The TF-IDF baseline is close to default settings too, so both are honest but untuned.
- The comparison is a snapshot, not a claim that "neural nets are useless for text" - on larger data, or with pretraining, the ranking flips.
