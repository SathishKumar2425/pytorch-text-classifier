# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `train.py` and find the line that answers it.

1. **What does `nn.EmbeddingBag` do, and why use it for text?**
   It looks up a bag of token indices and reduces them (here: mean) into one vector per document, in a single operation. No padding needed, so it is fast and memory-efficient for variable-length text.

2. **What are the `offsets` for?**
   All documents are flattened into one long index tensor; `offsets` says where each document starts. That is how the layer knows which indices belong to which document.

3. **Why did the neural model only reach 0.55 on the first run?**
   It was undertrained - 6 epochs at learning rate 1e-3, with the loss still falling. At 20 epochs and 5e-3 it reached 0.861. Always check whether the loss has plateaued before concluding a model is weak.

4. **Why is TF-IDF so strong here?**
   Topic classification is largely keyword-driven. TF-IDF with 1-2 grams captures exactly those discriminative phrases, and logistic regression fits them with strong regularization on 2.4k documents.

5. **Why does the neural model not beat it?**
   The embedding table is learned from scratch on 2,365 documents. Each word vector has too few updates to become informative. TF-IDF weights are computed directly from corpus statistics, so they need no training.

6. **What would make the neural model clearly win?**
   Pretrained embeddings (GloVe, fastText) or a fine-tuned transformer, more data, and subword tokenization. With random init and small data, the classical baseline is the right default.

7. **The model overfits (train loss 0.086, test accuracy 0.86). How do you see and fix that?**
   Track train vs validation loss each epoch; here they diverge late in training. Fixes: early stopping, stronger dropout, weight decay, smaller embedding dimension, or more data.

8. **Why macro-F1 alongside accuracy?**
   Macro-F1 averages per-class F1 equally, so a class the model handles badly cannot hide behind three easy ones. It matters more as classes get imbalanced; here classes are balanced, so the two numbers agree.

9. **What is the difference between mean pooling and max pooling for text?**
   Mean pooling averages all token vectors - every word contributes. Max pooling keeps the strongest activation per dimension, which can emphasize salient words. Both lose word order; that is the trade-off versus an RNN or transformer.

10. **How would you deploy this, and what would you monitor?**
    Export the vocabulary and weights, serve as a batch or small HTTP endpoint. Monitor input drift (new vocabulary, topic shift) and prediction distribution - a classifier that suddenly predicts one class for everything is usually a data problem, not a model one.
