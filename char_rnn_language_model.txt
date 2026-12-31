"""
Category: 01_fundamentals
File: char_rnn_language_model.py
Description: Minimal character-level RNN language model built from scratch in PyTorch
to learn next-character prediction over a short text sequence.
"""

import torch
import torch.nn as nn
import torch.optim as optim


txt = "hello world"
chars = list(txt)

# Build character vocabulary
vocab = {}
for ch in chars:
    if ch not in vocab:
        vocab[ch] = len(vocab)

idx_to_char = {idx: ch for ch, idx in vocab.items()}
print("Characters:", chars)
print("Vocabulary:", vocab)

# Build input/target sequences (current char -> next char)
X = [vocab[chars[i]] for i in range(len(chars) - 1)]
y = [vocab[chars[i + 1]] for i in range(len(chars) - 1)]

xtrain = torch.tensor(X, dtype=torch.long).unsqueeze(0)  # shape: (1, seq_len)
ytrain = torch.tensor(y, dtype=torch.long)               # shape: (seq_len,)


class CharLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 8, hidden_dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.RNN(input_size=embed_dim, hidden_size=hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.rnn(x)
        return self.linear(out)


model = CharLanguageModel(len(vocab))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1, 1001):
    pred = model(xtrain)
    loss = criterion(pred.view(-1, len(vocab)), ytrain)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.4f}")

# Inspect predicted next characters
model.eval()
with torch.no_grad():
    logits = model(xtrain)
    predicted_indices = torch.argmax(logits, dim=-1).squeeze(0).tolist()
    predicted_text = "".join(idx_to_char[i] for i in predicted_indices)

print(f"Target sequence   : {txt[1:]}")
print(f"Predicted sequence: {predicted_text}")
