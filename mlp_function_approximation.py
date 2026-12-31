"""
Category: 01_fundamentals
File: mlp_function_approximation.py
Description: Basic PyTorch MLP training loop example attempting to approximate
the mathematical function f(x) = (x * ln(x) + 4) / exp(-x) using MSELoss and Adam.

Note: Because 1 / exp(-x) = exp(x), the target values grow exponentially
(exceeding 3e10 at x = 20). This script focuses on demonstrating the standard
PyTorch training loop; applying target normalization or log-scaling log(y)
is recommended for numerical stability and accurate extrapolation.
"""

import math
import torch
import torch.nn as nn
import torch.optim as optim


def f(x: float) -> float:
    return (x * math.log(x) + 4) / math.exp(-x)


# Training data: 20 samples (x in [1, 20])
xtrain = torch.tensor([[float(i)] for i in range(1, 21)])
ytrain = torch.tensor([[f(float(i))] for i in range(1, 21)])

# Test data: 5 unseen samples (x in [21, 25])
xtest = torch.tensor([[float(i)] for i in range(21, 26)])
ytest = torch.tensor([[f(float(i))] for i in range(21, 26)])


class FunctionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 32)
        self.relu = nn.ReLU()
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.linear(x)
        x = self.relu(x)
        return self.output(x)


model = FunctionMLP()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

with torch.no_grad():
    initial_loss = criterion(model(xtrain), ytrain)
print(f"Initial MSE Loss: {initial_loss.item():.4e}")

# Training loop
for epoch in range(1, 1001):
    prediction = model(xtrain)
    loss = criterion(prediction, ytrain)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.4e}")

if initial_loss > loss:
    print("Result: Loss decreased after training (initial_loss > final_loss)")
elif initial_loss == loss:
    print("Result: Loss remained unchanged (initial_loss == final_loss)")
else:
    print("Result: Loss increased (initial_loss < final_loss)")

# Optional evaluation on unseen test data (expected high error without scaling)
# with torch.no_grad():
#     pred_test = model(xtest)
#     test_loss = criterion(pred_test, ytest)
#     print(f"Test MSE: {test_loss.item():.4e}")
#     print("Predictions:\n", pred_test)
#     print("Actual:\n", ytest)
