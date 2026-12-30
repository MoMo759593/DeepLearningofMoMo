import torch

# 计算梯度
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = torch.tensor([1.0, 1.0, 0.0])
w = torch.tensor([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()

w.requires_grad_(True)
L = loss(w)
print(L)

L.backward()
print(w.grad)