import numpy as np
import torch

# 导数
'''
def loss(w):
    return 3 * w ** 2 - 4 * w + 2
for h in 10.0 ** -np.arange(1,6):
    print(f'h = {h:.0e} ratio = {(loss(1+h) - loss(1)) / h:.5f}')

w = np.linspace(0, 2, 101)
print(w, [loss(w), 2 * w - 1], 'w', 'L(w)')
'''

# 偏导数与梯度
'''
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows [1, input]
y = np.array([1.0, 1.0, 0.0])

def line_loss(w):
    return np.sum((X @ w - y) ** 2)

def numerical_gradient(f, w, h=1e-6):
    """Finite differences of f at w, moving one coordinate at a time."""
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        grad[i] = (f(w + step) - f(w)) / h
    return grad

w = np.array([1.0, 0.0])
print(numerical_gradient(line_loss, w))

def quotient_error(f, x, df, h):
    """Error of (f(x + h) - f(x)) / h as an estimate of f'(x) = df."""
    return abs((f(x + h) - f(x)) / h - df)

h = np.logspace(-1, -16, 61)  # 61 values of h, evenly spaced on a log scale
h32 = torch.tensor(h, dtype=torch.float32)

eps32 = np.finfo(np.float32).eps
'''

# 链式法则
'''
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
w = np.array([1.0, 0.0])
y = np.array([1.0, 1.0, 0.0])
r = X @ w - y    # forward: errors, from which the loss is r @ r
grad_r = 2 * r   # backward: gradient of the loss with respect to r
print(X.T @ grad_r)     # backward: gradient with respect to w
'''