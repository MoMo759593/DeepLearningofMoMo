import numpy as np

def loss(w):
    return 3 * w ** 2 - 4 * w + 2
for h in 10.0 ** -np.arange(1,6):
    print(f'h = {h:.0e} ratio = {(loss(1+h) - loss(1)) / h:.5f}')