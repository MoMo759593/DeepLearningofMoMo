import torch

# 常用量
# x = torch.arange(3,dtype = torch.float32)
A = torch.arange(6,dtype = torch.float32).reshape(2,3)
images = torch.rand(256,1,28,28)
X = images.reshape(256,-1)

# 标量、向量、矩阵和张量
'''
# 标量
x = torch.tensor(3.0)
print(x,x.shape)
# 向量
x = torch.arange(3,dtype = torch.float32)
print(x,x[2])
print(len(x),x.shape)
# 矩阵
A = torch.arange(6,dtype = torch.float32).reshape(2,3)
print(A,A.T)
S = torch.tensor([[2.0,1.0],[1.0,2.0]])
print((S == S.T).all())
# 高阶张量
images = torch.rand(256,1,28,28)
X = images.reshape(256,-1)
print(images.shape,X.shape)
'''

# 按元素运算与归约
'''
A = torch.arange(6,dtype = torch.float32).reshape(2,3)
# print(A*A)
# print(A.sum(),A.sum(axis = 0),A.sum(axis = 1))
sum_A = A.sum(axis = 1, keepdim = True)
print(sum_A,sum_A.shape)
print(A/sum_A)
images = torch.rand(256,1,28,28)
X = images.reshape(256,-1)
col_means = X.mean(axis=0)
row_means = X.mean(axis=1, keepdims=True)
print(col_means.shape, row_means.shape, (X - row_means).shape)
'''

# 乘积
'''
y = torch.ones(3)
# print(x,y,torch.dot(x,y))
# print(x*y)
# print(A.shape,x.shape,A @ x)
B = torch.ones(3,4)

# W = 0.01 * torch.randn(784,10)
# b = torch.zeros(10)
# O = X @ W + b
# print(O.shape,O.argmax(dim = 1).shape)

As = torch.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                           # B is broadcast across the batch
print(C.shape, (torch.einsum('bil,lj->bij', As, B) == C).all())
print(C)
'''

# 范数
'''
def cosine(x, y):
    return torch.dot(x, y) / (torch.linalg.vector_norm(x) *
                              torch.linalg.vector_norm(y))

# x, y = torch.tensor([1.0, 1, 1, 1]), torch.tensor([1.0, 1, 1, -1])
# print(cosine(x, y), cosine(2 * x, y), torch.acos(cosine(x, y)))

x = torch.tensor([3.0, -4.0])
print(torch.linalg.vector_norm(x), torch.abs(x).sum())
print(torch.linalg.matrix_norm(torch.ones(4, 9)))
'''

# 特征向量与特征值
'''
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
# eigenvalues, eigenvectors = torch.linalg.eigh(S)
# eigenvalues, eigenvectors
norm = torch.linalg.vector_norm
v = torch.tensor([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = norm(v) / norm(v_prev)
print(growth, v / norm(v))
M = torch.tensor([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
print(torch.linalg.vector_norm(V, dim=0))
'''
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
A = torch.tensor([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = torch.linalg.svdvals
print(svdvals(S), svdvals(A), torch.linalg.eigvalsh(A.T @ A).sqrt(),
 torch.linalg.matrix_rank(A))