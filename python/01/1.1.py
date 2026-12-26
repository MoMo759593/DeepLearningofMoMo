import torch

# 常用数据
'''
# x = torch.arange(12,dtype = torch.float32)
# X = x.reshape(3,4)
# print(X)
# images = torch.randint(0,256,(256,1,28,28),dtype = torch.uint8)
# X = torch.arange(12,dtype = torch.float32).reshape(3,4)
# Y = torch.tensor([[2.0,1,4,3],[1,2,3,4],[4,3,2,1]])
'''

# 创建张量
'''
# 查看张量x、x的长度、x的形状
print(x)
print(x.numel())
print(x.shape)
'''
'''
# 初始值
# 构造全0或1张量、随机张量
print(torch.zeros((2,3,4)))
print(torch.randn(3,4))
# 种子
torch.manual_seed(42)
a = torch.randn(3)
b = torch.randn(3)
torch.manual_seed(42)
c = torch.randn(3)
print(a,b,c)
test = torch.tensor([
    [2,1,4,3],
    [1,2,3,4],
    [4,3,2,1]
])
print(test)
print(images.shape,images.dtype)
'''

# 改变形状和索引
'''
print(X)
print(images.reshape(256,-1).shape)
image = images[0]
print(image[None].shape,image.squeeze(0).shape)
print(images.permute(0,2,3,1).shape,X.reshape(4,3),X.T)
'''
'''
print(X[-1])
print(X[1:3])
print(images[0].shape)
print(images[:32].shape)
print(images[:,0,14,14].shape)
rows, cols = torch.arange(3), torch.tensor([3,0,2])
print(X[rows,cols])
mask = (X > 2) & (X < 8)
print(X[mask])
print(torch.where(mask,X,0))
X[1,2] = 17
print(X)
print(x)
X[:2,:] = 12
print(X)
'''

# 运算
'''
x = torch.tensor([1.0,2,4,8])
y = torch.tensor([2.0,2,2,2])
# print(x+y,x-y,x*y,x/y,x**y)
# print(torch.exp(x))
scaled = images / 255
print(scaled.dtype,
      images[0,0,0,:4],
      scaled[0,0,0,:4],
      sep = '\n')
print(x == y)
print(x.sum(),(x == y).sum())
X = torch.arange(12,dtype = torch.float32).reshape(3,4)
v = torch.tensor([100.0,200,300,400])
print(X + v)
a = torch.arange(3).reshape(3,1)
b = torch.arange(2).reshape(1,2)
print(a,b)
print(a + b)
try:
    print(torch.ones((3,2))+torch.ones((2,3)))
except Exception as e:
    print(e)
X = torch.arange(12,dtype = torch.float32).reshape(3,4)
Y = torch.tensor([[2.0,1,4,3],[1,2,3,4],[4,3,2,1]])
print(torch.cat((X,Y),dim = 0),torch.cat((X,Y),dim = 1))
print(torch.stack((X,Y)).shape,torch.stack((X,Y),dim = 2).shape)
'''

# 内存与类型转换
'''
X = torch.arange(12,dtype = torch.float32).reshape(3,4)
Y = torch.tensor([[2.0,1,4,3],[1,2,3,4],[4,3,2,1]])
before = id(Y)
Y = Y + X
print(id(Y) == before)
Z = torch.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
print(id(Z) == before)
before = id(X)
X += Y
id(X) == before
'''
'''
A = X.numpy()
B = torch.from_numpy(A)
print(type(A),type(B))
A[0, 0] = 100  
print(X[0, 0], B[0, 0])
a = torch.tensor(3.5)
print(a, a.item(), float(a), int(a))
'''
