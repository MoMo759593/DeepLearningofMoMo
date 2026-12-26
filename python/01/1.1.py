import torch

x = torch.arange(12,dtype = torch.float32)
X = x.reshape(3,4)
print(X)
images = torch.randint(0,256,(256,1,28,28),dtype = torch.uint8)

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