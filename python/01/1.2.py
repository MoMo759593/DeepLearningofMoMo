import os
import pandas as pd
import torch

# 常用数据
data_file = os.path.join('data', 'house_tiny.csv')
data = pd.read_csv(data_file)
# inputs = data.iloc[:,:3]

# 加载和检查
# 创建实验数据
# 此处修改了os.path.join()的参数，让其不会返回上级文件夹
"""
os.makedirs(os.path.join('data'), exist_ok=True)
data_file = os.path.join('data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('''NumRooms,RoofType,Area,Price
3,Slate,1500,210000
,Tile,2100,290000
2,,850,127500
4,Slate,1940,258000
,,1200,168000
3,Tile,1650,225000
5,Slate,2600,375000
2,,900,142000
,Tile,1750,240000
4,,2050,295000''')
"""
'''
data_file = os.path.join('data', 'house_tiny.csv')
data = pd.read_csv(data_file)
# print(data)
# print(data.info())
# print(data.describe())
inputs, targets = data.iloc[:,:3], data.iloc[:,3]
print(list(inputs.columns), targets.name)
'''

# 清洗与编码
inputs, targets = data.iloc[:,:3], data.iloc[:,3]
# print(inputs.isna().sum())
# print(len(inputs.dropna()),len(inputs))
inputs = inputs.fillna(inputs.mean(numeric_only = True))
inputs = pd.get_dummies(inputs,dummy_na = True,dtype = float)
# print(inputs)

# 缩放与转化
numerical = ['NumRooms', 'Area']
mu, sigma = inputs[numerical].mean(), inputs[numerical].std()
inputs[numerical] = (inputs[numerical] - mu) / sigma
# print(inputs)
X = torch.tensor(inputs.to_numpy(dtype='float32'))
y = torch.tensor(targets.to_numpy(dtype='float32'))
print(X.shape, X.dtype, y.shape, y.dtype)