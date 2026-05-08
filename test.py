import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 创建测试张量
x = torch.randn(1000, 1000).to(device)
y = torch.randn(1000, 1000).to(device)

# GPU 矩阵运算
z = torch.matmul(x, y)
print(f"运算完成，结果形状: {z.shape}")
print(f"结果在GPU上: {z.is_cuda}")
