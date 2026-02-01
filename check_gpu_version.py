import torch

# 1. 查看 PyTorch 编译时使用的 CUDA 版本
print(torch.version.cuda)

# 2. 查看显卡是否可用
print(torch.cuda.is_available())

# 3. 查看当前显卡对应的 ID 和名称（可选）
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
