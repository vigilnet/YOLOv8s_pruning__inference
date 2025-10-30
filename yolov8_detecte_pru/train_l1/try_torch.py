# 创建一个测试文件 test_pytorch.py
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# 测试 nn 模块导入
try:
    from torch.nn import nn
    print("Successfully imported nn from torch.nn")
except ImportError as e:
    print(f"Import error: {e}")