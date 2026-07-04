#!/usr/bin/env python3

import torch
import argparse

def tensor_allclose(obj1, obj2, rtol=1e-5, atol=1e-8):
    if isinstance(obj1, torch.Tensor) and isinstance(obj2, torch.Tensor):
        return torch.allclose(obj1, obj2, rtol=rtol, atol=atol)
    else:
        raise ValueError("对象不是张量")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="检查两个 .pt 文件 (PyTorch) 是否接近")
    parser.add_argument("path1", help="第一个 pt 文件")
    parser.add_argument("path2", help="第二个 pt 文件")
    parser.add_argument("--rtol", type=float, default=1e-5, help="相对误差")
    parser.add_argument("--atol", type=float, default=1e-8, help="绝对误差")
    args = parser.parse_args()

    # 读取两个 .pt
    t1 = torch.load(args.path1, map_location="cpu")
    t2 = torch.load(args.path2, map_location="cpu")

    if tensor_allclose(t1, t2, rtol=args.rtol, atol=args.atol):
        print("✅ 两个 .pt 文件里的张量接近")
    else:
        print("❌ 两个 .pt 文件里的张量不接近")
