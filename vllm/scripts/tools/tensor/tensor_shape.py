
import torch
import sys

def main(file_path: str):
    # 加载文件
    obj = torch.load(file_path, map_location="cpu")

    if isinstance(obj, torch.Tensor):
        print("This is a tensor.")
        print("Shape:", obj.shape)
    elif isinstance(obj, dict):
        print("This is a dict. Keys and tensor shapes:")
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}")
            else:
                print(f"{k}: type {type(v)} (not a tensor)")
    else:
        print("Loaded object type:", type(obj))
        # 如果是 list 或其他结构，也可能包含张量
        if isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, torch.Tensor):
                    print(f"[{i}]: {v.shape}")
                else:
                    print(f"[{i}]: type {type(v)}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <path_to_pt_file>")
    else:
        main(sys.argv[1])
