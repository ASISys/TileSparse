
import json
from pathlib import Path
import torch
import numpy as np
import re
import os
from tqdm import tqdm

from .config import Config

class PostProcessor:
    def __init__(self, config: Config, dp_rank: int = 0):
        """
        Initialize PostProcessor.

        Args:
            config: Configuration object
            dp_rank: Data parallel rank to process (default: 0)
        """
        self.config = config
        self.dp_rank = dp_rank

    def process(self) -> None:
        """
        处理 attention dump 数据。
        由于使用 DP（数据并行），不再需要合并 TP 分量。
        直接处理指定 dp_rank 目录中的数据。
        """
        # 处理 raw_data_dir，如果是 dump_{run_id} 这种目录，则取最大的 dump_digit 目录
        raw_data_dir = self.get_latest_dump_dir(self.config.raw_data_dir)

        # 获取指定 dp_rank 的所有 batch 路径
        batch_paths = self.get_all_batch_paths_for_dp(raw_data_dir, self.dp_rank)

        if not batch_paths:
            print(f"Warning: No batch directories found for dp_{self.dp_rank} in {raw_data_dir}")
            return

        print(f"Processing {len(batch_paths)} batches for dp_{self.dp_rank}")

        # 直接处理每个 batch 的数据
        for batch_path in tqdm(batch_paths, desc=f"Processing dp_{self.dp_rank} bar data"):
            self.process_bar_data(
                batch_path, self.config.threshold, self.config.num_bars
            )

        for batch_path in tqdm(batch_paths, desc=f"Processing dp_{self.dp_rank} CDF data"):
            self.process_cdf_data(batch_path, self.config.num_cdf_lines)

    def get_latest_dump_dir(self, path: str) -> str:
        # 如果当前目录中包含多个 dump_{digit} 目录，返回编号最大的那个, 否则返回自身
        # 查找所有 dump_{digit} 目录
        pattern = re.compile(r'^dump_(\d+)$')
        dump_dirs = []
        
        for item in os.listdir(path):
            if os.path.isdir(os.path.join(path, item)):
                match = pattern.match(item)
                if match:
                    dump_dirs.append((int(match.group(1)), item))
        
        # 如果找到了 dump 目录，返回编号最大的；否则返回原路径
        if dump_dirs:
            latest = max(dump_dirs)[1]
            return os.path.join(path, latest)
        
        return path

    def _get_processed_path(self, raw_path: Path) -> Path:
        """
        将 raw_dump 路径转换为 processed 路径。

        例如：
        raw_dump/dump_1/step_xxx/layer_xx/batch_0/dp_0
        → processed/dump_1/step_xxx/layer_xx/batch_0/dp_0

        Args:
            raw_path: raw_dump 中的路径

        Returns:
            processed 目录中的对应路径
        """
        # 获取 raw_data_dir 的父目录（即 .local/dump_v3）
        base_dir = Path(self.config.raw_data_dir).parent

        # 将路径转换为相对于 raw_data_dir 的相对路径
        try:
            relative_path = raw_path.relative_to(self.config.raw_data_dir)
        except ValueError:
            # 如果路径不在 raw_data_dir 下，直接返回原路径
            print(f"Warning: Path {raw_path} is not under {self.config.raw_data_dir}")
            return raw_path

        # 构建 processed 目录中的对应路径
        processed_path = base_dir / "processed" / relative_path

        return processed_path

    def get_all_batch_paths_for_dp(self, path: str, dp_rank: int) -> list[str]:
        """
        递归查找包含指定 dp_rank 的所有 batch 目录。
        目录结构: batch_x/dp_0/attention_weights.pt
        因此需要返回所有包含 dp_{rank} 子目录的 batch 目录。

        Args:
            path: 原始数据目录路径（例如 dump_1）
            dp_rank: 数据并行 rank

        Returns:
            batch 目录路径列表（batch 目录，不是 dp 目录）
        """
        base_path = Path(path)

        # 递归查找所有 dp_{rank} 目录
        dp_dirs = list(base_path.rglob(f"dp_{dp_rank}"))

        if not dp_dirs:
            print(f"Warning: No dp_{dp_rank} directories found in {path}")
            return []

        print(f"Found {len(dp_dirs)} dp_{dp_rank} directories")

        # 获取所有 dp_{rank} 目录的父目录（即 batch 目录）
        batch_dirs = [dp_dir.parent for dp_dir in dp_dirs]

        # 去重并排序
        batch_paths = sorted(set(str(d) for d in batch_dirs))

        return batch_paths

    def process_bar_data(self, path: str, threshold: float, num_bars: int) -> None:
        """
        处理 bar 数据。
        从 raw_dump 的 batch/dp_{rank} 目录中读取 attention_weights.pt。
        结果保存到 processed 目录的对应路径。

        Args:
            path: batch 目录路径（在 raw_dump 中）
            threshold: 累积权重阈值
            num_bars: 直方图桶数
        """
        batch_path = Path(path)
        dp_dir = batch_path / f"dp_{self.dp_rank}"
        attn_weights_file = dp_dir / "attention_weights.pt"

        if not attn_weights_file.exists():
            print(f"Warning: attention_weights.pt not found in {dp_dir}, skipping")
            return

        weights = torch.load(attn_weights_file, weights_only=True)
        assert weights.shape[0] == 1, f"Expected batch size 1, got {weights.shape[0]}"
        weights = weights.squeeze(0)

        num_q_heads, num_k = weights.shape
        q_head_ratios = []

        for k_idx in range(num_k):
            k_weights = weights[:, k_idx]
            sorted_weights, _ = torch.sort(k_weights, descending=True)
            cumsum = torch.cumsum(sorted_weights, dim=0)
            num_heads_needed = (cumsum >= cumsum[-1] * threshold).nonzero(
                as_tuple=True
            )[0]

            if len(num_heads_needed) > 0:
                ratio = (num_heads_needed[0].item() + 1) / num_q_heads
            else:
                ratio = 1.0

            q_head_ratios.append(ratio)

        hist, bin_edges = np.histogram(q_head_ratios, bins=num_bars, range=(0, 1))

        bar_data = {
            "bin_edges": bin_edges.tolist(),
            "counts": hist.tolist(),
            "num_bars": num_bars,
            "threshold": threshold,
        }

        # 计算 processed 目录中的对应路径
        processed_dp_dir = self._get_processed_path(dp_dir)
        processed_dp_dir.mkdir(parents=True, exist_ok=True)

        output_file = processed_dp_dir / "bar_data.json"
        with open(output_file, "w") as f:
            json.dump(bar_data, f, indent=2)

    def process_cdf_data(self, path: str, num_lines: int) -> None:
        """
        处理 CDF 数据。
        从 raw_dump 的 batch/dp_{rank} 目录中读取 attention_weights.pt。
        结果保存到 processed 目录的对应路径。

        Args:
            path: batch 目录路径（在 raw_dump 中）
            num_lines: 绘制的 CDF 曲线数量（top-k 个 token）
        """
        batch_path = Path(path)
        dp_dir = batch_path / f"dp_{self.dp_rank}"
        attn_weights_file = dp_dir / "attention_weights.pt"

        if not attn_weights_file.exists():
            print(f"Warning: attention_weights.pt not found in {dp_dir}, skipping")
            return

        weights = torch.load(attn_weights_file, weights_only=True)
        assert weights.shape[0] == 1, f"Expected batch size 1, got {weights.shape[0]}"
        weights = weights.squeeze(0)

        num_q_heads, num_k = weights.shape
        k_total_weights = weights.sum(dim=0)
        top_k_indices = torch.argsort(k_total_weights, descending=True)[:num_lines]

        cdf_lines = []
        for k_idx in top_k_indices:
            k_weights = weights[:, k_idx]
            sorted_weights, _ = torch.sort(k_weights, descending=True)
            cumsum = torch.cumsum(sorted_weights, dim=0)
            total = cumsum[-1].item()

            if total > 0:
                cumsum_ratio = (cumsum / total).tolist()
            else:
                cumsum_ratio = [0.0] * num_q_heads

            q_head_ratios = [(i + 1) / num_q_heads for i in range(num_q_heads)]

            cdf_lines.append(
                {
                    "k_index": k_idx.item(),
                    "total_weight": total,
                    "x": q_head_ratios,
                    "y": cumsum_ratio,
                }
            )

        cdf_data = {
            "num_lines": num_lines,
            "num_q_heads": num_q_heads,
            "lines": cdf_lines,
        }

        # 计算 processed 目录中的对应路径
        processed_dp_dir = self._get_processed_path(dp_dir)
        processed_dp_dir.mkdir(parents=True, exist_ok=True)

        output_file = processed_dp_dir / "cdf_data.json"
        with open(output_file, "w") as f:
            json.dump(cdf_data, f, indent=2)

if __name__ == "__main__":
    config = Config()
    processor = PostProcessor(config)
    processor.process()
