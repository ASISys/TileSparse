import json
from pathlib import Path
from matplotlib import pyplot as plt
import os
import re
from tqdm import tqdm

from .config import Config


class Plotter:
    def __init__(self, config: Config, dp_rank: int = 0):
        """
        Initialize Plotter.

        Args:
            config: Configuration object
            dp_rank: Data parallel rank to process (default: 0)
        """
        self.config = config
        self.dp_rank = dp_rank

    def plot(self) -> None:
        """
        绘制 attention dump 数据的图表。
        处理指定 dp_rank 目录中的数据。
        """
        # 处理 raw_data_dir，如果是 dump_{run_id} 这种目录，则取最大的 dump_digit 目录
        raw_data_dir = self.get_latest_dump_dir(self.config.raw_data_dir)

        # 获取指定 dp_rank 的所有 batch 路径
        batch_paths = self.get_all_batch_paths_for_dp(raw_data_dir, self.dp_rank)

        if not batch_paths:
            print(f"Warning: No batch directories found for dp_{self.dp_rank} in {raw_data_dir}")
            return

        print(f"Plotting {len(batch_paths)} batches for dp_{self.dp_rank}")

        for batch_path in tqdm(batch_paths, desc=f"Plotting dp_{self.dp_rank} bar figures"):
            self.plot_bar(batch_path)

        for batch_path in tqdm(batch_paths, desc=f"Plotting dp_{self.dp_rank} CDF figures"):
            self.plot_cdf(batch_path)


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

    def plot_bar(self, path: str) -> None:
        """
        绘制 bar 图。
        从 processed 目录的 batch/dp_{rank} 中读取 bar_data.json。

        Args:
            path: batch 目录路径（在 raw_dump 中）
        """
        batch_path = Path(path)
        dp_dir = batch_path / f"dp_{self.dp_rank}"

        # 从 processed 目录读取数据
        processed_dp_dir = self._get_processed_path(dp_dir)
        bar_data_file = processed_dp_dir / "bar_data.json"

        if not bar_data_file.exists():
            print(f"Warning: bar_data.json not found in {processed_dp_dir}, skipping")
            return

        with open(bar_data_file, "r") as f:
            data = json.load(f)

        bin_edges = data["bin_edges"]
        counts = data["counts"]

        fig, ax = plt.subplots(figsize=(10, 6))
        bin_centers = [
            (bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(counts))
        ]
        bin_widths = [bin_edges[i + 1] - bin_edges[i] for i in range(len(counts))]

        ax.bar(bin_centers, counts, width=bin_widths, edgecolor="black", alpha=0.7)
        ax.set_xlabel("Q-head Ratio")
        ax.set_ylabel("Count")
        ax.set_title(f"Attention Head Distribution - {batch_path.name}/dp_{self.dp_rank}")
        ax.grid(True, alpha=0.3)

        # 保存在 processed 目录中
        output_path = processed_dp_dir / "bar_fig.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def plot_cdf(self, path: str) -> None:
        """
        绘制 CDF 图。
        从 processed 目录的 batch/dp_{rank} 中读取 cdf_data.json。

        Args:
            path: batch 目录路径（在 raw_dump 中）
        """
        batch_path = Path(path)
        dp_dir = batch_path / f"dp_{self.dp_rank}"

        # 从 processed 目录读取数据
        processed_dp_dir = self._get_processed_path(dp_dir)
        cdf_data_file = processed_dp_dir / "cdf_data.json"

        if not cdf_data_file.exists():
            print(f"Warning: cdf_data.json not found in {processed_dp_dir}, skipping")
            return

        with open(cdf_data_file, "r") as f:
            data = json.load(f)

        fig, ax = plt.subplots(figsize=(12, 8))

        for line_data in data["lines"]:
            k_index = line_data["k_index"]
            total_weight = line_data["total_weight"]
            x = line_data["x"]
            y = line_data["y"]

            ax.plot(x, y, label=f"k={k_index} (w={total_weight:.4f})", alpha=0.7)

        ax.set_xlabel("Q-head Ratio")
        ax.set_ylabel("CDF")
        ax.set_title(f"Cumulative Distribution Function - {batch_path.name}/dp_{self.dp_rank}")
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize="small")

        # 保存在 processed 目录中
        output_path = processed_dp_dir / "cdf_fig.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    config = Config()
    plotter = Plotter(config)
    plotter.plot()
