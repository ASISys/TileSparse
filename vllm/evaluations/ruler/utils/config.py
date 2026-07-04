import os
import sys
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from .tasks_impl import (
    TaskConfig,
    NIAHTaskConfig,
    VariableTrackingTaskConfig,
    CommonWordsExtractionTaskConfig,
    FreqWordsExtractionTaskConfig,
    score,
)

# 引入 LLM Generator
evaluation_root = Path(__file__).resolve().parents[2]
ruler_dir = Path(__file__).resolve().parents[1]
if str(evaluation_root) not in sys.path:
    sys.path.insert(0, str(evaluation_root))

from llm_generator.generation_config import (
    GenerationConfig,
    RequestConfig,
    SparseMethod,
)


@dataclass
class Config:
    # LLM 生成配置
    generation_config: GenerationConfig
    # 稀疏方法配置
    sparse_methods: list[SparseMethod]
    # 任务配置
    task_configs: list[TaskConfig]
    num_samples: int = 100
    sample_length: int = 16384

    # 路径配置
    dataset_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RULER_DATA_DIR", "~/dataset/ruler")
        ).expanduser().resolve()
    )
    output_dir: Path = ruler_dir / ".local"

    # pipeline config
    pipeline_stages: list[str] = field(
        default_factory=lambda: ["run", "post_processed", "plot"]
    )

    @property
    def run_path(self) -> Path:
        return self.output_dir / "run"

    @property
    def post_processed_path(self) -> Path:
        return self.output_dir / "post_processed"

    @property
    def plot_path(self) -> Path:
        return self.output_dir / "plot"

    def __post_init__(self):
        self.prepare_dataset()

        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def prepare_dataset(self):
        # 为每个任务配置模型名称和最大长度
        for task_config in self.task_configs:
            task_config.model_name = self.generation_config.model
            task_config.max_seq_length = self.sample_length

        # 多进程生成数据集
        max_workers = min(len(self.task_configs), int((os.cpu_count() or 1) * 0.6))

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(task_config.ensure_dataset)
                for task_config in self.task_configs
            ]

            # 等待所有任务完成（可选：添加进度显示）
            for future in as_completed(futures):
                try:
                    future.result()  # 获取结果，如果有异常会抛出
                except Exception as e:
                    print(f"Error generating dataset: {e}")

        if len(sys.argv) > 1 and sys.argv[1] == "gen_dataset":
            exit(0)

    def to_stage_specific_path(
        self, stage: str, sparse_method: SparseMethod, task_name: str
    ) -> Path:
        match stage:
            case "run":
                path = self.run_path / sparse_method.name / f"{task_name}.json"
            case "post_processed":
                path = (
                    self.post_processed_path / sparse_method.name / f"{task_name}.json"
                )
            case "plot":
                path = self.plot_path / sparse_method.name / f"{task_name}.pdf"
            case _:
                raise ValueError(f"Unknown stage name: {stage}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@dataclass
class Request:
    prompt: str
    references: list[str]
    task_name: str


@dataclass
class Response:
    output: str
    references: list[str]
    task_name: str
    score: float | None = None


def cal_key_top_count(
    token_budget, critical_top_count, ambient_head_count, total_head_count=128
):
    return (
        int((token_budget - critical_top_count) / (ambient_head_count / total_head_count))
        + critical_top_count
    )


def round_up(x, base) -> int:
    return int((x + base - 1) // base) * base
