import os
import sys
import json
from dataclasses import dataclass, replace, field
from pathlib import Path
from typing import Optional

# 引入 LLM Generator
evaluations_dir = Path(__file__).resolve().parents[2]
longbench_dir = Path(__file__).resolve().parents[1]
if str(evaluations_dir) not in sys.path:
    sys.path.insert(0, str(evaluations_dir))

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
    sparse_methods: list[SparseMethod] = field(default_factory=lambda: [SparseMethod()])
    # 任务配置
    datasets: list[str] = field(
        default_factory=lambda: [
            ##### single-doc qa #####
            "narrativeqa",
            "qasper",
            "multifieldqa_en",
            "multifieldqa_zh",
            ##### multi-doc qa #####
            "hotpotqa",
            "2wikimqa",
            "musique",
            "dureader",
            ##### summarization #####
            "gov_report",
            "qmsum",
            "multi_news",
            "vcsum",
            ##### few shot learning #####
            "triviaqa",
            "samsum",
            "trec",
            "lsht",
            ##### synthetic #####
            "passage_count",
            "passage_retrieval_en",
            "passage_retrieval_zh",
            ##### code #####
            "lcc",
            "repobench-p",
        ]
    )
    samples_per_dataset: int = 1024

    # 随机采样配置
    use_random_sample: bool = True  # 是否使用随机采样（从每个 domain 中随机选取 samples_per_dataset 个样本）
    random_seed: int = 42  # 随机种子，确保每次采样结果一致

    # path config
    dataset_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("LONGBENCH_DATA_DIR", "~/dataset/longbench")
        ).expanduser().resolve()
    )
    dataset2prompt_path: Path = (
        longbench_dir / "utils" / "LongBench" / "config" / "dataset2prompt.json"
    )
    dataset2maxlen_path: Path = (
        longbench_dir / "utils" / "LongBench" / "config" / "dataset2maxlen.json"
    )
    output_dir: Path = longbench_dir / ".local"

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

    def to_stage_specific_path(self, dataset: str, sparse_method: SparseMethod, stage_name: str) -> Path:
        match stage_name:
            case "run":
                path = self.run_path / sparse_method.name / f"{dataset}.json"
            case "post_processed":
                path = self.post_processed_path / sparse_method.name / f"{dataset}.json"
            case "plot":
                path = self.plot_path / sparse_method.name / f"{dataset}.pdf"
            case _:
                raise ValueError(f"Unknown stage name: {stage_name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def get_max_len(self, dataset: str) -> int:
        with open(self.dataset2maxlen_path, "r", encoding="utf-8") as f:
            dataset2maxlen = json.load(f)
        return dataset2maxlen[dataset]

    def get_prompt_format(self, dataset: str) -> str:
        with open(self.dataset2prompt_path, "r", encoding="utf-8") as f:
            dataset2prompt = json.load(f)
        return dataset2prompt[dataset]


@dataclass
class Request:
    dataset_name: str
    prompt: str
    answers: str | list[str]
    all_classes: list[str]
    length: int


@dataclass
class Response:
    dataset_name: str
    output: str
    answers: str | list[str]
    all_classes: list[str]
    length: int
    score: Optional[float] = None


def round_up(x, base) -> int:
    return int((x + base - 1) // base) * base
