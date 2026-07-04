import sys
from pathlib import Path
from utils.config import Config, GenerationConfig, SparseMethod
from utils.config import (
    TaskConfig,
    NIAHTaskConfig,
    VariableTrackingTaskConfig,
    CommonWordsExtractionTaskConfig,
    FreqWordsExtractionTaskConfig,
    cal_key_top_count,
)
from utils.pipeline import Pipeline

if __name__ == "__main__":

    generation_config = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        data_parallel_size=8,
        max_model_len=32768,
    )

    sparse_methods = [
        SparseMethod(
            token_budget=512,
            key_top_count=cal_key_top_count(512, critical, head),
            critical_top_count=critical,
            ambient_head_count=head,
        )
        for critical in [0, 32, 64, 96, 128, 256, 384, 512]
        for head in [80, 96, 112]
    ]

    task_configs_niah: list[TaskConfig] = [
        NIAHTaskConfig(
            type_haystack="essay",
            type_needle_k="words",
            type_needle_v="numbers",
            num_needle_k=1,
            num_needle_v=x,
            num_needle_q=1,
        )
        for x in range(15, 20, 5)
    ]
    task_configs = task_configs_niah

    config = Config(
        generation_config=generation_config,
        sparse_methods=sparse_methods,
        task_configs=task_configs,
        num_samples=100,
        output_dir=Path(__file__).parent / ".local" / Path(__file__).stem,
        pipeline_stages=[
            "run",
            "post_processed",
            "plot",
        ],
    )

    Pipeline(config).execute()
