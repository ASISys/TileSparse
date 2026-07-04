import sys
from pathlib import Path
from utils.config import Config, GenerationConfig, SparseMethod
from utils.config import (
    TaskConfig,
    NIAHTaskConfig,
    VariableTrackingTaskConfig,
    CommonWordsExtractionTaskConfig,
    FreqWordsExtractionTaskConfig,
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
            token_budget=None,
            key_top_count=None,
            critical_top_count=None,
            ambient_head_count=None,
        ),
        SparseMethod(
            token_budget=1024,
            key_top_count=1024,
            critical_top_count=1024,
            ambient_head_count=None,
        ),
        SparseMethod(
            token_budget=1024,
            autotuner_enabled=True,
            ambient_head_count_options=[80, 96, 112],
            critical_top_count_options=[64, 128, 192, 256, 384, 512],
        ),
        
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

    task_configs_fwe: list[TaskConfig] = [
        FreqWordsExtractionTaskConfig(
            alpha=x * 0.1,
        )
        for x in range(25, 40, 5)
    ]

    task_configs_vt: list[TaskConfig] = [
        VariableTrackingTaskConfig(
            num_chains=x,
            num_hops=4,
        )
        for x in range(1, 4, 1)
    ]
    
    task_configs_cwe: list[TaskConfig] = [
        CommonWordsExtractionTaskConfig(
            freq_cw=30,
            freq_ucw=3,
            num_cw=5,
        )
    ]

    task_configs = task_configs_cwe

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
