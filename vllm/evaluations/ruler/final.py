#!/usr/bin/env python3
# ruler 版本最终实验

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
from utils.config import round_up
from utils.pipeline import Pipeline

if __name__ == "__main__":

    generation_config = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        data_parallel_size=8,
        max_model_len=32768,
    )

    full_methods = [
        SparseMethod(
            token_budget=None,
            key_top_count=None,
            critical_top_count=None,
            ambient_head_count=None,
        )
    ]
    k_sparse_methods = [
        SparseMethod(
            token_budget=x,
            key_top_count=x,
            critical_top_count=x,
            ambient_head_count=None,
        )
        for x in range(256, 1536 + 1, 256)
    ]
    qk_sparse_methods = [
        SparseMethod(
            token_budget=x,
            autotuner_enabled=True,
            ambient_head_count_options=[80, 96, 112],
            critical_top_count_options=[
                round_up(x * critical_ratio / 100, 32)
                for critical_ratio in [12.5, 25, 37.5, 50, 75, 100]
            ],
        )
        for x in range(256, 1536 + 1, 256)
    ]
    sparse_methods = full_methods + k_sparse_methods + qk_sparse_methods

    task_configs_niah_v: list[TaskConfig] = [
        NIAHTaskConfig(
            type_haystack="essay",
            type_needle_k="words",
            type_needle_v="numbers",
            num_needle_k=1,
            num_needle_v=x,
            num_needle_q=1,
        )
        for x in range(5, 20, 5)
    ]
    task_configs_niah_q: list[TaskConfig] = [
        NIAHTaskConfig(
            type_haystack="essay",
            type_needle_k="words",
            type_needle_v="numbers",
            num_needle_k=1,
            num_needle_v=1,
            num_needle_q=x,
        )
        for x in range(5, 20, 5)
    ]

    task_configs_fwe: list[TaskConfig] = [
        FreqWordsExtractionTaskConfig(
            alpha=3.0,
        )
    ]

    task_configs_cwe: list[TaskConfig] = [
        CommonWordsExtractionTaskConfig(
            freq_cw=30,
            freq_ucw=3,
            num_cw=5,
        )
    ]
    task_configs_vt: list[TaskConfig] = [
        VariableTrackingTaskConfig(
            num_chains=2,
            num_hops=4,
        )
    ]
    task_configs = (
        task_configs_niah_v
        + task_configs_niah_q
        + task_configs_fwe
        + task_configs_vt
        + task_configs_cwe
    )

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
