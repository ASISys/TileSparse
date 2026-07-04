import sys
from pathlib import Path
from utils.config import Config, GenerationConfig, SparseMethod, RequestConfig
from utils.pipeline import Pipeline

if __name__ == "__main__":
    current_dir = Path(__file__).parent

    # LLM Generation Configuration
    generation_config_v3 = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        cuda_visible_devices="0,1,2,3,4,5,6,7",
        data_parallel_size=8,
        tilesparse_mode="plain",
        attention_dump="1",
        raw_data_dir=str(current_dir / ".local" / "dump_v3" / "raw_dump"),
        enable_warmup=False,
    )

    # Sparse Methods to Test
    sparse_methods = [
        # Full attention baseline
        SparseMethod(
            name="full",
            token_budget=None,
            key_top_count=None,
            critical_top_count=None,
            ambient_head_count=None,
        ),
        # Example sparse configuration
        # SparseMethod(
        #     name="sparse_256",
        #     token_budget=256,
        #     key_top_count=256,
        #     critical_top_count=64,
        #     ambient_head_count=64,
        # ),
    ]

    # Test Prompts
    prompts = ["Q:DeepSeek 是什么？A:"]

    # Request Configuration
    request_configs = [
        RequestConfig(
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            seed=42,
        )
    ]

    with open(current_dir / "utils/long_prompt.txt", "r", encoding="utf-8") as f:
        long_prompt = f.readline().strip()
        prompts = [long_prompt]

    # Main Configuration
    config = Config(
        generation_config=generation_config_v3,
        sparse_methods=sparse_methods,
        prompts=prompts,
        request_configs=request_configs,
        output_dir=current_dir / ".local" / "dump_v3",
        pipeline_stages=[
            "run",
            "post_process",
            "plot",
        ],
    )

    # Execute Pipeline
    # dp_rank=0 表示处理 dp_0 目录的数据（默认值）
    # 如果使用了多个 DP，可以指定不同的 dp_rank
    Pipeline(config, dp_rank=0).execute()
