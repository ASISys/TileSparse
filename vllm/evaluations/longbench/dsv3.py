from pathlib import Path
from utils.config import Config, GenerationConfig, SparseMethod
from utils.pipeline import Pipeline

if __name__ == "__main__":

    generation_config = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        data_parallel_size=8,
        max_model_len=None,
    )
    sparse_methods = [
        SparseMethod(  # Full
            key_top_count=None,
            critical_top_count=None,
            ambient_head_count=None,
        ),
        SparseMethod(  # K 256
            token_budget=256,
            key_top_count=256,
            critical_top_count=256,
            ambient_head_count=None,
        ),
        SparseMethod(  # QK 256
            token_budget=256,
            autotuner_enabled=True,
            ambient_head_count_options=[64, 80, 96, 112],
            critical_top_count_options=[32, 64, 96, 128, 160, 192, 224, 256],
        ),
    ]
    # sparse_methods = [
    #     # Full attention
    #     SparseMethod(
    #         key_top_count=None,
    #         critical_top_count=None,
    #         ambient_head_count=None,
    #     ),
    #     # K only sparsification
    #     SparseMethod(
    #         key_top_count=6554,  # 40% of 16384
    #         critical_top_count=6554,
    #         ambient_head_count=None,
    #     ),
    #     SparseMethod(
    #         key_top_count=4915,  # 30% of 16384
    #         critical_top_count=4915,
    #         ambient_head_count=None,
    #     ),
    #     SparseMethod(
    #         key_top_count=3277,  # 20% of 16384
    #         critical_top_count=3277,
    #         ambient_head_count=None,
    #     ),
    #     # QK sparsification: 10% critical, 80% heads
    #     SparseMethod(
    #         key_top_count=6554,  # 40% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=64,  # 80% of 80 heads
    #     ),
    #     SparseMethod(
    #         key_top_count=4915,  # 30% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=64,  # 80% of 80 heads
    #     ),
    #     SparseMethod(
    #         key_top_count=3277,  # 20% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=64,  # 80% of 80 heads
    #     ),
    #     # QK sparsification: 10% critical, 60% heads
    #     SparseMethod(
    #         key_top_count=6554,  # 40% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=48,  # 60% of 80 heads
    #     ),
    #     SparseMethod(
    #         key_top_count=4915,  # 30% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=48,  # 60% of 80 heads
    #     ),
    #     SparseMethod(
    #         key_top_count=3277,  # 20% of 16384
    #         critical_top_count=1638,  # 10% of 16384
    #         ambient_head_count=48,  # 60% of 80 heads
    #     ),
    # ]

    longbench_config = Config(
        generation_config=generation_config,
        sparse_methods=sparse_methods,
        datasets=[
            ##### single-doc qa #####
            # "narrativeqa",
            # "qasper",
            # "multifieldqa_en",
            # "multifieldqa_zh",
            ##### multi-doc qa #####
            "hotpotqa",
            # "2wikimqa",
            # "musique",
            "dureader",
            ##### summarization #####
            # "gov_report",
            # "qmsum",
            # "multi_news",
            # "vcsum",
            ##### few shot learning #####
            # "triviaqa",
            # "samsum",
            # "trec",
            # "lsht",
            ##### synthetic #####
            # "passage_count",
            # "passage_retrieval_en",
            # "passage_retrieval_zh",
            ##### code #####
            # "lcc",
            # "repobench-p",
        ],
        samples_per_dataset=100,
        output_dir=Path(__file__).parent / ".local" / Path(__file__).stem,
        pipeline_stages=[
            "run",
            "post_processed",
            "plot",
        ],
    )

    Pipeline(longbench_config).execute()
