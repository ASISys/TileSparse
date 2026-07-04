from pathlib import Path
from utils.config import Config, GenerationConfig, SparseMethod
from utils.config import round_up
from utils.pipeline import Pipeline

if __name__ == "__main__":

    generation_config = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        data_parallel_size=8,
        max_model_len=131072,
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
        for x in [128, 256, 512, 1024]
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
        for x in [128, 256, 512, 1024]
    ]
    sparse_methods = full_methods + k_sparse_methods + qk_sparse_methods

    longbench_config = Config(
        generation_config=generation_config,
        sparse_methods=sparse_methods,
        datasets=[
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
        ],
        samples_per_dataset=200,
        output_dir=Path(__file__).parent / ".local" / Path(__file__).stem,
        pipeline_stages=[
            "run",
            "post_processed",
            "plot",
        ],
    )

    Pipeline(longbench_config).execute()
