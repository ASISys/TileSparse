from .config import (
    Config,
    SparseMethod,
    Request,
    Response,
    RequestConfig,
)
from llm_generator.llm_generator import LLMGenerator
import json
from dataclasses import asdict
from transformers import AutoTokenizer
from tqdm import tqdm
import random


class Runner:
    def __init__(self, config: Config):
        self.config = config

    def run(self) -> None:
        self.llm = LLMGenerator(self.config.generation_config)

        # 预加载所有数据集（只加载一次）
        datasets_data = self.load_all_datasets()

        # 外层循环：数据集
        for dataset_name, (requests, request_configs) in tqdm(
            datasets_data.items(),
            desc="Datasets",
            position=0,
        ):
            prompts = [request.prompt for request in requests]

            # 内层循环：测试对象（sparse_methods）
            for sparse_method in self.config.sparse_methods:
                # 更新 sparse 配置
                self.llm.update_sparse_config(**asdict(sparse_method))

                print(
                    f"\n生成 {dataset_name} - {sparse_method.name} 的输出，共 {len(prompts)} 个请求\n",
                    flush=True,
                )
                outputs = self.llm.generate(prompts, request_configs)
                responses = [
                    Response(
                        request.dataset_name,
                        output,
                        request.answers,
                        request.all_classes,
                        request.length,
                    )
                    for request, output in zip(requests, outputs)
                ]
                self.save(dataset_name, sparse_method, responses)

            print(f"Finished {dataset_name}\n", flush=True)

        self.llm.close()

    def load_all_datasets(
        self,
    ) -> dict[str, tuple[list[Request], list[RequestConfig]]]:
        """
        预加载所有数据集，返回字典，键为数据集名称，值为该数据集的 requests 和 request_configs。
        """
        datasets_data = {}
        for dataset in tqdm(
            self.config.datasets,
            desc="Loading all datasets",
            position=0,
        ):
            requests = self.load_dataset(dataset)
            prompts = [request.prompt for request in requests]

            # 为每个数据集的每个请求创建对应的 RequestConfig
            max_len = self.config.get_max_len(dataset)
            request_configs = [RequestConfig(max_tokens=max_len) for _ in prompts]

            datasets_data[dataset] = (requests, request_configs)

        return datasets_data

    def load_dataset(self, dataset: str) -> list[Request]:
        dataset_path = self.config.dataset_path / f"{dataset}.jsonl"
        prompt_format = self.config.get_prompt_format(dataset)
        max_len = self.config.get_max_len(dataset)
        tokenizer = AutoTokenizer.from_pretrained(self.config.generation_config.model)

        # 读取 jsonl 文件
        requests = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 如果使用随机采样，先设置随机种子并打乱行顺序
        if self.config.use_random_sample:
            rng = random.Random(self.config.random_seed)
            rng.shuffle(lines)

        for line in lines:
            json_obj = json.loads(line.strip())

            # 载入数据集的字段
            prompt = prompt_format.format(**json_obj)
            answers = json_obj["answers"]
            all_classes = json_obj["all_classes"]
            length = json_obj["length"]

            # 筛选掉过长的请求
            if self.config.generation_config.max_model_len is not None:
                total_len = len(tokenizer(prompt).input_ids) + max_len
                if total_len > self.config.generation_config.max_model_len:
                    continue

            request = Request(dataset, prompt, answers, all_classes, length)
            requests.append(request)

            if len(requests) >= self.config.samples_per_dataset:
                break

        return requests

    def save(
        self,
        dataset: str,
        sparse_method: SparseMethod,
        responses: list[Response],
    ) -> None:
        path = self.config.to_stage_specific_path(dataset, sparse_method, "run")
        serialized_responses = [asdict(response) for response in responses]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serialized_responses, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {path}")
