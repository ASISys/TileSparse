from .config import Config, Request, Response, RequestConfig, SparseMethod, TaskConfig

from llm_generator.llm_generator import LLMGenerator
import json
from dataclasses import asdict
from tqdm import tqdm
from transformers import AutoTokenizer


class Runner:
    def __init__(self, config: Config):
        self.config = config

    def run(self) -> None:

        # 预加载所有数据集（只加载一次）
        datasets_data = self.load_all_datasets()

        self.llm = LLMGenerator(self.config.generation_config)

        # 外层循环：数据集
        for task_name, (requests, request_configs) in tqdm(
            datasets_data.items(),
            desc="Tasks",
            position=0,
        ):
            prompts = [request.prompt for request in requests]

            # 内层循环：测试对象（sparse_methods）
            for sparse_method in self.config.sparse_methods:
                # 更新 sparse 配置
                self.llm.update_sparse_config(**asdict(sparse_method))

                print(
                    f"\n生成 {task_name} - {sparse_method.name} 的输出，共 {len(prompts)} 个请求\n",
                    flush=True,
                )
                outputs = self.llm.generate(prompts, request_configs)
                responses = [
                    Response(
                        output=output,
                        references=request.references,
                        task_name=request.task_name,
                    )
                    for request, output in zip(requests, outputs)
                ]
                self.save(task_name, sparse_method, responses)

            print(f"Finished {task_name}\n", flush=True)

        self.llm.close()

    def load_all_datasets(
        self,
    ) -> dict[str, tuple[list[Request], list[RequestConfig]]]:
        """
        预加载所有数据集，返回字典，键为任务名称，值为该任务的 requests 和 request_configs。
        """
        datasets_data = {}
        for task_config in tqdm(
            self.config.task_configs,
            desc="Loading all datasets",
            position=0,
        ):
            requests = self.load_dataset(task_config)
            prompts = [request.prompt for request in requests]

            # 为每个数据集的每个请求创建对应的 RequestConfig
            request_configs = [RequestConfig(max_tokens=task_config.tokens_to_generate) for _ in prompts]

            datasets_data[task_config.task_name] = (requests, request_configs)

        return datasets_data
        
    def load_dataset(self, task_config: TaskConfig) -> list[Request]:
        task_config.ensure_dataset()
        dataset_path = task_config.get_dataset_path()
        assert dataset_path.exists(), f"Dataset not found: {dataset_path}"
        requests = []
        tokenizer = AutoTokenizer.from_pretrained(self.config.generation_config.model)
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                json_obj = json.loads(line.strip())
                prompt = json_obj["input"] + json_obj["answer_prefix"]
                # prompt = json_obj["input"]
                references = json_obj["outputs"]
                if self.config.generation_config.max_model_len is not None:
                    length = len(tokenizer(prompt).input_ids) + task_config.tokens_to_generate
                    if length > self.config.generation_config.max_model_len:
                        continue
                requests.append(Request(prompt=prompt, references=references, task_name=task_config.task_name))
                if len(requests) >= self.config.num_samples:
                    break
        if len(requests) < self.config.num_samples:
            print(f"Warning: Only {len(requests)} samples loaded for {task_config.task_name}, less than configured {self.config.num_samples}")
            print(f"Please check the max_model_len in generation_config or num_samples in task_config.")
        return requests

    def save(
        self,
        task_name: str,
        sparse_method: SparseMethod,
        responses: list[Response],
    ) -> None:
        path = self.config.to_stage_specific_path("run", sparse_method, task_name)
        serialized_responses = [asdict(response) for response in responses]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serialized_responses, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {path}")
