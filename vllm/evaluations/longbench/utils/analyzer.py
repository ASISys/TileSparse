import json
import csv
import re
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from .config import Config, GenerationConfig


class Analyzer:
    def __init__(self, config: Config):
        self.config = config
        # 初始化 tokenizer 用于计算 token 长度
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.generation_config.model
        )

    def analyze(self) -> None:
        """对于所有数据集：载入数据，分析分布，保存结果"""
        results = {}

        for dataset in self.config.datasets:
            print(f"Analyzing dataset: {dataset}")
            prompts, answers = self.load_data(dataset)

            if prompts:
                percentiles = self.analyze_percentile(prompts)
                avg_answer_len = self.calculate_avg_answer_length(answers)
                max_answer_len = self.calculate_max_answer_length(answers)
                percentiles["avg_answer_len"] = avg_answer_len
                percentiles["max_answer_len"] = max_answer_len
                results[dataset] = percentiles
                print(f"  - Total samples: {len(prompts)}")
                print(f"  - Mean length: {percentiles['mean']}")
                print(f"  - Median length: {percentiles['50%']}")
                print(f"  - Avg answer length: {avg_answer_len}")
                print(f"  - Max answer length: {max_answer_len}")
            else:
                print(f"  - No data found")

        self.save(results)
        print(f"\nAnalysis complete. Results saved.")

    def load_data(self, dataset: str) -> tuple[list[str], list[str | list[str]]]:
        """载入一个数据集，返回所有prompt和answers的列表"""
        dataset_path = self.config.dataset_path / f"{dataset}.jsonl"

        if not dataset_path.exists():
            print(f"Warning: Dataset file not found: {dataset_path}")
            return [], []

        prompt_format = self.config.get_prompt_format(dataset)
        prompts = []
        answers = []

        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                json_obj = json.loads(line.strip())
                # 使用 prompt_format 格式化数据
                prompt = prompt_format.format(**json_obj)
                prompts.append(prompt)
                answers.append(json_obj.get("answers", ""))

                # 限制样本数量
                if len(prompts) >= self.config.samples_per_dataset:
                    break

        return prompts, answers

    def analyze_percentile(self, prompts: list[str]) -> dict[str, int]:
        """分析prompt的长度分布，返回 percentile 表格 (包括平均、25%、50%、75%、100%)"""
        # 计算每个 prompt 的 token 长度
        lengths = []
        for prompt in prompts:
            token_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
            lengths.append(len(token_ids))

        lengths_array = np.array(lengths)

        # 计算统计信息
        percentiles = {
            "count": len(lengths),
            "mean": int(np.mean(lengths_array)),
            "std": int(np.std(lengths_array)),
            "min": int(np.min(lengths_array)),
            "25%": int(np.percentile(lengths_array, 25)),
            "50%": int(np.percentile(lengths_array, 50)),
            "75%": int(np.percentile(lengths_array, 75)),
            "max": int(np.max(lengths_array)),
        }

        return percentiles

    def calculate_answer_length(self, answer_text: str) -> int:
        """计算单个答案的长度，英文单词计数1，中文汉字计数1"""
        ans = answer_text.strip()
        if not ans:
            return 0

        # 提取中文字符
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", ans)
        chinese_count = len(chinese_chars)

        # 移除中文字符后，计算英文单词数
        text_without_chinese = re.sub(r"[\u4e00-\u9fff]", " ", ans)
        # 分割英文单词（按空格和标点）
        english_words = re.findall(r"\b[a-zA-Z]+\b", text_without_chinese)
        english_count = len(english_words)

        return chinese_count + english_count

    def calculate_avg_answer_length(self, answers: list[str | list[str]]) -> int:
        """计算答案的平均长度，英文单词计数1，中文汉字计数1"""
        total_length = 0
        total_count = 0

        for answer in answers:
            # 如果answer是列表，每个项都是一个单独的答案
            answer_list = answer if isinstance(answer, list) else [answer]

            for ans in answer_list:
                if not ans:
                    continue
                length = self.calculate_answer_length(ans)
                total_length += length
                total_count += 1

        return int(total_length / total_count) if total_count > 0 else 0

    def calculate_max_answer_length(self, answers: list[str | list[str]]) -> int:
        """计算答案的最大长度，英文单词计数1，中文汉字计数1"""
        max_length = 0

        for answer in answers:
            # 如果answer是列表，每个项都是一个单独的答案
            answer_list = answer if isinstance(answer, list) else [answer]

            for ans in answer_list:
                if not ans:
                    continue
                length = self.calculate_answer_length(ans)
                max_length = max(max_length, length)

        return max_length

    def save(self, results: dict[str, dict[str, int]]) -> None:
        """保存结果到文件（CSV 格式）"""
        # 创建输出目录
        output_dir = Path(self.config.dataset_path).parent / "analysis"
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存为 CSV 格式
        output_file = output_dir / "prompt_length_analysis.csv"

        # 准备 CSV 数据
        fieldnames = [
            "dataset",
            "count",
            "mean",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "max",
            "avg_answer_len",
            "max_answer_len",
        ]

        with open(output_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for dataset, stats in results.items():
                row: dict[str, str | int] = {"dataset": dataset}
                row.update(stats)  # type: ignore
                writer.writerow(row)

        print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    generation_config = GenerationConfig(
        model="deepseek-ai/DeepSeek-V3-0324",
        tensor_parallel_size=1,
        data_parallel_size=8,
    )
    config = Config(generation_config=generation_config)
    analyzer = Analyzer(config)
    analyzer.analyze()
