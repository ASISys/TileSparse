from .config import Config, SparseMethod, Response
import json
import sys
import csv
from pathlib import Path
from dataclasses import asdict

from .LongBench.metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

# Dataset to metric mapping (from LongBench/eval.py)
dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

type2datasets = {
    "single-document qa": [
        "narrativeqa",
        "qasper",
        "multifieldqa_en",
        "multifieldqa_zh",
    ],
    "multi-document qa": ["hotpotqa", "2wikimqa", "musique", "dureader"],
    "summarization": ["gov_report", "qmsum", "multi_news", "vcsum"],
    "few-shot learning": ["trec", "triviaqa", "samsum", "lsht"],
    "synthetic tasks": [
        "passage_count",
        "passage_retrieval_en",
        "passage_retrieval_zh",
    ],
    "code completion": ["lcc", "repobench-p"],
}

class PostProcessor:
    def __init__(self, config: Config):
        self.config = config

    def process(self) -> None:
        # Step 1: Process each run data and calculate scores
        for dataset in self.config.datasets:
            for sparse_method in self.config.sparse_methods:
                self.process_run_data(dataset, sparse_method)

        # Step 2: Consolidate results into CSV
        self.consolidate_to_csv()

        # Step 3: Consolidate results by task type
        self.consolidate_to_csv_by_type()

    def process_run_data(self, dataset: str, sparse_method: SparseMethod) -> None:
        run_data_path = self.config.to_stage_specific_path(
            dataset, sparse_method, "run"
        )
        post_processed_data_path = self.config.to_stage_specific_path(
            dataset, sparse_method, "post_processed"
        )
        assert run_data_path.exists(), f"Raw data not found: {run_data_path}"
        with open(run_data_path, "r", encoding="utf-8") as f:
            serialized_run_data: list[dict] = json.load(f)
            run_data = [Response(**item) for item in serialized_run_data]

        self.post_process_response(run_data)

        total_score = 0.0
        for response in run_data:
            score = self.score(dataset, response)
            response.score = score
            total_score += score

        # Calculate average score (as percentage)
        avg_score = (
            round(100 * total_score / len(run_data), 2) if len(run_data) > 0 else 0.0
        )

        # Write updated data with scores back to run_data_path
        with open(run_data_path, "w", encoding="utf-8") as f:
            serialized_run_data = [asdict(item) for item in run_data]
            json.dump(serialized_run_data, f, ensure_ascii=False, indent=2)

        with open(post_processed_data_path, "w", encoding="utf-8") as f:
            json.dump(avg_score, f, ensure_ascii=False, indent=2)

        print(
            f"Processed {dataset} with {sparse_method.name}: {avg_score}% (saved to {post_processed_data_path})"
        )

    def post_process_response(self, responses: list[Response]):
        for response in responses:
            if dataset2metric[response.dataset_name] == qa_f1_score:
                response.output = response.output.lstrip("\n").split("\n")[0]

    def score(self, dataset: str, response: Response) -> float:
        metric_fn = dataset2metric[dataset]
        prediction = response.output
        ground_truths = response.answers
        all_classes = response.all_classes

        score = 0.0
        if isinstance(ground_truths, str):
            ground_truths = [ground_truths]
        for ground_truth in ground_truths:
            score = max(
                score, metric_fn(prediction, ground_truth, all_classes=all_classes)
            )
        return score

    def consolidate_to_csv(self) -> None:
        """Consolidate all post-processed results into a CSV file."""
        # Collect all scores
        results = {}
        for sparse_method in self.config.sparse_methods:
            method_name = sparse_method.name
            results[method_name] = {}

            for dataset in self.config.datasets:
                post_processed_path = self.config.to_stage_specific_path(
                    dataset, sparse_method, "post_processed"
                )

                if post_processed_path.exists():
                    with open(post_processed_path, "r", encoding="utf-8") as f:
                        score = json.load(f)
                        results[method_name][dataset] = score
                else:
                    results[method_name][dataset] = None

        # Create CSV file
        csv_path = self.config.post_processed_path / "results.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)

            # Write header
            header = ["Method"] + self.config.datasets + ["Average"]
            writer.writerow(header)

            # Write data for each method
            for method_name in sorted(results.keys()):
                row = [method_name]
                scores = []

                for dataset in self.config.datasets:
                    score = results[method_name].get(dataset)
                    if score is not None:
                        row.append(f"{score:.2f}")
                        scores.append(score)
                    else:
                        row.append("N/A")

                # Calculate average
                if scores:
                    avg_score = sum(scores) / len(scores)
                    row.append(f"{avg_score:.2f}")
                else:
                    row.append("N/A")

                writer.writerow(row)

        print(f"Consolidated results saved to {csv_path}")

    def consolidate_to_csv_by_type(self) -> None:
        csv_path = self.config.post_processed_path / "results.csv"
        if not csv_path.exists():
            print(f"results.csv not found at {csv_path}, skipping type consolidation")
            return

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            print("No data in results.csv, skipping type consolidation")
            return

        dataset_to_type = {}
        for task_type, datasets in type2datasets.items():
            for dataset in datasets:
                normalized_dataset = dataset.replace("-", "").lower()
                dataset_to_type[normalized_dataset] = task_type

        type_results = {}
        for row in rows:
            method_name = row["Method"]
            type_results[method_name] = {}

            for dataset, score_str in row.items():
                if dataset in ["Method", "Average"]:
                    continue

                normalized_dataset = dataset.replace("-", "").lower()
                task_type = dataset_to_type.get(normalized_dataset)

                if task_type and score_str != "N/A":
                    try:
                        score = float(score_str)
                        if task_type not in type_results[method_name]:
                            type_results[method_name][task_type] = []
                        type_results[method_name][task_type].append(score)
                    except ValueError:
                        continue

        for method_name in type_results:
            for task_type in type_results[method_name]:
                scores = type_results[method_name][task_type]
                type_results[method_name][task_type] = sum(scores) / len(scores)

        task_types = []
        for method_name in type_results:
            task_types.extend(type_results[method_name].keys())
        task_types = sorted(set(task_types))

        if not task_types:
            print("No valid task types found, skipping type consolidation")
            return

        csv_type_path = self.config.post_processed_path / "results_type.csv"
        with open(csv_type_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)

            header = ["Method"] + task_types + ["Average"]
            writer.writerow(header)

            for method_name in sorted(type_results.keys()):
                row = [method_name]
                scores = []

                for task_type in task_types:
                    score = type_results[method_name].get(task_type)
                    if score is not None:
                        row.append(f"{score:.2f}")
                        scores.append(score)
                    else:
                        row.append("N/A")

                if scores:
                    avg_score = sum(scores) / len(scores)
                    row.append(f"{avg_score:.2f}")
                else:
                    row.append("N/A")

                writer.writerow(row)

        print(f"Type-consolidated results saved to {csv_type_path}")
