from .config import Config, Response, SparseMethod, TaskConfig
from .config import score
import json
from dataclasses import asdict
from tqdm import tqdm
import numpy as np
import csv

class PostProcessor:
    def __init__(self, config: Config):
        self.config = config

    def process(self) -> None:
        for task_config in tqdm(
            self.config.task_configs,
            desc="Processing all datasets",
            position=0,
        ):
            self.process_task(task_config)
        
        self.consolidate_to_csv()

    def process_task(self, task_config: TaskConfig) -> None:
        for sparse_method in self.config.sparse_methods:
            self.process_sparse_method(task_config, sparse_method)

    def process_sparse_method(self, task_config: TaskConfig, sparse_method: SparseMethod) -> None:
        path = self.config.to_stage_specific_path("run", sparse_method, task_config.task_name)
        assert path.exists(), f"Raw data not found: {path}"
        with open(path, "r", encoding="utf-8") as f:
            serialized_responses: list[dict] = json.load(f)
            responses = [Response(**item) for item in serialized_responses]

        for response in responses:
            response.score = score(task_config.task_name, response.output, response.references)

        self.save(task_config.task_name, sparse_method, responses)

    def save(
        self,
        task_name: str,
        sparse_method: SparseMethod,
        responses: list[Response],
    ) -> None:
        path = self.config.to_stage_specific_path("post_processed", sparse_method, task_name)
        serialized_responses = [asdict(response) for response in responses]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serialized_responses, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {path}")
        
    def consolidate_to_csv(self) -> None:
        """Consolidate all post-processed results into a CSV file."""
        # Collect all scores
        results = {}
        for sparse_method in self.config.sparse_methods:
            method_name = sparse_method.name
            results[method_name] = {}

            for task_config in self.config.task_configs:
                post_processed_path = self.config.to_stage_specific_path(
                    "post_processed", sparse_method, task_config.task_name
                )
                if post_processed_path.exists():
                    with open(post_processed_path, "r", encoding="utf-8") as f:
                        serialized_responses: list[dict] = json.load(f)
                        responses = [Response(**item) for item in serialized_responses]
                        results[method_name][task_config.task_name] = np.mean(
                            [response.score for response in responses]
                        )
                else:
                    results[method_name][task_config.task_name] = None
                    print(f"Warning: {post_processed_path} not found, skipping...")
                    
        # Create CSV file
        csv_path = self.config.post_processed_path / "results.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)

            # Write header
            header = ["Method"] + [task_config.task_name for task_config in self.config.task_configs] + ["Average"]
            writer.writerow(header)

            # Write data for each method
            for method_name, scores in results.items():
                row = [method_name]
                total_score = 0.0
                valid_count = 0
                for score in scores.values():
                    if score is not None:
                        row.append(f"{score:.2f}")
                        total_score += score
                        valid_count += 1
                    else:
                        row.append("N/A")
                if valid_count > 0:
                    row.append(f"{total_score / valid_count:.2f}")
                else:
                    row.append("N/A")
                writer.writerow(row)
        
        print(f"Consolidated results to {csv_path}")
