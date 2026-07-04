from .config import Config, AttentionDumpResult, SparseMethod
from llm_generator.llm_generator import LLMGenerator
import json
from dataclasses import asdict
from tqdm import tqdm


class Runner:
    def __init__(self, config: Config):
        self.config = config

    def run(self) -> None:
        """Run attention dump with all configured sparse methods."""
        print("=" * 60)
        print("Attention Dump Evaluation Pipeline")
        print("=" * 60)

        # Create LLM Generator
        self.llm = LLMGenerator(self.config.generation_config)

        # Inner loop: test each sparse method
        for sparse_method in tqdm(
            self.config.sparse_methods,
            desc="Sparse Methods",
            position=0,
        ):
            # Update sparse configuration
            self.llm.update_sparse_config(**asdict(sparse_method))

            print(
                f"\n生成 {sparse_method.name} 的输出，共 {len(self.config.prompts)} 个请求\n",
                flush=True,
            )

            # Generate outputs for all prompts
            outputs = self.llm.generate(
                self.config.prompts, self.config.request_configs
            )

            # Create results
            results = [
                AttentionDumpResult(
                    output=output,
                    sparse_method_name=sparse_method.name,
                    prompt=prompt,
                )
                for prompt, output in zip(self.config.prompts, outputs)
            ]

            # Save results
            self.save(sparse_method, results)

            print(f"Finished {sparse_method.name}\n", flush=True)

        # Clean up
        self.llm.close()

    def save(
        self,
        sparse_method: SparseMethod,
        results: list[AttentionDumpResult],
    ) -> None:
        """Save attention dump results to JSON file."""
        path = (
            self.config.post_processed_path
            / sparse_method.name
            / "dump_results.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)

        serialized_results = [asdict(result) for result in results]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serialized_results, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {path}")
