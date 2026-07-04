import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Import LLM Generator
evaluation_root = Path(__file__).resolve().parents[2]
attention_dump_dir = Path(__file__).resolve().parents[1]
if str(evaluation_root) not in sys.path:
    sys.path.insert(0, str(evaluation_root))

from llm_generator.generation_config import (
    GenerationConfig,
    RequestConfig,
    SparseMethod,
)


@dataclass
class Config:
    """Configuration for attention dump evaluation pipeline."""

    # LLM generation configuration
    generation_config: GenerationConfig

    # Sparse methods to test
    sparse_methods: list[SparseMethod]

    # Test prompts and request configurations
    prompts: list[str] = field(default_factory=lambda: ["Q:DeepSeek 是什么？A:"])
    request_configs: list[RequestConfig] = field(
        default_factory=lambda: [RequestConfig(max_tokens=20)]
    )

    # Path configuration
    output_dir: Path = attention_dump_dir / ".local"

    # Post-processing parameters
    cell_dir_pattern: str = "batch_"
    threshold: float = 0.99
    num_cdf_lines: int = 100
    num_bars: int = 10

    # Pipeline configuration
    pipeline_stages: list[str] = field(
        default_factory=lambda: ["run", "post_process", "plot"]
    )

    @property
    def run_path(self) -> Path:
        """Path where attention dump raw data is stored."""
        return Path(self.generation_config.raw_data_dir).resolve()

    @property
    def post_processed_path(self) -> Path:
        """Path where post-processed data is stored."""
        return self.output_dir / "post_processed"

    @property
    def plot_path(self) -> Path:
        """Path where plots are stored."""
        return self.output_dir / "plots"

    # Backward compatibility properties for post_processor and plotter
    @property
    def raw_data_dir(self) -> str:
        """Backward compatibility: raw data directory path."""
        return self.generation_config.raw_data_dir

    @property
    def bar_data_path(self) -> str:
        """
        Backward compatibility: bar data relative path.
        Note: With DP structure, data is now in batch_x/dp_y/ directories.
        """
        return "dp_0/bar_data.json"

    @property
    def cdf_data_path(self) -> str:
        """
        Backward compatibility: CDF data relative path.
        Note: With DP structure, data is now in batch_x/dp_y/ directories.
        """
        return "dp_0/cdf_data.json"

    @property
    def bar_fig_path(self) -> str:
        """
        Backward compatibility: bar figure relative path.
        Note: With DP structure, figures are now in batch_x/dp_y/ directories.
        """
        return "dp_0/bar_fig.png"

    @property
    def cdf_fig_path(self) -> str:
        """
        Backward compatibility: CDF figure relative path.
        Note: With DP structure, figures are now in batch_x/dp_y/ directories.
        """
        return "dp_0/cdf_fig.png"

    def __post_init__(self):
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def to_stage_specific_path(
        self, stage: str, sparse_method: SparseMethod, file_type: str = "json"
    ) -> Path:
        """Get path for specific pipeline stage and sparse method."""
        match stage:
            case "run":
                # Raw dump data is stored in generation_config.raw_data_dir
                # Each batch creates its own directory
                path = self.run_path
            case "post_process":
                path = (
                    self.post_processed_path / sparse_method.name / f"data.{file_type}"
                )
            case "plot":
                path = self.plot_path / sparse_method.name / f"attention.{file_type}"
            case _:
                raise ValueError(f"Unknown stage name: {stage}")

        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@dataclass
class AttentionDumpResult:
    """Result from attention dump run."""
    output: str
    sparse_method_name: str
    prompt: str
