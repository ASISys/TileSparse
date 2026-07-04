from __future__ import annotations

import os
from typing import Any, Optional, Literal, TYPE_CHECKING
from dataclasses import dataclass, is_dataclass, asdict, field


if TYPE_CHECKING:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import SamplingParams


@dataclass
class GenerationConfig:
    # Environment variables
    vllm_attention_backend: str = "TILESPARSE_MLA"
    vllm_use_v1: str = "1"
    vllm_batch_invariant: str = "0"
    cuda_visible_devices: str = "0,1,2,3,4,5,6,7"
    # Decode kernel selector: full | tilesparse | streaming | torch | plain
    tilesparse_mode: str = "tilesparse"
    attention_dump: str = "0"
    raw_data_dir: str = ".local/mla_dump/"
    sparse_config_path: str = ".local/sparse_config.json"
    use_robust_bounds: str = "1"

    # Engine configuration
    model: str = "deepseek-ai/DeepSeek-V3-0324"
    enforce_eager: bool = True
    gpu_memory_utilization: float = 0.88
    tensor_parallel_size: int = 1
    data_parallel_size: int = 2
    enable_expert_parallel: bool = True
    enable_eplb: bool = True
    eplb_config: dict = field(
        default_factory=lambda: {
            "window_size": 120,
            "step_interval": 360,
            "num_redundant_experts": 8,
            "log_balancedness": True,
            "use_async": True,
        }
    )
    block_size: int = 32

    trust_remote_code: bool = True
    max_model_len: int | None = 16384
    dtype: Literal["auto", "half", "float16", "bfloat16", "float", "float32"] = "auto"
    load_format: str = "fastsafetensors"
    # safetensors_load_strategy: str = "eager"
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    speculative_config: Optional[dict[str, Any]] = None

    seed: int = 42
    enable_warmup: bool = True

    def to_env_vars(self) -> dict[str, str]:
        return {
            "VLLM_ATTENTION_BACKEND": self.vllm_attention_backend,
            "VLLM_USE_V1": self.vllm_use_v1,
            "VLLM_BATCH_INVARIANT": self.vllm_batch_invariant,
            "CUDA_VISIBLE_DEVICES": self.cuda_visible_devices,
            "TILESPARSE_MODE": self.tilesparse_mode,
            "ATTENTION_DUMP": self.attention_dump,
            "ATTENTION_DUMP_BASE_DIR": self.raw_data_dir,
            "SPARSE_CONFIG_PATH": self.sparse_config_path,
            "USE_ROBUST_BOUNDS": self.use_robust_bounds,
        }

    def to_engine_args(self) -> AsyncEngineArgs:
        # 延迟载入，避免提前初始化 vllm 模块
        from vllm.engine.arg_utils import AsyncEngineArgs

        engine_args = AsyncEngineArgs(
            model=self.model,
            enforce_eager=self.enforce_eager,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
            data_parallel_size=self.data_parallel_size,
            enable_expert_parallel=self.enable_expert_parallel,
            enable_eplb=self.enable_eplb,
            eplb_config=self.eplb_config,
            block_size=self.block_size,
            trust_remote_code=self.trust_remote_code,
            max_model_len=self.max_model_len,
            dtype=self.dtype,
            load_format=self.load_format,
            # safetensors_load_strategy=self.safetensors_load_strategy,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            speculative_config=self.speculative_config,
            seed=self.seed,
        )
        return engine_args


@dataclass
class SparseMethod:
    name: str = "full"
    token_budget: Optional[int] = None
    key_top_count: Optional[int] = None
    critical_top_count: Optional[int] = None
    ambient_head_count: Optional[int] = None

    # Dynamic sparse configuration
    autotuner_enabled: bool = False
    ambient_head_count_options: list[int] = field(default_factory=list)
    critical_top_count_options: list[int] = field(default_factory=list)
    update_interval: int = 10000

    def __post_init__(self):
        self.validate()
        self.set_name()

    def validate(self):
        if self.key_top_count is not None:
            assert (
                self.key_top_count > 0
            ), f"key_top_count must be positive, got {self.key_top_count}"

        if self.critical_top_count is not None:
            assert (
                self.critical_top_count >= 0
            ), f"critical_top_count must be positive or zero, got {self.critical_top_count}"

            # critical_top_count should not exceed key_top_count if both are specified
            if self.key_top_count is not None:
                assert (
                    self.critical_top_count <= self.key_top_count
                ), f"critical_top_count ({self.critical_top_count}) must not exceed key_top_count ({self.key_top_count})"

        if self.ambient_head_count is not None:
            assert (
                self.ambient_head_count > 0
            ), f"ambient_head_count must be positive, got {self.ambient_head_count}"

        # Validate dynamic sparse configuration
        if self.autotuner_enabled:
            print(f"head top count options {self.ambient_head_count_options}")
            print(f"critical top count options {self.critical_top_count_options}")
            assert self.token_budget is not None and self.token_budget > 0, (
                f"token_budget must be positive when autotuner_enabled=True, "
                f"got {self.token_budget}"
            )
            assert (
                len(self.ambient_head_count_options) > 0
            ), "ambient_head_count_options must not be empty when autotuner_enabled=True"
            assert (
                len(self.critical_top_count_options) > 0
            ), "critical_top_count_options must not be empty when autotuner_enabled=True"
            assert all(
                h > 0 for h in self.ambient_head_count_options
            ), f"All ambient_head_count_options must be positive, got {self.ambient_head_count_options}"
            assert all(
                s >= 0 for s in self.critical_top_count_options
            ), f"All critical_top_count_options must be positive or zero, got {self.critical_top_count_options}"
            assert (
                self.update_interval > 0
            ), f"update_interval must be positive, got {self.update_interval}"

    def set_name(self):
        name = f"key_{self.key_top_count}_critical_{self.critical_top_count}_ambient_{self.ambient_head_count}"
        if self.autotuner_enabled:
            name = f"autotuner_{self.token_budget}_" + name
        elif self.key_top_count is None:
            name = "full_" + name
        elif self.key_top_count == self.critical_top_count:
            name = f"k_{self.token_budget}_" + name
        else:
            name = f"qk_{self.token_budget}_" + name

        self.name = name


@dataclass
class RequestConfig:
    stream: bool = False
    max_tokens: int = 20
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 42

    def to_sampling_params(self) -> SamplingParams:
        # 延迟载入，避免提前初始化 vllm 模块
        from vllm.sampling_params import SamplingParams

        return SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            seed=self.seed,
        )


if __name__ == "__main__":
    config = GenerationConfig()
    print(config.to_env_vars())
    print(config.to_engine_args())
