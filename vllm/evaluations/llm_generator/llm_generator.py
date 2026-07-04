from __future__ import annotations

import asyncio
import os
import random
import time
import numpy as np
import torch
from typing import TYPE_CHECKING

from .generation_config import GenerationConfig, RequestConfig

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


class LLMGenerator:
    def __init__(self, generation_config: GenerationConfig) -> None:
        self.generation_config = generation_config
        self._request_counter = 0
        self._seed_everything(self.generation_config.seed)

        self.llm: AsyncLLM | None = None
        self.update_sparse_config()
        self.llm = self._create_llm()
        if self.generation_config.enable_warmup:
            self.warmup()

    def warmup(self) -> None:
        assert self.llm is not None, "LLM is not initialized"
        self.generate(["Hello, my name is"] * 16, RequestConfig())

    def update_sparse_config(
        self,
        **_kwargs,  # Accept extra fields like 'name' from SparseMethod
    ) -> None:
        # 延迟载入，避免提前初始化 vllm 模块
        from vllm.attention.ops.tilesparse.sparse_config import (
            SparseConfigUpdater,
        )

        config_updater = SparseConfigUpdater(self.generation_config.sparse_config_path)
        config_updater.update(**_kwargs)

    def generate(
        self,
        prompts: list[str],
        request_configs: RequestConfig | list[RequestConfig],
    ) -> list[str]:
        """
        Generate outputs for multiple prompts synchronously.

        Args:
            prompts: 提示列表
            request_configs: 单个 RequestConfig（所有请求共用）或 RequestConfig 列表（每个请求一个）
        """
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self._generate_batch(prompts, request_configs))

    async def _generate_batch(
        self,
        prompts: list[str],
        request_configs: RequestConfig | list[RequestConfig],
    ) -> list[str]:
        """
        Generate outputs for multiple prompts concurrently.

        Args:
            prompts: 提示列表
            request_configs: 单个 RequestConfig（所有请求共用）或 RequestConfig 列表（每个请求一个）
        """
        # 如果是单个 RequestConfig，则复制为列表
        if isinstance(request_configs, RequestConfig):
            configs = [request_configs] * len(prompts)
        else:
            configs = request_configs
            assert len(configs) == len(
                prompts
            ), f"request_configs 长度 ({len(configs)}) 必须与 prompts 长度 ({len(prompts)}) 相同"

        tasks = []
        for prompt, config in zip(prompts, configs):
            request_id = f"llm_generator_{self._request_counter}"
            self._request_counter += 1
            tasks.append(self._generate_single(prompt, config, request_id))

        # Run all requests concurrently
        results = await asyncio.gather(*tasks)
        return list(results)

    async def _generate_single(
        self, prompt: str, request_config: RequestConfig, request_id: str
    ) -> str:
        """Generate output for a single prompt asynchronously."""

        assert self.llm is not None, "LLM is not initialized"

        sampling_params = request_config.to_sampling_params()

        final_output = None
        async for output in self.llm.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            final_output = output

        if final_output is None:
            return ""

        return final_output.outputs[0].text

    def _create_llm(self) -> AsyncLLM:
        # env parameters
        env_vars = self.generation_config.to_env_vars()
        for key, value in env_vars.items():
            os.environ[key] = value

        print(f"[LLMGenerator] {os.environ["VLLM_BATCH_INVARIANT"]=}")

        # args parameters
        engine_args = self.generation_config.to_engine_args()

        # 延迟载入，避免提前初始化 vllm 模块
        from vllm.v1.engine.async_llm import AsyncLLM

        return AsyncLLM.from_engine_args(engine_args)

    def close(self) -> None:
        # AsyncLLM doesn't have a synchronous close method
        # We need to handle cleanup properly
        assert self.llm is not None, "LLM is not initialized"
        print("Shutting down...")

        import torch.distributed as dist

        # 在关闭前先销毁进程组
        if dist.is_initialized():
            dist.destroy_process_group()

        self.llm.shutdown()
        self.llm = None

        # clean up sparse config file
        if os.path.exists(self.generation_config.sparse_config_path):
            os.remove(self.generation_config.sparse_config_path)

    def _seed_everything(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    config = GenerationConfig(
        data_parallel_size=8,
        load_format="dummy",
        model="deepseek-ai/DeepSeek-V3-0324",
    )
    generator = LLMGenerator(config)
    generator.update_sparse_config(1024, 512, 8)
    prompts = ["Hello, my name is", "Hello, my name is"]
    print(generator.generate(prompts, RequestConfig()))
    generator.close()
