import os
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class TaskConfig:
    dataset_dir: Path = Path("~/dataset/ruler").expanduser().resolve()
    model_name: str = "deepseek-ai/DeepSeek-V3-0324"
    random_seed: int = 42
    num_samples: int = 100
    max_seq_length: int = 16384
    tokens_to_generate: int = 128

    task_name: str = ""
    command_template: str = ""

    def get_command(self) -> str:
        cur_dir = Path(__file__).parent.resolve()
        cd_command = f"cd {cur_dir}; \n"
        gen_command = self.command_template.format(**asdict(self))
        return cd_command + gen_command

    def get_dataset_path(self) -> Path:
        return self.dataset_dir / self.task_name / "validation.jsonl"

    def ensure_dataset(self):
        dataset_path = self.get_dataset_path()
        if not dataset_path.exists():
            print(f"Dataset not found, generating: {dataset_path}")
            os.system(self.get_command())
            assert dataset_path.exists(), f"Dataset generation failed: {dataset_path}."


@dataclass
class NIAHTaskConfig(TaskConfig):
    type_haystack: str = "essay"
    type_needle_k: str = "words"
    type_needle_v: str = "numbers"
    num_needle_k: int = 1
    num_needle_v: int = 1
    num_needle_q: int = 1

    tokens_to_generate: int = 128
    task_name: str = "niah"
    command_template: str = r"""
python niah.py \
    --save_dir={dataset_dir} \
    --save_name={task_name} \
    --tokenizer_path={model_name} \
    --tokenizer_type=huggingface \
    --max_seq_length={max_seq_length} \
    --tokens_to_generate={tokens_to_generate} \
    --num_samples={num_samples} \
    --random_seed={random_seed}  \
    --type_haystack {type_haystack} --type_needle_k {type_needle_k} --type_needle_v {type_needle_v} \
    --num_needle_k {num_needle_k} --num_needle_v {num_needle_v} --num_needle_q {num_needle_q} \
    --template="Some special magic {{type_needle_v}} are hidden within the following text. Make sure to memorize it. I will quiz you about the {{type_needle_v}} afterwards.\n{{context}}\nWhat are all the special magic {{type_needle_v}} for {{query}} mentioned in the provided text? The special magic {{type_needle_v}} for {{query}} mentioned in the provided text are"
"""

    def __post_init__(self):
        self.task_name = f"{self.task_name}_{self.type_haystack}_{self.type_needle_k}_{self.type_needle_v}_{self.num_needle_k}_{self.num_needle_v}_{self.num_needle_q}_len_{self.max_seq_length}"


@dataclass
class VariableTrackingTaskConfig(TaskConfig):
    num_chains: int = 1
    num_hops: int = 4

    tokens_to_generate: int = 30
    task_name: str = "vt"
    command_template: str = r"""
python variable_tracking.py   \
    --save_dir={dataset_dir} \
    --save_name={task_name} \
    --tokenizer_path={model_name} \
    --tokenizer_type=huggingface \
    --max_seq_length={max_seq_length} \
    --tokens_to_generate={tokens_to_generate} \
    --num_samples={num_samples} \
    --random_seed={random_seed}  \
    --type_haystack=essay \
    --num_chains {num_chains}  --num_hops {num_hops} \
    --template "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{{context}}\nQuestion: Find all variables that are assigned the value {{query}} in the text above. Answer: According to the chain(s) of variable assignment in the text above, {{num_v}} variables are assgined the value {{query}}, they are: "
"""

    def __post_init__(self):
        self.task_name = f"{self.task_name}_{self.num_chains}_{self.num_hops}_len_{self.max_seq_length}"


@dataclass
class CommonWordsExtractionTaskConfig(TaskConfig):
    freq_cw: int = 30
    freq_ucw: int = 3
    num_cw: int = 5

    tokens_to_generate: int = 120
    task_name: str = "cwe"
    command_template: str = r"""
python common_words_extraction.py   \
    --save_dir={dataset_dir} \
    --save_name={task_name} \
    --tokenizer_path={model_name} \
    --tokenizer_type=huggingface \
    --max_seq_length={max_seq_length} \
    --tokens_to_generate={tokens_to_generate} \
    --num_samples={num_samples} \
    --random_seed={random_seed}  \
    --freq_cw {freq_cw} --freq_ucw {freq_ucw} --num_cw {num_cw} \
    --template "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n{{context}}\nQuestion: What are the {num_cw} most common words in the above list? Answer: The top {num_cw} words that appear most often in the list are:"
"""

    def __post_init__(self):
        self.task_name = (
            f"{self.task_name}_{self.freq_cw}_{self.freq_ucw}_{self.num_cw}_len_{self.max_seq_length}"
        )


@dataclass
class FreqWordsExtractionTaskConfig(TaskConfig):
    alpha: float = 2.0

    tokens_to_generate: int = 120
    task_name: str = "fwe"
    command_template: str = r"""
python freq_words_extraction.py   \
    --save_dir={dataset_dir} \
    --save_name={task_name} \
    --tokenizer_path={model_name} \
    --tokenizer_type=huggingface \
    --max_seq_length={max_seq_length} \
    --tokens_to_generate={tokens_to_generate} \
    --num_samples={num_samples} \
    --random_seed={random_seed}  \
    --alpha {alpha} \
    --template "Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words. {{context}}\nQuestion: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text? Answer: According to the coded text above, the three most frequently appeared words are:"
"""

    def __post_init__(self):
        self.task_name = f"{self.task_name}_{self.alpha}_len_{self.max_seq_length}"
