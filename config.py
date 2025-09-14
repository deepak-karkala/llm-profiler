from dataclasses import dataclass
from typing import List


MODEL_ID = "google/gemma-3-4b-it" # text-only


# Workloads: (prompt_tokens, max_new_tokens)
WORKLOADS = [
(512, 32),
(2048, 32),
(2048, 128),
(8192, 32),
]


# Concurrency levels
CONCURRENCIES = [1, 4, 8, 16]


# Repeats
WARMUP = 10
RUNS = 30


# Generation parameters (keep apples-to-apples)
TEMP = 0.0
TOP_P = 1.0
SEED = 7


# Traces output directories
HF_TRACE_DIR = "traces_hf"
VLLM_TRACE_DIR = "traces_vllm"


# Results output
RESULTS_CSV = "results.csv"


# Max context we want to allow (vLLM side)
MAX_MODEL_LEN = 8192