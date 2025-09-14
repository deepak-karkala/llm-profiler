## Setup

```bash
# Make sure to install the proper CUDA-enabled torch build
pip install -r requirements.txt

python -c "import torch,platform;print(torch.__version__, torch.version.cuda, platform.platform())"
```

Login/agree to Gemma 3 license on Hugging Face if prompted.

## Run

```bash
# Hugging Face baseline (profiles + benchmarks)
python hf_profile_benchmark.py

# vLLM (Kineto traces + benchmarks)
python vllm_profile_benchmark.py

# Summaries
python analyze_results.py
```

Artifacts:

- `results.csv` & `summary.csv` with latency percentiles and throughput
- `traces_hf/*.json` (Chrome/Perfetto)
- `traces_vllm/*` (Chrome/Perfetto)

## Repro tips

- GPU should have ≥24GB VRAM for 8k prompts; otherwise trim `WORKLOADS`.
- To keep traces small, we profile a single call per (prompt, new) on HF. For deeper dives, increase profiler `active` steps.
- Ensure identical generation params (temp, top_p, max_new_tokens) across engines.

## Fairness switches

- HF uses SDPA/Flash where available; you can force math-only SDPA by toggling `common.setup_repro`.
- vLLM has powerful features (continuous batching, paged KV, prefix cache). We *disable* prefix cache for apples-to-apples; continuous batching is intrinsic.
