Open https://ui.perfetto.dev, drag-and-drop a `*.json` trace file from:

- **HF traces:** `./traces_hf/hf_trace_p{PROMPT}_n{NEW}.json`
- **vLLM traces:** files in `./traces_vllm/` (vLLM may split by worker or step)

Suggested things to annotate for screenshots:

- Prefill vs Decode regions (timeline spans)
- GPU kernels: Attention, MLP GEMMs, KV cache ops
- Scheduler/idle gaps (vLLM should show less idle under concurrency)
