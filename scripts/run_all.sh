#!/usr/bin/env bash
set -euo pipefail

python hf_profile_benchmark.py
python vllm_profile_benchmark.py
python analyze_results.py

echo "Done. Traces in ./traces_hf and ./traces_vllm. Open in Perfetto (ui.perfetto.dev) or chrome://tracing."