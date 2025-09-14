import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

from vllm import LLM, SamplingParams

from common import setup_repro, gen_prompt
from config import (
    MODEL_ID, WORKLOADS, CONCURRENCIES, WARMUP, RUNS, TEMP, TOP_P, SEED, VLLM_TRACE_DIR, RESULTS_CSV, MAX_MODEL_LEN
)


def build_engine():
    # Enable torch-profiler traces (Kineto) to VLLM_TRACE_DIR if set.
    os.makedirs(VLLM_TRACE_DIR, exist_ok=True)
    os.environ.setdefault("VLLM_TORCH_PROFILER_DIR", VLLM_TRACE_DIR)
    engine = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=MAX_MODEL_LEN,
        # Fairness: disable prefix caching/fancy knobs unless you want to showcase them.
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    return engine


def run_once_profiled(engine, prompt, max_new_tokens):
    sp = SamplingParams(
        temperature=TEMP,
        top_p=TOP_P,
        max_tokens=max_new_tokens,
        use_beam_search=False,
    )
    out = engine.generate([prompt], sp)
    # vLLM writes traces automatically when env var is set.
    return out


def run_many(engine, prompt, max_new_tokens, concurrency: int):
    sp = SamplingParams(
        temperature=TEMP,
        top_p=TOP_P,
        max_tokens=max_new_tokens,
        use_beam_search=False,
    )
    # warmups
    for _ in range(WARMUP):
        engine.generate([prompt], sp)

    times = []
    def unit():
        import time
        start = time.perf_counter()
        _ = engine.generate([prompt], sp)
        end = time.perf_counter()
        return end - start

    if concurrency == 1:
        for _ in range(RUNS):
            times.append(unit())
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(unit) for _ in range(RUNS * concurrency)]
            for f in as_completed(futs):
                times.append(f.result())
    return times


def main():
    setup_repro(SEED)
    engine = build_engine()

    rows = []
    for (p_tokens, max_new) in WORKLOADS:
        prompt = gen_prompt(p_tokens)
        _ = run_once_profiled(engine, prompt, max_new)
        # vLLM will emit one or more trace files in VLLM_TRACE_DIR. We record a pseudo-latency via a timed call too.

        for c in CONCURRENCIES:
            times = run_many(engine, prompt, max_new, c)
            for t in times:
                rows.append({
                    "engine": "vllm",
                    "prompt_tokens": p_tokens,
                    "max_new_tokens": max_new,
                    "concurrency": c,
                    "latency_s": t,
                    "note": "bench",
                })

    df = pd.DataFrame(rows)
    if Path(RESULTS_CSV).exists():
        old = pd.read_csv(RESULTS_CSV)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)
    print("Saved:", RESULTS_CSV)


if __name__ == "__main__":
    main()