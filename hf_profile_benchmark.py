import os
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.profiler import profile, ProfilerActivity, schedule

from common import setup_repro, gen_prompt, time_block, cuda_sync
from config import (
    MODEL_ID, WORKLOADS, CONCURRENCIES, WARMUP, RUNS, TEMP, TOP_P, SEED, HF_TRACE_DIR, RESULTS_CSV
)
import pandas as pd


def load_model_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=TEMP,
            top_p=TOP_P,
            use_cache=True,
        )
    _ = tokenizer.batch_decode(outputs, skip_special_tokens=True)


def run_once_profiled(model, tokenizer, prompt, max_new_tokens, trace_path: Path):
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    prof_sched = schedule(wait=0, warmup=0, active=1, repeat=1)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
        profile_memory=True,
        schedule=prof_sched,
        on_trace_ready=lambda p: p.export_chrome_trace(str(trace_path)),
    ) as prof:
        def _call():
            return generate(model, tokenizer, prompt, max_new_tokens)
        # one profiled call
        _, t = time_block(lambda: (prof.step(), _call()))
    return t


def run_many(model, tokenizer, prompt, max_new_tokens, concurrency: int):
    # warmups
    for _ in range(WARMUP):
        generate(model, tokenizer, prompt, max_new_tokens)
    cuda_sync()

    times = []
    def unit():
        _, t = time_block(lambda: generate(model, tokenizer, prompt, max_new_tokens))
        return t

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
    model, tokenizer = load_model_tokenizer()

    rows = []
    for (p_tokens, max_new) in WORKLOADS:
        prompt = gen_prompt(p_tokens)
        # Single profiled sample (c=1) for trace export
        trace_file = Path(HF_TRACE_DIR) / f"hf_trace_p{p_tokens}_n{max_new}.json"
        t_prof = run_once_profiled(model, tokenizer, prompt, max_new, trace_file)
        rows.append({
            "engine": "hf",
            "prompt_tokens": p_tokens,
            "max_new_tokens": max_new,
            "concurrency": 1,
            "latency_s": t_prof,
            "note": "profiled_single",
        })

        for c in CONCURRENCIES:
            times = run_many(model, tokenizer, prompt, max_new, c)
            for t in times:
                rows.append({
                    "engine": "hf",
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