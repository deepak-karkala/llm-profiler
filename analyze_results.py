import pandas as pd
from pathlib import Path
from config import RESULTS_CSV


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["engine", "prompt_tokens", "max_new_tokens", "concurrency"]
    agg = df.groupby(group_cols)["latency_s"].agg([
        ("p50", lambda s: s.quantile(0.5)),
        ("p95", lambda s: s.quantile(0.95)),
        ("avg", "mean"),
        ("std", "std"),
        ("n", "count"),
    ]).reset_index()
    # Throughput in tokens/sec (approx): (prompt + new) / avg_latency
    agg["throughput_tok_per_s"] = (
        (agg["prompt_tokens"] + agg["max_new_tokens"]) / agg["avg"]
    )
    return agg


def main():
    df = pd.read_csv(RESULTS_CSV)
    summary = summarize(df)
    out = Path("summary.csv")
    summary.to_csv(out, index=False)
    print("Wrote:", out)
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()