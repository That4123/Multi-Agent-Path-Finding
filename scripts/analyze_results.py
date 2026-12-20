
"""Summarize MAPF benchmark results."""

import pandas as pd


def analyze_results(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    successful = df[df["status"] == "SUCCESS"]

    summary = (
        df.groupby(["algorithm", "map_name", "agents"])
        .agg(
            total_trials=("status", "count"),
            success_trials=("status", lambda x: (x == "SUCCESS").sum()),
            median_runtime=("runtime_sec", "median"),
            q1_runtime=("runtime_sec", lambda x: x.quantile(0.25)),
            q3_runtime=("runtime_sec", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )

    summary["success_rate_pct"] = (
        summary["success_trials"]
        / summary["total_trials"]
        * 100
    )

    summary["runtime_iqr"] = (
        summary["q3_runtime"] - summary["q1_runtime"]
    )

    soc_summary = (
        successful.groupby(["algorithm", "map_name", "agents"])
        ["soc"]
        .median()
        .reset_index(name="median_soc")
    )

    summary = summary.merge(
        soc_summary,
        on=["algorithm", "map_name", "agents"],
        how="left"
    )

    summary.to_csv(output_csv, index=False)

    print(summary.to_string(index=False))
    print("\nSaved:", output_csv)


if __name__ == "__main__":
    analyze_results(
        "results/team_benchmark.csv",
        "results/benchmark_summary.csv"
    )
