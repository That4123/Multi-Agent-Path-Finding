"""Summarize and compare MAPF benchmark results across maps, scenario types, and agents."""

import argparse
import pandas as pd

from configs.benchmark_config import OUTPUT_CSV, SUMMARY_CSV


def analyze_results(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    if df.empty:
        print("No benchmark rows found in:", input_csv)
        return df

    if "scenario_type" not in df.columns:
        df["scenario_type"] = "all"
    else:
        df["scenario_type"] = df["scenario_type"].fillna("all")

    group_cols = ["map_name", "scenario_type", "agents", "algorithm"]
    successful = df[df["status"] == "SUCCESS"]

    summary = (
        df.groupby(group_cols)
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
        summary["success_trials"] / summary["total_trials"] * 100
    )
    summary["runtime_iqr"] = summary["q3_runtime"] - summary["q1_runtime"]

    soc_summary = (
        successful.groupby(group_cols)["soc"]
        .median()
        .reset_index(name="median_soc")
    )

    summary = summary.merge(soc_summary, on=group_cols, how="left")
    summary = summary.sort_values(group_cols).reset_index(drop=True)

    summary.to_csv(output_csv, index=False)

    print(summary.to_string(index=False))

    # Side-by-side comparison across algorithms for each (map, scenario_type, agents)
    index_cols = ["map_name", "scenario_type", "agents"]
    print("\n--- Success Rate (%) ---")
    print(
        summary.pivot(
            index=index_cols, columns="algorithm", values="success_rate_pct"
        ).round(1)
    )

    print("\n--- Median Runtime (s) ---")
    print(
        summary.pivot(
            index=index_cols, columns="algorithm", values="median_runtime"
        ).round(4)
    )

    print("\n--- Median SOC (successful runs) ---")
    print(
        summary.pivot(
            index=index_cols, columns="algorithm", values="median_soc"
        ).round(3)
    )

    print("\nSaved summary CSV to:", output_csv)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate raw MAPF benchmark CSV into summary statistics."
    )
    parser.add_argument(
        "--input",
        default=OUTPUT_CSV,
        help="Raw benchmark CSV (default: {})".format(OUTPUT_CSV),
    )
    parser.add_argument(
        "--output",
        default=SUMMARY_CSV,
        help="Summary CSV output (default: {})".format(SUMMARY_CSV),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze_results(args.input, args.output)
