import argparse

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Merge GPU + CPU summary metrics into one report table")
    parser.add_argument(
        "--results-dir", default="results",
        help="Directory containing summary_metrics.csv / summary_cpu_metrics.csv "
             "(default: results).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = args.results_dir

    # Load the two summary files
    gpu = pd.read_csv(f"{results_dir}/summary_metrics.csv")
    cpu = pd.read_csv(f"{results_dir}/summary_cpu_metrics.csv")

    # Ensure both have "pipeline" as a common key
    gpu = gpu.set_index("pipeline")
    cpu = cpu.set_index("pipeline")

    # Columns you want to keep from GPU + CPU
    gpu_keep = ["meteor", "cosine_sim", "bertscore_f1"]
    cpu_keep = ["completeness", "hallucination", "irrelevance", "latency_sec"]

    # Merge and keep only selected columns
    merged = pd.concat([
        gpu[gpu_keep],
        cpu[cpu_keep]
    ], axis=1)

    # Reset index for clean CSV
    merged = merged.reset_index()

    # Save final student-ready CSV
    out_path = f"{results_dir}/final_metrics.csv"
    merged.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")
    print(merged)


if __name__ == "__main__":
    main()
