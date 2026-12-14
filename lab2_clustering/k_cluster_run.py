"""Runs the whole project."""
import os
import load_data, preprocess, k_mean, evaluation, tune_kmean, plot_result

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    for step in (load_data, preprocess, k_mean, evaluation, tune_kmean, plot_result):
        print(f"\n=== {step.__name__} ===", flush=True)
        step.main()
