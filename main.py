import argparse
import json
import platform
import random
import sys
import time

try:
    import resource
except ImportError:
    resource = None

import matplotlib
import numpy as np
import pandas as pd
import sklearn

import config
from src import data
from src import evaluate as ev
from src.experiments import run_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the full downloaded data")
    args = parser.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    start = time.time()

    mode = "full" if args.full else "sample"
    out = config.RESULTS_DIR / mode
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    # load
    if args.full:
        if not (config.RAW_DIR / "imdb_hf.csv").exists():
            sys.exit("full data not found. run: python data/download.py")
        raw = data.load_full()
    else:
        raw = data.load_sample()
    log(f"mode: {mode}, loaded {len(raw):,} rows")

    # clean, label, split
    df, counts, consistency = data.prepare(raw)
    df = data.add_splits(df)
    counts.to_csv(out / "data_counts.csv", index=False)
    consistency.to_csv(out / "genre_consistency.csv", index=False)
    data.split_table(df).to_csv(out / "split_summary.csv", index=False)
    ev.plot_genres(df, out / "label_distribution.png")
    log("\nrows after each step:\n" + counts.to_string(index=False))
    log("\ngenre agreement for movies in two sources:\n" + consistency.to_string(index=False))

    # train, tune, test
    metrics, cross = run_all(df, out, args.full, log)

    cols = ["setting", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "f1_ci_low", "f1_ci_high"]
    log("\ntest results (higher is better, ci = bootstrap 95% for macro-f1):")
    log(metrics[cols].to_string(index=False, float_format="{:.3f}".format))
    log("\nmacro-f1 of the model picked on validation (rows = train, columns = test):")
    log(cross.to_string(float_format="{:.3f}".format))

    # save run details
    peak_memory_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024) if resource else None
    info = {"mode": mode, "seed": config.SEED, "seconds": round(time.time() - start, 1),
            "peak_memory_mb": peak_memory_mb,
            "python": platform.python_version(), "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
            "rows_after_cleaning": len(df),
            "config": {k: v for k, v in vars(config).items() if k.isupper()}}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    log(f"\ndone in {info['seconds']}s, peak memory {info['peak_memory_mb']} mb, outputs in results/{mode}/")
    (out / "run_log.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
