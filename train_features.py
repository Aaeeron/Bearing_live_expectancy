"""Gradient-boosting RUL model on per-file features relative to each channel's early life.

It trains in seconds on a laptop CPU, so it is the quick way to try feature,
label and evaluation ideas before spending GPU time on the CNN. The data
folder comes from a features-only build (make_dataset.py --no-images); on
Colab, scripts/colab_rebuild_dataset.py --no-images --no-drive makes one.

    python train_features.py --holdout all   # leave one test out (Set_3 is excluded by default)
    python train_features.py --holdout all --exclude-sets   # all three tests, Set_3 included
    python train_features.py --smoke         # synthetic data, a few seconds

A run writes metrics.json, predictions.csv and predictions.png (true and
predicted RUL of each failing bearing) to --run-dir. As with train.py, the
number to watch is the MAE on degrading rows next to the constant's.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bearing_rul.config import BASELINE_FILES, BASELINE_START, EXCLUDED_SETS, SPLITS

SETS = tuple(SPLITS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/rul_features_v2", help="folder with labels.csv and psd_db.npy")
    parser.add_argument("--run-dir", default=None, help="output folder (default: runs/features-<timestamp>)")
    parser.add_argument("--holdout", default="split", choices=["split", *SETS, "all"],
                        help="split: train on Set_1, evaluate Set_2 and Set_3. Set_N: train on the other two "
                             "sets, evaluate Set_N. all: each set in turn")
    parser.add_argument("--exclude-sets", nargs="*", default=list(EXCLUDED_SETS), choices=SETS, metavar="SET",
                        help="leave these tests out of training and evaluation (default: %(default)s, see "
                             "config.EXCLUDED_SETS); pass the flag with no names to use all tests")
    parser.add_argument("--window", type=int, default=10, help="trailing median over this many files (1 = off)")
    parser.add_argument("--degrading-weight", default="1",
                        help="weight of each degrading training row, or 'balanced' (degrading rows carry half the weight)")
    parser.add_argument("--target", choices=["bearing", "machine"], default="bearing",
                        help="machine: every channel of a test gets the test's RUL (RESEARCH.md 1.5)")
    parser.add_argument("--balance-tests", action="store_true",
                        help="weight training rows so every test counts the same (Set_3 has 10x Set_2's rows)")
    parser.add_argument("--monotonic", action=argparse.BooleanOptionalAction, default=False,
                        help="predicted RUL may only fall as a level, band or envelope feature rises")
    parser.add_argument("--absolute", action="store_true",
                        help="use the raw feature values instead of the change from each channel's baseline")
    parser.add_argument("--baseline-start", type=int, default=BASELINE_START)
    parser.add_argument("--baseline-files", type=int, default=BASELINE_FILES)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-leaf-nodes", type=int, default=15)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="tiny synthetic dataset in a temp folder")
    return parser.parse_args(argv)


def folds(rows, holdout):
    """[(training mask, {evaluation name: mask})] for the chosen holdout scheme, over the tests present."""
    present = [name for name in SETS if (rows["dataset"] == name).any()]
    if holdout == "split":
        if not (rows["split"] == "train").any():
            raise SystemExit("--holdout split needs the train split (Set_1)")
        evaluations = {name: rows["split"] == name for name in ("valid", "test") if (rows["split"] == name).any()}
        return [(rows["split"] == "train", evaluations)]
    if holdout != "all" and holdout not in present:
        raise SystemExit(f"--holdout {holdout}: that test isn't in the data (excluded?)")
    held_out = present if holdout == "all" else [holdout]
    return [(rows["dataset"] != name, {name: rows["dataset"] == name}) for name in held_out]


def sample_weights(rows, degrading_weight, balance_tests=False):
    degrading = (rows["health_state"] == "degrading").to_numpy()
    if degrading_weight == "balanced":
        weight = (~degrading).sum() / max(degrading.sum(), 1)
    else:
        weight = float(degrading_weight)
    weights = np.where(degrading, weight, 1.0)
    if balance_tests:  # every test gets the same total weight
        totals = pd.Series(weights, index=rows.index).groupby(rows["dataset"]).transform("sum").to_numpy()
        weights = weights / totals * weights.sum() / rows["dataset"].nunique()
    return weights


def summarize(errors):
    def mae(state, who):
        return errors.get(state, {}).get(who, {}).get("mae")

    return {
        "rows": errors["all"]["model"]["n"],
        "degrading_rows": errors.get("degrading", {}).get("model", {}).get("n", 0),
        "degrading_mae": mae("degrading", "model"),
        "degrading_mae_constant_median": mae("degrading", "constant_median"),
        "healthy_phase_mae": mae("healthy_phase", "model"),
        "healthy_mae": mae("healthy", "model"),
        "mae": mae("all", "model"),
        "mae_constant_median": mae("all", "constant_median"),
        "errors_by_health_state": errors,
    }


def fit(args, features, rows):
    from sklearn.ensemble import HistGradientBoostingRegressor

    from bearing_rul.tabular import monotonic_constraints

    model = HistGradientBoostingRegressor(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=1.0,
        monotonic_cst=monotonic_constraints(features.columns) if args.monotonic else None,
        early_stopping=False,
        random_state=args.seed,
    )
    return model.fit(features, rows["target"],
                     sample_weight=sample_weights(rows, args.degrading_weight, args.balance_tests))


def plot_failing_bearings(predictions, path):
    """One panel per evaluated failing bearing: true RUL and each channel's prediction over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    failing = predictions[predictions["is_failing"].astype(bool)]
    panels = list(failing.groupby(["evaluated_on", "dataset", "bearing_id"]))
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.8 * len(panels)), squeeze=False)
    for ax, ((evaluated_on, dataset, bearing), rows) in zip(axes[:, 0], panels):
        truth = rows.groupby("file_index")["target"].first()
        ax.plot(truth.index, truth.to_numpy(), color="black", lw=1.5, label="true RUL")
        for channel, channel_rows in rows.groupby("channel"):
            ax.plot(channel_rows["file_index"], channel_rows["predicted"], lw=0.8, alpha=0.8, label=f"predicted, ch{channel}")
        onset = rows.loc[rows["health_state"] == "degrading", "file_index"].min()
        if pd.notna(onset):
            ax.axvline(onset, color="tab:red", ls="--", lw=1, label="onset")
            ax.set_xlim(max(rows["file_index"].min(), onset - 2 * (rows["file_index"].max() - onset)),
                        rows["file_index"].max())
        degrading = rows[rows["health_state"] == "degrading"]
        mae = (degrading["target"] - degrading["predicted"]).abs().mean()
        ax.set_title(f"{dataset} B{bearing} (evaluated as {evaluated_on}): degrading MAE {mae:.3f}", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("normalized RUL")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(loc="lower left", fontsize=8)
    axes[-1, 0].set_xlabel("file index")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        from bearing_rul.build import build_dataset
        from bearing_rul.synthetic import write_synthetic_ims

        tmp = Path(tempfile.mkdtemp(prefix="bearing_smoke_"))
        args.data_dir = tmp / "rul_features"
        build_dataset(write_synthetic_ims(tmp / "raw"), args.data_dir, images=False)
        args.baseline_start, args.baseline_files, args.min_samples_leaf, args.max_iter = 2, 8, 5, 50
        args.run_dir = args.run_dir or "runs/features-smoke"

    import sklearn.ensemble  # noqa: F401  (loads OpenMP, so threadpool_limits below can find it)
    from threadpoolctl import threadpool_limits

    from bearing_rul.data import load_table
    from bearing_rul.metrics import evaluate
    from bearing_rul.tabular import relative_features

    run_dir = Path(args.run_dir or f"runs/features-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    table = load_table(args.data_dir)
    table = table[~table["dataset"].isin(args.exclude_sets)]
    if args.target == "machine":
        from bearing_rul.labels import machine_level_labels

        table = machine_level_labels(table)
    psd_db = np.load(Path(args.data_dir) / "psd_db.npy")
    rows, features = relative_features(table, psd_db, args.baseline_start, args.baseline_files, args.window,
                                       relative=not args.absolute)
    rows = rows.assign(target=rows["normalized_rul"])
    print(f"{len(rows):,} rows after the baseline window (files {args.baseline_start}-"
          f"{args.baseline_start + args.baseline_files - 1}), {features.shape[1]} features")

    results, outputs = {}, []
    # One OpenMP thread: on ~20k rows the threads cost more than they save (47 s with 10 threads, 16 s with one).
    with threadpool_limits(limits=1, user_api="openmp"):
        for train_mask, evaluations in folds(rows, args.holdout):
            train_rows = rows[train_mask]
            model = fit(args, features[train_mask], train_rows)
            constant = float(train_rows["target"].median())
            trained_on = "+".join(sorted(train_rows["dataset"].unique()))
            for name, mask in evaluations.items():
                evaluated = rows[mask]
                predicted = pd.Series(np.clip(model.predict(features[mask]), 0.0, 1.0), index=evaluated.index)
                results[name] = {"trained_on": trained_on, **summarize(evaluate(evaluated, predicted, constant))}
                # Same rows as a bearing-level run's degrading MAE: the failing bearings' channels after onset
                own = evaluated["is_failing"].astype(bool) & (evaluated["health_state"] == "degrading")
                results[name]["degrading_mae_failing_bearings"] = (
                    float((evaluated.loc[own, "target"] - predicted[own]).abs().mean()) if own.any() else None)
                outputs.append(evaluated.assign(predicted=predicted, evaluated_on=name))

    predictions = pd.concat(outputs)
    keep = ["evaluated_on", "dataset", "bearing_id", "channel", "file_index", "health_state", "is_failing", "target",
            "predicted"]
    predictions[keep].to_csv(run_dir / "predictions.csv", index=False)
    plot_failing_bearings(predictions, run_dir / "predictions.png")
    # The mean over held-out tests; with --holdout split it would mix the validation and test sets.
    held_out_maes = [result["degrading_mae"] for result in results.values()
                     if result["degrading_mae"] is not None and args.holdout != "split"]
    metrics = {"results": results, "mean_degrading_mae": float(np.mean(held_out_maes)) if held_out_maes else None,
               "features": list(features.columns), "args": {key: str(value) for key, value in vars(args).items()}}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\n{'evaluated on':<13}{'trained on':<14}{'degrading MAE':>14}{'constant':>10}{'healthy-phase MAE':>19}"
          f"{'healthy MAE':>13}{'rows':>8}")
    for name, result in results.items():
        cells = [result[key] for key in ("degrading_mae", "degrading_mae_constant_median", "healthy_phase_mae",
                                         "healthy_mae")]
        degrading, degrading_constant, healthy_phase, healthy = ("-" if v is None else f"{v:.3f}" for v in cells)
        print(f"{name:<13}{result['trained_on']:<14}{degrading:>14}{degrading_constant:>10}{healthy_phase:>19}{healthy:>13}"
              f"{result['rows']:>8,}")
    if len(held_out_maes) > 1:
        print(f"{'mean':<27}{metrics['mean_degrading_mae']:>14.3f}")
    print(f"Run saved to {run_dir}/")
    return metrics


if __name__ == "__main__":
    main()
