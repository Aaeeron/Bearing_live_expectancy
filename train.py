"""Train the RUL CNN on spectrogram images and evaluate it on the test split (Set_3).

On Colab (dataset unzipped to /content/rul_dataset_v2):
    python train.py --run-dir runs/<name>
Smoke test on synthetic data (about a minute on a laptop CPU):
    python train.py --smoke

A run writes model.keras, history.csv, test_predictions.csv and metrics.json
to --run-dir. Most test rows come from bearings that never failed, so the
overall MAE mostly measures how well the model says "healthy". metrics.json
also breaks the error down by health_state, each next to the error of always
predicting the training median. The "degrading" rows show whether the model
can predict remaining life at all.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="/content/rul_dataset_v2", help="folder with labels.csv and images/")
    parser.add_argument("--run-dir", default=None, help="output folder (default: runs/<timestamp>)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--rul-cap", type=float, default=1.0,
                        help="cap normalized RUL here and rescale; only useful for labels without an onset")
    parser.add_argument("--augment", action="store_true", help="random brightness/contrast on training images")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8, help="early-stopping patience in epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="synthetic data, 1 epoch, 64x64 images")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.smoke:
        from bearing_rul.build import build_dataset
        from bearing_rul.synthetic import write_synthetic_ims

        tmp = Path(tempfile.mkdtemp(prefix="bearing_smoke_"))
        args.data_dir = tmp / "rul_dataset"
        build_dataset(write_synthetic_ims(tmp / "raw"), args.data_dir)
        args.epochs, args.img_size, args.batch_size = 1, 64, 16
        args.run_dir = args.run_dir or "runs/smoke"

    run_dir = Path(args.run_dir or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    import tensorflow as tf

    from bearing_rul.data import load_labels, make_rul_dataset
    from bearing_rul.metrics import evaluate
    from bearing_rul.model import build_rul_cnn_v2

    tf.keras.utils.set_random_seed(args.seed)
    print("TensorFlow", tf.__version__, "| GPUs:", [d.name for d in tf.config.list_physical_devices("GPU")])

    train_df, valid_df, test_df = load_labels(args.data_dir, rul_cap=args.rul_cap)
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"train {len(train_df)} | valid {len(valid_df)} | test {len(test_df)} images")

    img_size = (args.img_size, args.img_size)
    train_ds = make_rul_dataset(train_df, img_size, args.batch_size, training=True, seed=args.seed,
                                augment=args.augment)
    valid_ds = make_rul_dataset(valid_df, img_size, args.batch_size)
    test_ds = make_rul_dataset(test_df, img_size, args.batch_size, cache=False)

    model = build_rul_cnn_v2((*img_size, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.Huber(delta=0.1),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae"), tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    model.summary()

    model_path = str(run_dir / "model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=args.patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=3, min_lr=1e-6,
                                             verbose=1),
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv")),  # written every epoch
    ]
    history = model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)

    best_model = tf.keras.models.load_model(model_path)
    test_loss = best_model.evaluate(test_ds, return_dict=True, verbose=2)["loss"]  # Huber + L2 penalty
    predictions = pd.Series(best_model.predict(test_ds, verbose=0).reshape(-1), index=test_df.index)

    test_out = test_df.copy()
    test_out["predicted_target"] = predictions
    test_out["absolute_error"] = (test_out["target"] - predictions).abs()
    test_out.to_csv(run_dir / "test_predictions.csv", index=False)

    constant = float(train_df["target"].median())
    errors = evaluate(test_df, predictions, constant)
    degrading = errors.get("degrading", {})
    metrics = {
        "test_mae": errors["all"]["model"]["mae"],
        "test_rmse": errors["all"]["model"]["rmse"],
        "baseline_mae_constant_median": errors["all"]["constant_median"]["mae"],
        "degrading_mae": degrading.get("model", {}).get("mae"),
        "degrading_mae_constant_median": degrading.get("constant_median", {}).get("mae"),
        "test_loss_incl_l2": float(test_loss),
        "errors_by_health_state": errors,
        "epochs_trained": len(history.history["loss"]),
        "args": {key: str(value) for key, value in vars(args).items()},
    }
    labelled = pd.concat([train_df, valid_df, test_df])
    if "health_state" in labelled:
        onsets = labelled[labelled["health_state"] == "degrading"].groupby(["dataset", "bearing_id"])["file_index"]
        metrics["onsets"] = {f"{dataset} B{bearing}": int(index) for (dataset, bearing), index in onsets.min().items()}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nTest MAE {metrics['test_mae']:.4f} vs. constant {constant:.2f}: {metrics['baseline_mae_constant_median']:.4f}")
    if metrics["degrading_mae"] is not None:
        print(f"Degrading rows ({degrading['model']['n']}): MAE {metrics['degrading_mae']:.4f} "
              f"vs. constant: {metrics['degrading_mae_constant_median']:.4f}")
    print(f"Run saved to {run_dir}/")


if __name__ == "__main__":
    main()
