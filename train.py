"""Train the RUL CNN on spectrogram images and evaluate it on the test split (Set_3).

On Colab (dataset unzipped to /content/rul_dataset):
    python train.py --run-dir runs/<name>
Smoke test on synthetic data (about a minute on a laptop CPU):
    python train.py --smoke

A run writes model.keras, history.csv, test_predictions.csv and metrics.json
to --run-dir. metrics.json includes the MAE of always predicting the training
median, so every result can be compared against a model that learned nothing.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="/content/rul_dataset", help="folder with labels.csv and images/")
    parser.add_argument("--run-dir", default=None, help="output folder (default: runs/<timestamp>)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--rul-cap", type=float, default=0.7, help="piecewise-linear cap on normalized RUL")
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

    import tensorflow as tf

    from bearing_rul.data import load_labels, make_rul_dataset
    from bearing_rul.model import build_rul_cnn_v2

    tf.keras.utils.set_random_seed(args.seed)
    print("TensorFlow", tf.__version__, "| GPUs:", [d.name for d in tf.config.list_physical_devices("GPU")])

    train_df, valid_df, test_df = load_labels(args.data_dir, rul_cap=args.rul_cap)
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"train {len(train_df)} | valid {len(valid_df)} | test {len(test_df)} images")

    img_size = (args.img_size, args.img_size)
    train_ds = make_rul_dataset(train_df, img_size, args.batch_size, training=True, seed=args.seed)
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
    test_metrics = best_model.evaluate(test_ds, return_dict=True, verbose=2)
    predictions = best_model.predict(test_ds, verbose=0).reshape(-1)

    test_out = test_df.copy()
    test_out["predicted_target"] = predictions
    test_out["absolute_error"] = (test_out["target"] - predictions).abs()
    test_out.to_csv(run_dir / "test_predictions.csv", index=False)

    baseline_mae = float((test_df["target"] - train_df["target"].median()).abs().mean())
    metrics = {
        "test_huber_loss": float(test_metrics["loss"]),
        "test_mae": float(test_metrics["mae"]),
        "test_rmse": float(test_metrics["rmse"]),
        "test_mae_unscaled": float(test_metrics["mae"]) * args.rul_cap,
        "baseline_mae_constant_median": baseline_mae,
        "epochs_trained": len(history.history["loss"]),
        "args": {key: str(value) for key, value in vars(args).items()},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nTest MAE {metrics['test_mae']:.4f} (scaled target) vs. constant-median baseline {baseline_mae:.4f}")
    print(f"Test MAE x rul_cap = {metrics['test_mae_unscaled']:.4f} in normalized-RUL units")
    print(f"Run saved to {run_dir}/")


if __name__ == "__main__":
    main()
