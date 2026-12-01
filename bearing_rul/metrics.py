"""Errors of a RUL model next to a constant prediction, overall and per health state."""


def error_summary(target, predicted):
    error = target - predicted
    return {"n": int(len(error)), "mae": float(error.abs().mean()), "rmse": float((error**2).mean() ** 0.5)}


def evaluate(frame, predictions, constant):
    """Errors of the model and of always predicting `constant`, overall and per health_state.

    frame needs a "target" column; predictions is a Series on frame's index.
    """
    results = {
        "all": {
            "model": error_summary(frame["target"], predictions),
            "constant_median": error_summary(frame["target"], constant),
        }
    }
    if "health_state" in frame:
        for state, rows in frame.groupby("health_state"):
            results[state] = {
                "model": error_summary(rows["target"], predictions.loc[rows.index]),
                "constant_median": error_summary(rows["target"], constant),
            }
    return results
