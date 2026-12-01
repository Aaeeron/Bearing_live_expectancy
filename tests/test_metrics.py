import pandas as pd

from bearing_rul.metrics import evaluate


def test_evaluate_reports_each_health_state_against_the_constant():
    test_df = pd.DataFrame({
        "target": [1.0, 1.0, 1.0, 0.5, 0.0],
        "health_state": ["healthy", "healthy", "healthy_phase", "degrading", "degrading"],
    })
    predictions = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=test_df.index)  # always "healthy"

    errors = evaluate(test_df, predictions, constant=1.0)
    assert errors["healthy"]["model"]["mae"] == 0.0
    assert errors["degrading"]["model"]["mae"] == 0.75  # the overall MAE (0.3) hides this
    assert errors["all"]["model"]["mae"] == 0.3
    assert errors["degrading"]["model"]["n"] == 2
