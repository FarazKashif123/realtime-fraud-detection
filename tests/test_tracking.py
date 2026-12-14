import mlflow

from fraud_detection import tracking


def test_log_run_records_params_and_metrics(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setattr(tracking, "TRACKING_URI", uri)
    tracking.log_run("unit-test", {"depth": 3}, {"pr_auc": 0.5})

    runs = mlflow.search_runs(experiment_names=[tracking.EXPERIMENT])
    assert len(runs) == 1
    assert runs.loc[0, "params.depth"] == "3"
    assert runs.loc[0, "metrics.pr_auc"] == 0.5
