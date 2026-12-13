"""Log experiments in a local MLflow SQLite tracking store."""

import os
from pathlib import Path


def client(folder):
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow.tracking import MlflowClient

    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    return MlflowClient(
        tracking_uri="sqlite:///" + (folder / "experiments.db").as_posix()
    )


def log(result, folder):
    db = client(folder)
    exp = db.get_experiment_by_name("Pulse")
    eid = (
        exp.experiment_id
        if exp
        else db.create_experiment(
            "Pulse", artifact_location=(Path(folder).resolve() / "artifacts").as_uri()
        )
    )
    ids = {}
    for name, evaluation in result["models"].items():
        rid = db.create_run(eid, run_name=f"{name}-seed-{result['seed']}").info.run_id
        try:
            params = {
                "model": name,
                "seed": result["seed"],
                "split": str(result["split"]),
                "budget": 0.05,
                "trees": 100,
                "features": ", ".join(result["features"]),
            }
            params.update(
                {"depth": 8, "min_leaf": 4} if name == "rf" else {"max_samples": 256}
            )
            for k, v in params.items():
                db.log_param(rid, k, v)
            for part, scores in evaluation.items():
                for k, v in scores.items():
                    db.log_metric(rid, part + "_" + k, float(v))
        except Exception:
            db.set_terminated(rid, "FAILED")
            raise
        db.set_terminated(rid)
        ids[name] = rid
    return ids


def history(folder):
    db = client(folder)
    exp = db.get_experiment_by_name("Pulse")
    if exp:
        for r in db.search_runs(
            [exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            max_results=20,
        ):
            print(
                r.info.run_id,
                r.data.params["model"],
                "seed",
                r.data.params["seed"],
                "test F1",
                round(r.data.metrics["test_f1"], 4),
            )
