"""Lab 11-1 public tests. DO NOT MODIFY.

Run: python -m pytest tests/ -q
Grading also runs hidden tests (different data, edge cases, determinism).

Every test drives the app in-process with fastapi.testclient.TestClient.
No port is opened and nothing here touches the network.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import lab11_1  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "delivery_orders.csv"


@pytest.fixture(scope="module")
def fitted():
    """Trained pipeline plus everything the serving path needs, on the shipped data."""
    lab11_1.set_seed()
    X, y = lab11_1.load_data(DATA)
    X_tr, X_val, y_tr, _ = lab11_1.split_data(X, y)
    pipeline = lab11_1.train_pipeline(X_tr, y_tr)
    return {"X": X, "pipeline": pipeline, "frame": X_val.head(40),
            "feature_order": list(X.columns), "schema": lab11_1.build_schema(X)}


@pytest.fixture(scope="module")
def artifact(fitted, tmp_path_factory):
    path = tmp_path_factory.mktemp("artifact") / "public.joblib"
    lab11_1.save_artifact(fitted["pipeline"], fitted["feature_order"],
                        fitted["schema"], path)
    return lab11_1.load_artifact(path)


@pytest.fixture(scope="module")
def records(fitted):
    return lab11_1.records_from_frame(fitted["frame"])


def test_artifact_round_trip_and_rejects_broken_files(fitted, tmp_path):
    path = tmp_path / "round_trip.joblib"
    returned = lab11_1.save_artifact(fitted["pipeline"], fitted["feature_order"],
                                   fitted["schema"], path)
    assert Path(returned) == path and path.exists()

    loaded = lab11_1.load_artifact(path)
    for key in lab11_1.REQUIRED_ARTIFACT_KEYS:
        assert key in loaded, f"artifact is missing {key!r}"
    assert loaded["version"] == lab11_1.ARTIFACT_VERSION
    assert loaded["feature_order"] == fitted["feature_order"]
    assert loaded["schema"] == fitted["schema"]
    assert loaded["target"] == lab11_1.TARGET
    # the preprocessing travels WITH the model, already fitted
    assert hasattr(loaded["preprocessor"], "mean_")
    assert hasattr(loaded["model"], "coef_")
    scaler = fitted["pipeline"].named_steps["scaler"]
    assert np.allclose(loaded["preprocessor"].mean_, scaler.mean_)

    # ... and an artifact that is not usable must be refused at load time
    good = dict(loaded)
    incomplete = tmp_path / "incomplete.joblib"
    joblib.dump({k: v for k, v in good.items() if k != "preprocessor"}, incomplete)
    with pytest.raises(ValueError):
        lab11_1.load_artifact(incomplete)

    wrong_version = tmp_path / "wrong_version.joblib"
    joblib.dump({**good, "version": "lab11_1-something-else"}, wrong_version)
    with pytest.raises(ValueError):
        lab11_1.load_artifact(wrong_version)


def test_schema_validation_rejects_bad_records(artifact, records):
    good = dict(records[0])
    lab11_1.validate_record(good, artifact["schema"])          # must not raise

    missing = {k: v for k, v in good.items() if k != "weight_kg"}
    with pytest.raises(lab11_1.SchemaError) as err:
        lab11_1.validate_record(missing, artifact["schema"])
    assert "weight_kg" in str(err.value)                     # message names the field

    with pytest.raises(lab11_1.SchemaError):
        lab11_1.validate_record({**good, "colour": 1.0}, artifact["schema"])
    with pytest.raises(lab11_1.SchemaError):
        lab11_1.validate_record({**good, "weight_kg": "heavy"}, artifact["schema"])
    with pytest.raises(lab11_1.SchemaError):
        lab11_1.validate_record({**good, "distance_km": 10_000.0}, artifact["schema"])

    # predict_batch validates before it predicts
    with pytest.raises(lab11_1.SchemaError):
        lab11_1.predict_batch(artifact, [good, missing])


def test_predict_batch_matches_the_offline_pipeline(fitted, artifact, records):
    """The skew test: served predictions must equal the training-time pipeline."""
    served = lab11_1.predict_batch(artifact, records)
    assert len(served) == len(records)
    assert set(served[0]) == {"label", "probability"}

    frame = fitted["frame"]
    offline_labels = fitted["pipeline"].predict(frame)
    offline_proba = fitted["pipeline"].predict_proba(frame)[:, 1]
    assert [r["label"] for r in served] == [int(v) for v in offline_labels]
    assert np.allclose([r["probability"] for r in served], offline_proba, atol=1e-6)

    assert lab11_1.predict_batch(artifact, []) == []


def test_app_serves_page_health_and_predictions(artifact, records):
    client = TestClient(lab11_1.create_app(artifact))

    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "<form" in page.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": artifact["version"],
                             "n_features": len(artifact["feature_order"])}

    response = client.post("/predict", json={"records": records[:5]})
    assert response.status_code == 200
    body = response.json()
    assert body["version"] == artifact["version"]
    assert body["predictions"] == lab11_1.predict_batch(artifact, records[:5])


def test_app_answers_bad_input_with_4xx_not_500(artifact, records):
    client = TestClient(lab11_1.create_app(artifact))
    broken = {**records[0], "weight_kg": "heavy"}

    response = client.post("/predict", json={"records": [broken]})
    assert response.status_code == 400, "a bad record is the caller's fault, not a crash"
    assert "weight_kg" in str(response.json())               # useful message

    missing = {k: v for k, v in records[0].items() if k != "n_items"}
    assert client.post("/predict", json={"records": [missing]}).status_code == 400

    # a body of the wrong shape never reaches your code: pydantic rejects it
    assert 400 <= client.post("/predict", json={"rows": []}).status_code < 500


def test_benchmark_reports_percentiles_and_size(artifact, records, tmp_path):
    path = tmp_path / "sized.joblib"
    joblib.dump(artifact, path)
    result = lab11_1.benchmark(lambda batch: lab11_1.predict_batch(artifact, batch),
                             records[:20], path, n_repeats=3)

    assert set(result) >= {"n_records", "n_repeats", "p50_ms", "p95_ms", "mean_ms",
                           "single_row_rps", "batched_rps", "artifact_mb",
                           "latencies_ms"}
    assert result["n_records"] == 20 and result["n_repeats"] == 3
    assert len(result["latencies_ms"]) == 60
    assert result["p95_ms"] >= result["p50_ms"] > 0            # the tail is never below the middle
    assert np.isfinite([result["p50_ms"], result["p95_ms"], result["mean_ms"]]).all()
    assert result["batched_rps"] > result["single_row_rps"]    # batching is why serving scales
    assert 0 < result["artifact_mb"] < 10
