"""Lab 11-1 — Model deployment and inference: shipping a model as a web service.

Machine Learning Project (53744-01), Fall 2026.

Fill in every TODO block. Do NOT rename functions or change their
signatures/return types — automated (public + hidden) tests call them directly.
Run:        python src/lab11_1.py
Self-check: python -m pytest tests/ -q
Serve:      uvicorn app:app --app-dir src --port 8000     (then open http://127.0.0.1:8000/)

Nothing in this lab touches the network. The model is trained from the CSV in
data/, the page is served from a string in this file, and the tests drive the
app in-process through fastapi.testclient.TestClient.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---- Fill in your information (used in results.json) ----
STUDENT_ID = "20231879"   # TODO: your student id
STUDENT_NAME = "LeeJeongyeon"     # TODO: your name in Korean or roman letters — "홍길동" / "HongGildong"

SEED = 42  # fixed for the whole course — DO NOT CHANGE
LAB_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = LAB_ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = LAB_ROOT / "artifacts" / "delivery_model.joblib"
TARGET = "late"

# The artifact format is part of the contract. load_artifact() must reject any
# file that does not carry all of these keys. DO NOT MODIFY.
ARTIFACT_VERSION = "lab11_1-delivery-v1"
REQUIRED_ARTIFACT_KEYS = (
    "version",         # str  — which artifact this is
    "feature_order",   # list[str] — the ONLY source of column order at serving time
    "schema",          # dict — per-feature type and allowed range
    "target",          # str  — name of the predicted column
    "classes",         # list[int] — label values the model can return
    "preprocessor",    # fitted transformer, shipped WITH the model
    "model",           # fitted classifier
    "sklearn_version",  # str — what the artifact was built with
)

# Latency and throughput change from run to run. Reproducibility checks compare
# every other metric and skip these. Nothing in THIS file reads the tuple — the
# grading harness does. Keep it as is (not dead code). DO NOT MODIFY.
NONDETERMINISTIC_METRICS = (
    "latency_p50_ms", "latency_p95_ms", "latency_mean_ms",
    "single_row_rps", "batched_rps", "runtime_seconds",
)

N_SERVE = 200   # validation rows replayed through the serving path
N_REPEATS = 5   # benchmark passes over those rows


class SchemaError(ValueError):
    """DO NOT MODIFY. Raised when a request record does not match the schema.

    Task 3 maps this to HTTP 400 so that bad input never reaches the model and
    never becomes a 500.
    """


def set_seed(seed: int = SEED) -> None:
    """DO NOT MODIFY."""
    np.random.seed(seed)


def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """DO NOT MODIFY. Returns (X, y)."""
    df = pd.read_csv(path)
    return df.drop(columns=[TARGET]), df[TARGET]


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2,
               seed: int = SEED) -> tuple:
    """DO NOT MODIFY. Stratified, seeded holdout split (same idea as Lab 2)."""
    return train_test_split(X, y, test_size=test_size, random_state=seed,
                            shuffle=True, stratify=y)


def train_pipeline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """DO NOT MODIFY. The trained model you are asked to ship.

    Scaler + logistic regression, fitted on the training rows only. The model
    is not the subject of this lab; how it reaches a user is. Note that the
    classifier is fitted on STANDARDISED features — feeding raw values straight
    into it is the training/serving skew this lab is about.
    """
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(random_state=SEED, max_iter=1000))])
    pipe.fit(X_train, y_train)
    return pipe


def build_schema(X: pd.DataFrame) -> dict:
    """DO NOT MODIFY. Derives the input contract from the data the model was built on.

    Returns {feature_name: {"type": "int"|"float", "min": float, "max": float}}
    in the column order of X.
    """
    schema = {}
    for col in X.columns:
        kind = "int" if pd.api.types.is_integer_dtype(X[col]) else "float"
        schema[col] = {"type": kind,
                       "min": float(X[col].min()),
                       "max": float(X[col].max())}
    return schema


def records_from_frame(frame: pd.DataFrame, seed: int = SEED) -> list[dict]:
    """DO NOT MODIFY. Turns rows into request-shaped dicts.

    The key order of every record is shuffled on purpose. A JSON object has no
    column order, so the serving path must take its order from the artifact's
    feature_order and never from dict iteration order.
    """
    rng = np.random.default_rng(seed)
    records = []
    for row in frame.to_dict(orient="records"):
        keys = list(row)
        rng.shuffle(keys)
        records.append({k: (int(row[k]) if isinstance(row[k], (np.integer, int))
                            else float(row[k])) for k in keys})
    return records


# The page the service hands to a browser. One self-contained file: no CDN, no
# external font, no image. DO NOT MODIFY — writing HTML is not the exercise.
INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Delivery delay service — Lab 11-1</title>
<style>
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         max-width: 40rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
  h1 { font-size: 1.3rem; margin-bottom: 0.2rem; }
  p.sub { color: #555; margin-top: 0; font-size: 0.9rem; }
  label { display: block; margin: 0.6rem 0 0.15rem; font-size: 0.9rem; }
  input { width: 100%; padding: 0.4rem; font-size: 1rem; box-sizing: border-box; }
  .row { display: flex; gap: 0.6rem; flex-wrap: wrap; }
  .row > div { flex: 1 1 8rem; }
  button { margin-top: 1rem; margin-right: 0.5rem; padding: 0.5rem 1rem; font-size: 1rem; }
  #out { margin-top: 1.2rem; padding: 0.8rem; border: 1px solid #999; white-space: pre-wrap;
         font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.9rem; }
  .bad { border-color: #a00; }
</style>
</head>
<body>
<h1>Will this delivery be late?</h1>
<p class="sub">Lab 11-1 inference service. The page posts one record to
<code>POST /predict</code> and prints what comes back.</p>

<form id="f" onsubmit="return false;">
  <div class="row">
    <div><label for="distance_km">distance_km</label>
      <input id="distance_km" type="text" value="12.5"></div>
    <div><label for="weight_kg">weight_kg</label>
      <input id="weight_kg" type="text" value="3.2"></div>
    <div><label for="n_items">n_items</label>
      <input id="n_items" type="text" value="4"></div>
  </div>
  <div class="row">
    <div><label for="queue_len">queue_len</label>
      <input id="queue_len" type="text" value="12"></div>
    <div><label for="is_peak_hour">is_peak_hour (0 or 1)</label>
      <input id="is_peak_hour" type="text" value="0"></div>
  </div>
  <button id="go">Predict</button>
  <button id="bad">Send an invalid value</button>
</form>

<div id="out">Fill the form and press Predict.</div>

<script>
const FIELDS = ["distance_km", "weight_kg", "n_items", "queue_len", "is_peak_hour"];

function readForm() {
  const rec = {};
  for (const f of FIELDS) {
    const raw = document.getElementById(f).value.trim();
    const num = Number(raw);
    rec[f] = (raw === "" || Number.isNaN(num)) ? raw : num;
  }
  return rec;
}

async function send(record) {
  const out = document.getElementById("out");
  out.className = "";
  out.textContent = "waiting...";
  const t0 = performance.now();
  const res = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({records: [record]})
  });
  const ms = (performance.now() - t0).toFixed(1);
  const body = await res.json();
  if (!res.ok) {
    out.className = "bad";
    out.textContent = "HTTP " + res.status + "\\n" + JSON.stringify(body, null, 2)
                    + "\\nround trip: " + ms + " ms";
    return;
  }
  const p = body.predictions[0];
  out.textContent = (p.label === 1 ? "LATE" : "ON TIME")
                  + "\\nprobability of late: " + p.probability
                  + "\\nartifact version: " + body.version
                  + "\\nround trip: " + ms + " ms";
}

document.getElementById("go").onclick = () => send(readForm());
document.getElementById("bad").onclick = () => {
  const rec = readForm();
  rec.weight_kg = "heavy";
  send(rec);
};
</script>
</body>
</html>
"""


# ============ TODO (Task 1): one file that carries everything =================
def save_artifact(pipeline: Pipeline, feature_order: list[str], schema: dict,
                  path: str | Path) -> Path:
    """Bundle the trained pipeline into ONE artifact file and write it to `path`.

    A `.joblib` of a bare classifier is not enough to serve a model. The
    artifact must also carry the preprocessing that was fitted at training
    time, the feature order, the input schema, and a version string.

    Build a dict with exactly the keys in REQUIRED_ARTIFACT_KEYS:
      version         = ARTIFACT_VERSION
      feature_order   = list(feature_order)          (a copy, not the caller's list)
      schema          = dict(schema)                 (a copy)
      target          = TARGET
      classes         = [int(c) for c in pipeline.named_steps["clf"].classes_]
      preprocessor    = pipeline.named_steps["scaler"]   (already fitted)
      model           = pipeline.named_steps["clf"]      (already fitted)
      sklearn_version = sklearn.__version__

    Then create the parent directory if needed, write the dict with
    joblib.dump(artifact, path), and return Path(path).
    """
    # raise NotImplementedError

    # 1. pipeline.named_steps에서 학습된 scaler와 clf 추출
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    # 2. artifact 딕셔너리에 필수 키 8개 구성
    #    version은 ARTIFACT_VERSION, target은 TARGET 사용
    #    feature_order는 list(), schema는 dict()로 복사
    #    classes는 clf.classes_의 원소를 int로 변환한 리스트 사용
    #    preprocessor는 scaler, model은 clf 사용
    #    sklearn_version은 sklearn.__version__ 사용
    artifact = {
        "version": ARTIFACT_VERSION,
        "feature_order": list(feature_order),
        "schema": dict(schema),
        "target": TARGET,
        "classes": [int(c) for c in clf.classes_],
        "preprocessor": scaler,
        "model": clf,
        "sklearn_version": sklearn.__version__
    }

    # 3. path를 Path로 변환하고 상위 디렉터리 없으면 생성
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 4. joblib.dump로 저장한 뒤 Path 객체 반환
    joblib.dump(artifact, path)
    return path


def load_artifact(path: str | Path) -> dict:
    """Read an artifact back and check that it is usable before anything else does.

    Steps:
      1. joblib.load(path).
      2. If the result is not a dict, raise ValueError.
      3. If any key of REQUIRED_ARTIFACT_KEYS is missing, raise ValueError whose
         message names the missing key(s).
      4. If artifact["version"] != ARTIFACT_VERSION, raise ValueError.
      5. Return the dict.

    Failing loudly here is the point: a service that loads a half-built artifact
    starts up fine and returns wrong numbers.
    """
    # raise NotImplementedError

    # 1. joblib.load로 파일 읽음
    artifact = joblib.load(path)

    # 2. 로드한 객체가 dict가 아니면 ValueError 발생
    if not isinstance(artifact, dict):
        raise ValueError("Loaded artifact is not a dict")

    # 3. REQUIRED_ARTIFACT_KEYS 중 누락된 키가 있으면 키 이름을 담아 ValueError 발생
    missing_keys = [k for k in REQUIRED_ARTIFACT_KEYS if k not in artifact]
    if missing_keys:
        raise ValueError(f"Missing keys in artifact: {missing_keys}")

    # 4. version이 ARTIFACT_VERSION과 다르면 ValueError 발생
    if artifact.get("version") != ARTIFACT_VERSION:
        raise ValueError(f"Artifact version mismatch: {artifact.get('version')}")

    # 5. 검사 통과한 artifact 반환
    return artifact

# ============================ END TODO (Task 1) ==============================


# ============ TODO (Task 2): the inference path ==============================
def validate_record(record: dict, schema: dict) -> None:
    """Check one request record against the schema. Return None, or raise SchemaError.

    Check in this order, and put the offending feature name in every message:
      1. missing feature:   a key of `schema` that is not in `record`
      2. unknown feature:   a key of `record` that is not in `schema`
      3. not a number:      bool, str, None, list ... are all invalid.
         `bool` counts as invalid even though Python calls it an int.
         NaN and infinity are invalid too (check with np.isfinite).
         JSON parsers in Python accept NaN, so a request can carry one.
      4. int feature with a fractional value: schema type "int" and
         float(value) != int(float(value))  ->  invalid (3.0 is fine, 3.5 is not)
      5. out of range:      value < schema[name]["min"] or > schema[name]["max"]

    A useful message ("missing feature: 'weight_kg'") is what turns a 500 into a
    400 the caller can act on, so write messages you would want to receive.
    """
    # raise NotImplementedError

    # 1. schema에 있고 record에 없는 특성 검사
    missing_features = [k for k in schema if k not in record]
    if missing_features:
        raise SchemaError(f"missing feature: {missing_features[0]}")

    # 2. record에 있고 schema에 없는 특성 검사
    unknown_features = [k for k in record if k not in schema]
    if unknown_features:
        raise SchemaError(f"unknown feature: {unknown_features[0]}")
    
    # 3. bool, np.bool_, 숫자 이외의 타입 거부 및 np.isfinite로 NaN과 무한대 검사
    for k, v in record.items():
        if isinstance(v, bool) or isinstance(v, np.bool_):
            raise SchemaError(f"not a number: {k}")
        if not isinstance(v, (int, float, np.integer, np.floating)):
            raise SchemaError(f"not a number: {k}")
        if not np.isfinite(v):
            raise SchemaError(f"not a number: {k}")
    
    # 4. 정수 특성에서 소수부 검사. 3.0은 허용, 3.5는 거부
    for k, v in record.items():
        if schema[k]["type"] == "int" and float(v) != int(float(v)):
            raise SchemaError(f"not an integer: {k}")
    
    # 5. schema의 min 이상, max 이하인지 검사. 양쪽 경계값 허용
    # 6. 각 검사 실패 시 특성명과 이유를 담아 SchemaError 발생. 전부 통과하면 None 반환
    for k, v in record.items():
        if "min" in schema[k] and v < schema[k]["min"]:
            raise SchemaError(f"out of range: {k}")
        if "max" in schema[k] and v > schema[k]["max"]:
            raise SchemaError(f"out of range: {k}")

def predict_batch(artifact: dict, records: list[dict]) -> list[dict]:
    """Run records through the SERVED path and return one result per record.

    Steps:
      1. If `records` is empty, return [].
      2. validate_record(r, artifact["schema"]) for every record, in order.
         The first bad record raises, so nothing partly-scored is returned.
      3. Build a pandas.DataFrame of floats whose columns are, in this order,
         artifact["feature_order"]. Take the order from the artifact, never
         from record.keys() — JSON objects carry no column order. The
         preprocessor was fitted on a frame with these column names, so a
         frame is what it expects back.
      4. Apply the SHIPPED preprocessing: artifact["preprocessor"].transform(...)
      5. Predict with artifact["model"] on the transformed array:
         labels from .predict, probability of class 1 from .predict_proba.

    Returns:
        [{"label": int, "probability": float}, ...] — one dict per input record,
        in input order, with probability rounded to 6 decimals.

    Skipping step 4 is training/serving skew. The tests compare these
    predictions against the offline training-time pipeline on the same rows.
    """
    # raise NotImplementedError

    # 1. records가 비어 있으면 [] 반환
    if not records:
        return []
    
    # 2. 모든 레코드를 입력 순서대로 validate_record로 검증
    for r in records:
        validate_record(r, artifact["schema"])
    
    # 3. artifact["feature_order"]를 열 순서로 사용해 float DataFrame 생성
    import pandas as pd
    df = pd.DataFrame([{k: float(r[k]) for k in artifact["feature_order"]} for r in records])
    
    # 4. artifact["preprocessor"].transform으로 입력 변환
    X = artifact["preprocessor"].transform(df)
    
    # 5. 저장된 모델의 predict로 라벨, predict_proba로 확률 계산
    y_pred = artifact["model"].predict(X)
    y_prob = artifact["model"].predict_proba(X)
    
    # 6. artifact["classes"].index(1)로 클래스 1의 확률 열 선택
    prob_class_1 = y_prob[:, artifact["classes"].index(1)]
    
    # 7. 라벨은 int, 확률은 소수점 6자리로 반올림한 float로 변환
    labels = [int(label) for label in y_pred]
    probabilities = [round(float(p), 6) for p in prob_class_1]
    
    # 8. {"label": 라벨, "probability": 확률}을 입력 순서대로 리스트에 담아 반환
    return [{"label": l, "probability": p} for l, p in zip(labels, probabilities)]


# ============================ END TODO (Task 2) ==============================


# ============ TODO (Task 3): the web app =====================================
def create_app(artifact: dict) -> FastAPI:
    """Build the FastAPI application that serves `artifact`.

    Three routes, exactly these paths:

      GET  /          -> the page. Return fastapi.responses.HTMLResponse(INDEX_HTML)
                         so the browser renders it instead of downloading it.
      GET  /health    -> 200 with JSON
                         {"status": "ok",
                          "version": artifact["version"],
                          "n_features": len(artifact["feature_order"])}
      POST /predict   -> body {"records": [ {...}, ... ]}
                         200 with {"version": artifact["version"],
                                   "predictions": [ {"label":…, "probability":…}, … ]}

    Declare the request body with a pydantic BaseModel that has one field,
    `records: list[dict]`. That model is the outer contract: a body with the
    wrong shape is rejected by FastAPI with 422 before your code runs.

    Bad records must come back as 400, not 500. Catch SchemaError from
    predict_batch and re-raise it as
        fastapi.HTTPException(status_code=400, detail=str(exc))
    An uncaught exception is a 500 and a stack trace in the server log, which
    tells the caller nothing about which field was wrong.

    Return the FastAPI instance. Do not call uvicorn here — the tests drive this
    object in-process, and `uvicorn app:app` serves it for real.
    """
    # raise NotImplementedError

    # 1. BaseModel, HTTPException, HTMLResponse를 함수 내부에서 import하고 FastAPI 인스턴스 생성
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel
    app = FastAPI()
    
    # 2. BaseModel을 상속해 records: list[dict] 필드 하나를 가진 요청 본문 클래스 선언
    class PredictRequest(BaseModel):
        records: list[dict]
    
    @app.get("/", response_class=HTMLResponse)
    def read_index():
        return HTMLResponse(INDEX_HTML)

    # 4. GET /health에서 status="ok", version, n_features 반환
    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": artifact["version"],
            "n_features": len(artifact["feature_order"])
        }

    # 5. POST /predict 함수 인자에 요청 본문 클래스를 타입으로 지정. 본문 형식 오류는 FastAPI가 422 처리
    @app.post("/predict")
    def predict(body: PredictRequest):
        try:
            predictions = predict_batch(artifact, body.records)
        except SchemaError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "version": artifact["version"],
            "predictions": predictions
        }
    
    # 6. 라우트 등록을 마친 FastAPI 인스턴스 반환
    return app


# ============================ END TODO (Task 3) ==============================


# ============ TODO (Task 4): what serving costs ==============================
def benchmark(predict_fn, records: list[dict], artifact_path: str | Path,
              n_repeats: int = N_REPEATS) -> dict:
    """Measure the serving cost of `predict_fn`, which maps records -> results.

    `predict_fn` is a black box here. main() passes one that posts to /predict,
    so the numbers include JSON encoding, validation, and routing, not only the
    model call. Anything callable with a list of records works.

    Two regimes, the same total work in both:
      single-row: n_repeats passes over `records`, calling predict_fn([r]) once
                  per record. Time EACH call separately with time.perf_counter()
                  and keep every duration in milliseconds. These are the
                  per-request latencies a caller experiences.
      batched:    n_repeats calls of predict_fn(records), the whole list at once.
                  Time each call; you only need the total.

    Report percentiles, not just the mean. Use numpy.percentile on the
    single-row latencies for p50 and p95. A long right tail pulls the mean above
    p50, and a few very slow calls can even push it above p95, so the mean alone
    does not tell you what callers see.

    Returns a dict with these keys:
        "n_records"    int   len(records)
        "n_repeats"    int   n_repeats
        "p50_ms"       float 50th percentile of the single-row latencies
        "p95_ms"       float 95th percentile of the single-row latencies
        "mean_ms"      float mean of the single-row latencies
        "single_row_rps" float  (n_repeats * n_records) / total single-row
                                seconds, where "total single-row seconds" is
                                the SUM of the measured per-call latencies
                                (sum(latencies_ms) / 1000), not the wall-clock
                                time of the loop
        "batched_rps"    float  (n_repeats * n_records) / total batched seconds
                                (same rule: the sum of the measured batch-call
                                durations)
        "artifact_mb"    float  size of the file at artifact_path, in MiB
                                (bytes / 1024 / 1024), rounded to 4 decimals
        "latencies_ms"   list[float]  every single-row latency, in call order
                                      (length n_repeats * n_records)

    Round the float scalars to 4 decimals. Leave "latencies_ms" unrounded; the
    notebook plots it.
    """
    # raise NotImplementedError

    # 1. n_repeats번 전체 records 순회. 각 레코드에 대해 predict_fn([record]) 호출
    latencies_ms = []
    for _ in range(n_repeats):
        for record in records:
              # 2. 단건 호출마다 perf_counter()로 시간 측정 후 ms로 바꿔 latencies_ms에 순서대로 저장
              start = time.perf_counter()
              predict_fn([record])
              end = time.perf_counter()
              latencies_ms.append((end - start) * 1000)
    
    # 3. n_repeats번 predict_fn(records) 호출. 배치 호출별 경과 시간을 초 단위로 합산
    batch_latencies_s = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        predict_fn(records)
        end = time.perf_counter()
        batch_latencies_s.append(end - start)
    
    # 4. latencies_ms에서 np.percentile로 p50과 p95, np.mean으로 평균 계산
    p50_ms = np.percentile(latencies_ms, 50)
    p95_ms = np.percentile(latencies_ms, 95)
    mean_ms = np.mean(latencies_ms)
    
    # 5. 총 처리 레코드 수를 len(records) * n_repeats로 계산
    n_records = len(records)
    total_records = n_records * n_repeats
    
    # 6. 단건 RPS는 총 처리 레코드 수를 sum(latencies_ms) / 1000으로 나눠 계산
    single_rps = total_records / (sum(latencies_ms) / 1000)
    
    # 7. 배치 RPS는 총 처리 레코드 수를 배치 호출별 경과 시간의 합으로 나눠 계산
    batched_rps = total_records / sum(batch_latencies_s)
    
    # 8. Path(artifact_path).stat().st_size를 1024**2로 나눠 artifact 크기를 MiB로 계산
    artifact_size_mib = Path(artifact_path).stat().st_size / 1024**2
    
    # 9. n_records와 n_repeats는 int, 지연 시간 요약값과 RPS 및 크기는 소수점 4자리 float로 반환
    p50_ms = float(round(p50_ms, 4))
    p95_ms = float(round(p95_ms, 4))
    mean_ms = float(round(mean_ms, 4))
    single_rps = float(round(single_rps, 4))
    batched_rps = float(round(batched_rps, 4))
    artifact_size_mib = float(round(artifact_size_mib, 4))
    
    # 10. latencies_ms는 각 측정값을 반올림 없이 반환 딕셔너리에 포함
    return {
        "n_records": n_records,
        "n_repeats": n_repeats,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "mean_ms": mean_ms,
        "single_row_rps": single_rps,
        "batched_rps": batched_rps,
        "artifact_mb": artifact_size_mib,
        "latencies_ms": latencies_ms
    }


# ============================ END TODO (Task 4) ==============================


def main() -> dict:
    """DO NOT MODIFY. Writes results.json with the course-wide schema."""
    set_seed()
    t0 = time.time()

    X, y = load_data(DATA_PATH)
    X_tr, X_val, y_tr, y_val = split_data(X, y)
    pipeline = train_pipeline(X_tr, y_tr)
    val_accuracy = float(np.mean(pipeline.predict(X_val) == y_val))

    feature_order = list(X.columns)
    schema = build_schema(X)

    # Task 1: ship it, then read it back the way a server would.
    save_artifact(pipeline, feature_order, schema, ARTIFACT_PATH)
    artifact = load_artifact(ARTIFACT_PATH)

    # Task 2: replay validation rows through the serving path.
    frame = X_val.head(N_SERVE)
    records = records_from_frame(frame)
    served = predict_batch(artifact, records)
    served_labels = np.array([r["label"] for r in served])
    offline_labels = pipeline.predict(frame)
    skew_mismatches = int(np.sum(served_labels != offline_labels))

    # The broken path, for the report: raw values into a model trained on
    # standardised features. Computed here so every report has the same number.
    raw = frame[feature_order].to_numpy(dtype=float)
    raw_labels = artifact["model"].predict(raw)
    raw_input_label_changes = int(np.sum(raw_labels != offline_labels))

    # Task 3: drive the app in-process. No port is opened.
    client = TestClient(create_app(artifact))
    health = client.get("/health")
    page = client.get("/")
    good = client.post("/predict", json={"records": records[:3]})
    bad = client.post("/predict", json={"records": [{**records[0], "weight_kg": "heavy"}]})

    # Task 4: what serving costs. Measured THROUGH the app, so the numbers
    # include JSON encoding, validation, and routing, not just the model call.
    def serve(batch: list[dict]) -> list[dict]:
        return client.post("/predict", json={"records": batch}).json()["predictions"]

    bench = benchmark(serve, records, ARTIFACT_PATH)

    results = {
        "lab": "lab11_1",
        "student_id": STUDENT_ID,
        "name": STUDENT_NAME,
        "seed": SEED,
        "metrics": {
            "n_samples": int(len(X)),
            "n_features": int(len(feature_order)),
            "positive_rate": float(round(y.mean(), 4)),
            "val_accuracy": float(round(val_accuracy, 4)),
            "artifact_version": artifact["version"],
            "artifact_mb": bench["artifact_mb"],
            "n_records_served": int(len(records)),
            "skew_mismatches": skew_mismatches,
            "raw_input_label_changes": raw_input_label_changes,
            "health_status": int(health.status_code),
            "page_status": int(page.status_code),
            "predict_status": int(good.status_code),
            "bad_request_status": int(bad.status_code),
            "latency_p50_ms": bench["p50_ms"],
            "latency_p95_ms": bench["p95_ms"],
            "latency_mean_ms": bench["mean_ms"],
            "single_row_rps": bench["single_row_rps"],
            "batched_rps": bench["batched_rps"],
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out = LAB_ROOT / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
