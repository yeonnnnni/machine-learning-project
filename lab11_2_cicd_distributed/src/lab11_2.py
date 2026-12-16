"""Lab 11-2 — CI/CD pipelines and distributed execution: work other people can run.

Machine Learning Project (53744-01), Fall 2026.

Fill in every TODO block. Do NOT rename functions or change their
signatures/return types — automated (public + hidden) tests call them directly.
Run:        python src/lab11_2.py
Self-check: python -m pytest tests/ -q

Nothing here touches the network and nothing runs in a container. The "CI
server" is the runner in Task 1 and the "cluster" is a pool of local processes.

Module-level imports are standard library only, on purpose. Every worker
process imports this module before it can run anything (macOS and Windows start
workers with `spawn`), so an expensive import here is paid once per worker, per
pool. pandas is imported inside load_data() for that reason.
"""
import concurrent.futures
import hashlib
import json
import platform
import random
import shutil
import tempfile
import time
from collections import namedtuple
from pathlib import Path

# ---- Fill in your information (used in results.json) ----
STUDENT_ID = "20231879"   # TODO: your student id
STUDENT_NAME = "LeeJeongyeon"     # TODO: your name in Korean or roman letters — "홍길동" / "HongGildong"

SEED = 42  # fixed for the whole course — DO NOT CHANGE
LAB_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = LAB_ROOT / "data" / "eval_shards.csv"
ARTIFACT_PATH = LAB_ROOT / "artifacts" / "eval_run.json"

# The artifact contract. DO NOT MODIFY.
JOB_NAME = "lab11_2-eval-fingerprints"
ARTIFACT_VERSION = "lab11_2-eval-v1"
MANIFEST_KEYS = (
    "artifact_version",   # str  — which artifact format this is
    "payload_sha256",     # str  — hash of the payload file's bytes
    "n_bytes",            # int  — size of the payload file
    "inputs",             # dict — what the job was run on
    "env",                # dict — the pins the job was built with
    "manifest_sha256",    # str  — hash of every other key above
)

WORKER_COUNTS = (1, 2, 4)   # the scaling study in Task 4
IDEMPOTENCY_PROBE = 5       # shards replayed twice to check idempotency
SHARD_COLUMNS = ("shard_id", "slice_name", "n_rows", "row_seed")

# Wall-clock numbers move from run to run and from machine to machine.
# Reproducibility checks compare every other metric and skip these. DO NOT MODIFY.
NONDETERMINISTIC_METRICS = (
    "seconds_1", "seconds_2", "seconds_4",
    "speedup_2", "speedup_4", "efficiency_2", "efficiency_4",
    "best_n_workers", "runtime_seconds",
)

# A pipeline stage: a name and a callable taking the shared context.
# DO NOT MODIFY.
Stage = namedtuple("Stage", ("name", "run"))


class PartitionError(RuntimeError):
    """DO NOT MODIFY. Raised when processing one partition fails.

    Task 3 wraps whatever a worker raised in this, naming the partition. A
    worker that dies quietly is worse than one that crashes loudly: the job
    returns a short answer and nothing says so.
    """


def set_seed(seed: int = SEED) -> None:
    """DO NOT MODIFY."""
    random.seed(seed)


def load_data(path: str | Path) -> list[dict]:
    """DO NOT MODIFY. Reads the shard manifest into a list of plain dicts.

    Plain dicts, not a DataFrame: every item crosses a process boundary by
    pickle, and a dict of ints is cheap to send. pandas is imported here rather
    than at module level because worker processes import this module.
    """
    import pandas as pd

    frame = pd.read_csv(path)
    return [{"shard_id": int(row.shard_id), "slice_name": str(row.slice_name),
             "n_rows": int(row.n_rows), "row_seed": int(row.row_seed)}
            for row in frame.itertuples(index=False)]


def canonical_json(obj) -> bytes:
    """DO NOT MODIFY. One byte string per value, on every machine.

    Keys sorted, no incidental whitespace, UTF-8. Two runs that agree on the
    value agree on the bytes, which is what makes a content hash comparable.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """DO NOT MODIFY."""
    return hashlib.sha256(data).hexdigest()


def digest_of(obj) -> str:
    """DO NOT MODIFY. Content hash of any JSON-serialisable value."""
    return sha256_hex(canonical_json(obj))


def current_env(overrides: dict | None = None) -> dict:
    """DO NOT MODIFY. The pins this process is running with.

    `overrides` lets main() and the tests pretend to be a different machine
    without installing anything.
    """
    import pandas as pd

    env = {"python": platform.python_version(),
           "pandas": pd.__version__,
           "platform": platform.system()}
    if overrides:
        env.update(overrides)
    return env


def shard_fingerprint(shard: dict) -> dict:
    """DO NOT MODIFY. The unit of work: one shard in, one fingerprint out.

    A stand-in for scoring a shard of the evaluation set. Real per-row work is
    replaced by one SHA-256 update per row, so the cost is proportional to
    n_rows, the result depends only on the shard, and it is identical on every
    machine. Everything this lab measures needs exactly those three properties.
    """
    h = hashlib.sha256(f"{shard['shard_id']}:{shard['row_seed']}".encode("utf-8"))
    for _ in range(int(shard["n_rows"])):
        h = hashlib.sha256(h.digest())
    return {"shard_id": int(shard["shard_id"]),
            "n_rows": int(shard["n_rows"]),
            "fingerprint": h.hexdigest()[:16]}


def process_partition(shards: list[dict]) -> list[dict]:
    """DO NOT MODIFY. The function the workers run: a partition in, its results out.

    Defined at module level, and it must stay there. A worker started with
    `spawn` receives this function by name and imports this module to find it;
    a closure or a lambda cannot be sent that way and raises a pickling error.
    """
    return [shard_fingerprint(s) for s in shards]


def manifest_path(path: str | Path) -> Path:
    """DO NOT MODIFY. The manifest that belongs to a payload file.

    artifacts/eval_run.json -> artifacts/eval_run.manifest.json
    """
    return Path(path).with_suffix(".manifest.json")


# ============ TODO (Task 1): the pipeline runner ============================
def run_stage(stage: Stage, ctx: dict) -> dict:
    """Run one stage and report what happened, whatever happens.

    `stage.run(ctx)` returns an (ok, message) pair. `ctx` is the shared
    dictionary every stage reads from and writes to, so one stage can hand its
    output to the next.

    Steps:
      1. Read the clock with time.perf_counter().
      2. Call stage.run(ctx). Coerce what comes back to (bool(ok), str(message)).
      3. If the call RAISES, that is a failed stage, not a failed runner. Catch
         Exception and use ok=False with message f"{type(exc).__name__}: {exc}".
         A runner that dies with the stage it was running reports nothing at
         all: not which stage failed, not how far the pipeline got.
      4. Read the clock again.

    Returns:
        {"name": stage.name, "ok": bool, "message": str, "duration_ms": float}
        with duration_ms in milliseconds, rounded to 3 decimals.
    """
    # raise NotImplementedError

    # 1. time.perf_counter()로 단계 시작 시각 기록
    start = time.perf_counter()

    # 2. try 안에서 stage.run(ctx) 호출 후 ok와 message를 각각 bool과 str로 변환
    try:
        ok, message = stage.run(ctx)
        ok = bool(ok)
        message = str(message)
    
    # 3. Exception 발생 시 ok=False 설정 및 "{예외 클래스 이름}: {예외 메시지}" 형식으로 기록
    except Exception as exc:
        ok = False
        message = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()

    # 4. 실행 시간에 1000을 곱해 밀리초로 변환하고 소수점 셋째 자리까지 반올림
    duration_ms = round((end - start) * 1000, 3)

    # 5. name, ok, message, duration_ms를 담은 딕셔너리 반환
    return {"name": stage.name, "ok": ok, "message": message, "duration_ms": duration_ms}


def run_pipeline(stages: list, ctx: dict) -> dict:
    """Run stages in order and stop at the first failure.

    This is what a pipeline buys you: the same checks, in the same order, every
    time, and nothing downstream of a failure runs. Publishing an artifact whose
    tests failed is worse than publishing nothing.

    Steps:
      1. Read the clock.
      2. For each stage in order, call run_stage(stage, ctx) and keep the record.
      3. The moment a record has ok=False, remember that stage's name and STOP.
         Do not run the remaining stages.
      4. Read the clock again.

    Returns:
        {"ok":           True only if every stage ran and passed,
         "failed_stage": the name of the stage that failed, or None,
         "stages":       the records from run_stage, only for stages that ran,
         "n_run":        how many stages ran,
         "n_skipped":    len(stages) - n_run,
         "total_ms":     float, milliseconds for the whole pipeline, 3 decimals}

    An empty list of stages is a pipeline that passes with nothing in it.
    """
    # raise NotImplementedError

    # 1. 전체 시작 시각 기록, 빈 records 리스트와 failed_stage=None 준비
    start = time.perf_counter()
    records = []
    failed_stage = None

    # 2. stages를 순서대로 돌면서 같은 ctx를 run_stage에 전달하고 실행 기록 추가
    for stage in stages:
        record = run_stage(stage, ctx)
        records.append(record)
        # 3. 실패 기록 추가 직후 해당 단계 이름을 failed_stage에 저장하고 break
        if not record["ok"]:
            failed_stage = stage.name
            break
    
    # 4. n_run은 records 길이, n_skipped는 전체 단계 수에서 n_run을 뺀 값으로 계산
    n_run = len(records)
    n_skipped = len(stages) - n_run
    
    # 5. 전체 실행 시간을 밀리초로 변환하고 소수점 셋째 자리까지 반올림
    end = time.perf_counter()
    total_ms = round((end - start) * 1000, 3)
    
    # 6. failed_stage가 None이면 성공으로 판정. 빈 stages도 성공 처리
    ok = failed_stage is None
    
    # 7. ok, failed_stage, stages, n_run, n_skipped, total_ms 반환
    return {
        "ok": ok,
        "failed_stage": failed_stage,
        "stages": records,
        "n_run": n_run,
        "n_skipped": n_skipped,
        "total_ms": total_ms
    }


# ============================ END TODO (Task 1) ==============================


# ============ TODO (Task 2): a versioned artifact you can check ==============
def build_artifact(payload: dict, inputs: dict, env: dict,
                   path: str | Path) -> dict:
    """Write the payload and a manifest that pins what produced it.

    "It works on my machine" is a claim nobody else can check. A manifest turns
    it into two hashes and a short list of pins, which anybody can check in a
    second.

    Steps:
      1. Create the parent directory of `path` if it does not exist.
      2. payload_bytes = canonical_json(payload). Write those bytes to `path`.
         Use canonical_json rather than json.dump: two machines must produce
         the same bytes for the same value, or the hashes below mean nothing.
      3. Build the covered part of the manifest, exactly these five keys:
             "artifact_version" = ARTIFACT_VERSION
             "payload_sha256"   = sha256_hex(payload_bytes)
             "n_bytes"          = len(payload_bytes)
             "inputs"           = dict(inputs)   (a copy, not the caller's dict)
             "env"              = dict(env)      (a copy)
      4. manifest = that dict, plus "manifest_sha256" = digest_of(covered part).
         The hash must cover EVERY other key. A manifest hash that leaves out
         "inputs" cannot tell you that the job ran on a different dataset.
      5. Write the manifest to manifest_path(path) as JSON text
         (json.dumps(manifest, indent=2, sort_keys=True), UTF-8).

    Returns:
        the manifest dict, carrying all six keys of MANIFEST_KEYS.
    """
    # raise NotImplementedError

    # 1. path를 Path로 변환하고 부모 폴더 생성
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # 2. canonical_json(payload)로 payload_bytes 생성 및 write_bytes로 파일 저장
    payload_bytes = canonical_json(payload)
    path.write_bytes(payload_bytes)
    
    # 3. artifact_version, payload_sha256, n_bytes, inputs, env로 covered 딕셔너리 구성
    #    payload_sha256은 sha256_hex(payload_bytes), n_bytes는 len(payload_bytes) 사용
    #    inputs와 env는 dict(...)로 복사
    covered = {
        "artifact_version": ARTIFACT_VERSION,
        "payload_sha256": sha256_hex(payload_bytes),
        "n_bytes": len(payload_bytes),
        "inputs": dict(inputs),
        "env": dict(env)
    }
    
    # 4. digest_of(covered)로 다섯 필드를 해시하고 manifest_sha256으로 추가
    manifest = dict(covered)
    manifest["manifest_sha256"] = digest_of(covered)
    
    # 5. json.dumps(manifest, indent=2, sort_keys=True)로 UTF-8 JSON 생성
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    
    # 6. manifest_path(path)에 JSON 저장 후 manifest 딕셔너리 반환
    manifest_path(path).write_bytes(manifest_json)
    return manifest


def verify_artifact(path: str | Path, env: dict) -> tuple[bool, list[str]]:
    """Check an artifact you did not build, before you trust it.

    `env` describes the machine that is about to USE the artifact. The manifest
    carries the environment it was BUILT with. When the two disagree, say so
    instead of running anyway.

    Collect every problem you find, in this order, each one a string that names
    the thing that is wrong:
      1. `path` does not exist, or manifest_path(path) does not exist. Report
         what is missing and return immediately: there is nothing else to check.
      2. a key of MANIFEST_KEYS is missing from the manifest. Report each one
         and return immediately, for the same reason.
      3. manifest["artifact_version"] != ARTIFACT_VERSION.
      4. the payload file's length != manifest["n_bytes"].
      5. sha256_hex(payload bytes) != manifest["payload_sha256"]. The message
         must contain the word "hash" (e.g. "payload hash mismatch") — the
         tests look for it.
      6. digest_of(the five covered keys) != manifest["manifest_sha256"], which
         means the manifest itself was edited after it was written.
      7. for each key in manifest["env"], env.get(key) != manifest["env"][key].
         Name the key and both values. That message is the whole reason anyone
         reads a build log.

    Returns:
        (ok, problems), where ok is True only when `problems` is empty.
    """
    # raise NotImplementedError

    # 1. payload와 manifest 파일 확인. 빠진 파일을 모두 기록한 후 (False, problems) 반환
    problems = []
    payload = Path(path)
    manifest_file = manifest_path(payload)

    if not payload.exists():
        problems.append(f"missing payload: {payload}")
    if not manifest_file.exists():
        problems.append(f"missing manifest: {manifest_file}")
    if problems:
        return False, problems

    # 2. manifest JSON 읽기. MANIFEST_KEYS 중 빠진 키를 모두 기록한 후 (False, problems) 반환
    import json
    with open(manifest_file, "r") as f:
        manifest = json.load(f)
    for key in MANIFEST_KEYS:
        if key not in manifest:
            problems.append(f"missing manifest key: {key}")
    if problems:
        return False, problems
    
    # 3. artifact_version이 ARTIFACT_VERSION과 다르면 problems에 추가
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        problems.append(f"artifact_version mismatch: {manifest.get('artifact_version')} != {ARTIFACT_VERSION}")
    
    # 4. payload를 read_bytes로 읽고 실제 바이트 길이가 n_bytes와 다르면 problems에 추가
    payload_bytes = payload.read_bytes()
    if len(payload_bytes) != manifest.get("n_bytes"):
        problems.append(f"payload length mismatch: {len(payload_bytes)} != {manifest.get('n_bytes')}")
    
    # 5. 실제 바이트의 SHA-256이 payload_sha256과 다르면 "payload hash mismatch" 추가
    import hashlib
    payload_hash = hashlib.sha256(payload_bytes).hexdigest()
    if payload_hash != manifest.get("payload_sha256"):
        problems.append("payload hash mismatch")
    
    # 6. manifest_sha256을 제외한 다섯 필드를 다시 해시하고 불일치 시 problems에 추가
    covered = {
        key: manifest[key]
        for key in MANIFEST_KEYS
        if key != "manifest_sha256"
    }
    if digest_of(covered) != manifest["manifest_sha256"]:
        problems.append("manifest hash mismatch")
    
    # 7. manifest["env"]의 키마다 env.get(key)와 비교하고 불일치 시 키와 두 값 기록
    for key, build_value in manifest["env"].items():
        run_value = env.get(key)
        if run_value != build_value:
            problems.append(
                f"env mismatch for {key}: build={build_value!r}, run={run_value!r}"
            )
    # 8. (not problems, problems) 반환
    return not problems, problems

# ============================ END TODO (Task 2) ==============================


# ============ TODO (Task 3): split the work, put it back together ============
def map_partitions(fn, items: list, n_workers: int) -> list:
    """Split `items` into contiguous partitions, run `fn` on each, concatenate.

    `fn` maps a list of items to a list of results. The answer must not depend
    on how many workers ran it: map_partitions(fn, items, 1),
    map_partitions(fn, items, 2) and map_partitions(fn, items, 4) must be equal,
    element for element.

    Steps:
      1. n_workers < 1 is a caller error: raise ValueError.
      2. Empty `items`: return [].
      3. k = min(n_workers, len(items)). Split `items` into k CONTIGUOUS
         partitions whose sizes differ by at most one, larger ones first: with
         q, r = divmod(len(items), k), the first r partitions hold q + 1 items
         and the rest hold q. Ten items over four workers gives 3, 3, 2, 2, in
         that order. Every item lands in exactly one partition.
      4. k == 1: call fn on the single partition in THIS process. Do not build
         a pool for one worker. It would only add start-up cost to the number
         everything else in the lab is measured against.
      5. k > 1: run the partitions in
         concurrent.futures.ProcessPoolExecutor(max_workers=k), inside a
         `with` block so the pool is shut down even when something raises.
         Processes, not threads: the workload is CPU-bound Python, and threads
         would take turns holding the GIL instead of running side by side.
         Keep track of WHICH partition each result belongs to.
      6. If a worker raises, do not lose it and do not carry on with a short
         answer. Raise PartitionError(f"partition {i} failed: {exc}") naming the
         partition index i (if several partitions fail at once, naming any one
         of them is fine). Do this at every worker count, so that a failure
         looks the same however the job was run.
      7. Concatenate the partition results in PARTITION-INDEX order, never in
         the order the workers finished. Partitions finish in whatever order the
         operating system decides, and in this lab partition 0 holds the biggest
         shards, so it usually finishes last. Ordering by index is what makes
         the answer identical at 1, 2 and 4 workers.

    Returns:
        one flat list: partition 0's results, then partition 1's, and so on.
    """
    # raise NotImplementedError

    # 1. n_workers가 1 미만이면 ValueError 발생
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")
    
    # 2. items가 비어 있으면 빈 리스트 반환
    if not items:
        return []
    
    # 3. k = min(n_workers, len(items)), q, r = divmod(len(items), k) 계산
    k = min(n_workers, len(items))
    q, r = divmod(len(items), k)
    
    # 4. 앞 r개 파티션은 q+1개씩, 나머지는 q개씩 연속 슬라이스로 분할
    partitions = []
    start = 0
    for i in range(k):
        end = start + q + 1 if i < r else start + q
        partitions.append(items[start:end])
        start = end
    
    # 5. k가 1이면 현재 프로세스에서 fn(partitions[0]) 실행 후 반환
    #    예외 발생 시 "partition 0 failed: ..."를 담은 PartitionError 발생
    if k == 1:
        try:
            return fn(partitions[0])
        except Exception as exc:
            raise PartitionError(f"partition 0 failed: {exc}") from exc
    
    # 6. k가 2 이상이면 ProcessPoolExecutor(max_workers=k)를 with 문으로 열고
    #    모든 파티션을 인덱스 순서대로 제출해 futures 리스트 구성
    if k > 1:
        from concurrent.futures import ProcessPoolExecutor
        futures = []
        with ProcessPoolExecutor(max_workers=k) as executor:
            for i in range(k):
                futures.append(executor.submit(fn, partitions[i]))
                
        # 7. enumerate(futures)로 인덱스 순서대로 future.result() 조회
        #    예외 발생 시 "partition {i} failed: ..."를 담은 PartitionError 발생
        results = []
        for i, future in enumerate(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                raise PartitionError(f"partition {i} failed: {exc}") from exc

        # 8. 성공한 결과를 extend로 이어 붙인 뒤 하나의 리스트로 반환
        final_result = []
        for res in results:
            final_result.extend(res)
        return final_result

# ============================ END TODO (Task 3) ==============================


# ============ TODO (Task 4): does it scale, and does a retry change anything =
def run_experiment(fn, items: list, worker_counts=WORKER_COUNTS) -> dict:
    """Run the same job at several worker counts and compare what comes back.

    Two questions, and the first matters more: does the answer change, and does
    the job get faster? A job that halves its runtime and changes its output has
    not been sped up, it has been broken.

    Steps:
      1. For each n in worker_counts, in the order given, time
         map_partitions(fn, items, n) with time.perf_counter() and record
             {"n_workers": n,
              "seconds":   elapsed seconds, rounded to 6 decimals,
              "n_outputs": len(outputs),
              "digest":    digest_of(outputs)}
      2. digests_match is True only when every run produced the same digest.
      3. speedup[str(n)] = elapsed seconds at worker_counts[0] divided by
         elapsed seconds at n, rounded to 4 decimals. Divide the timings you
         MEASURED (the raw perf_counter differences), not the rounded "seconds"
         fields above, and guard a zero measurement with max(seconds, 1e-9).
         efficiency[str(n)] = speedup / n, rounded to 4 decimals. Efficiency is
         the honest number: it falls as soon as splitting stops paying.
      4. best_n_workers = the n with the lowest time; on a tie, the smallest n.
      5. The retry check. A pipeline that retries a failed partition is assuming
         that processing it twice gives the same result. Check that assumption,
         on a random sample of the items rather than always the same first few:
             probe_size    = min(IDEMPOTENCY_PROBE, len(items))
             probe_indices = sorted(random.sample(range(len(items)), probe_size))
             probe         = [items[i] for i in probe_indices]
         Call fn(probe) twice and compare digest_of of the two results.
         The sample comes from the seeded module RNG, so set_seed() makes the
         choice reproducible. A randomised check that is not seeded is how a
         pipeline becomes flaky: it passes today, fails tomorrow, and nobody can
         reproduce either run.

    Returns:
        {"worker_counts":  [int, ...] as given,
         "runs":           [the records from step 1, in the same order],
         "digest":         the digest of the first run,
         "digests_match":  bool,
         "speedup":        {"1": 1.0, "2": ..., ...},
         "efficiency":     {"1": 1.0, "2": ..., ...},
         "best_n_workers": int,
         "idempotent":     bool,
         "probe_indices":  the indices you replayed, sorted}
    """
    # raise NotImplementedError

    # 1. worker_counts를 리스트로 변환하고 빈 runs와 raw_times 준비
    worker_counts = list(worker_counts)
    runs = []
    raw_times = []
    
    # 2. 주어진 worker 수 순서대로 map_partitions 실행 시간을 perf_counter로 측정
    #    측정 직후 raw_times에 원시 시간 저장
    #    runs에는 n_workers, seconds(소수점 6자리), n_outputs, digest 기록
    for n in worker_counts:
        start = time.perf_counter()
        outputs = map_partitions(fn, items, n)
        end = time.perf_counter()
        raw_time = end - start
        raw_times.append(raw_time)
        runs.append({
            "n_workers": n,
            "seconds": round(raw_time, 6),
            "n_outputs": len(outputs),
            "digest": digest_of(outputs)
        })
    
    # 3. 첫 실행의 digest를 기준으로 모든 실행의 digest 일치 여부 계산
    digest = runs[0]["digest"]
    digests_match = all(r["digest"] == digest for r in runs)
    
    # 4. 첫 원시 시간을 max(해당 원시 시간, 1e-9)로 나눠 speedup 계산 후 소수점 4자리 반올림
    speedup = {str(r["n_workers"]): round(raw_times[0] / max(raw_times[i], 1e-9), 4)
               for i, r in enumerate(runs)}
    
    # 5. speedup을 worker 수로 나눠 efficiency 계산 후 소수점 4자리 반올림
    #    speedup과 efficiency의 딕셔너리 키는 str(n) 사용
    efficiency = {str(r["n_workers"]): round(speedup[str(r["n_workers"])] / r["n_workers"], 4)
                  for r in runs}
    
    # 6. (원시 시간, worker 수)가 가장 작은 실행의 worker 수를 best_n_workers로 저장
    best_n_workers = min(zip(raw_times, worker_counts))[1]
    
    # 7. min(IDEMPOTENCY_PROBE, len(items))개의 인덱스를 random.sample로 뽑아 정렬
    #    호출부의 set_seed()가 설정한 RNG 상태 사용
    probe_indices = sorted(random.sample(range(len(items)), min(IDEMPOTENCY_PROBE, len(items))))
    
    # 8. 뽑은 인덱스로 probe 구성 후 digest_of(fn(probe))를 두 번 계산해 idempotent 판정
    probe = [items[i] for i in probe_indices]
    digest1 = digest_of(fn(probe))
    digest2 = digest_of(fn(probe))
    idempotent = digest1 == digest2
    
    # 9. worker_counts, runs, digest, digests_match, speedup, efficiency,
    #    best_n_workers, idempotent, probe_indices를 담은 딕셔너리 반환
    return {
        "worker_counts": worker_counts,
        "runs": runs,
        "digest": digest,
        "digests_match": digests_match,
        "speedup": speedup,
        "efficiency": efficiency,
        "best_n_workers": best_n_workers,
        "idempotent": idempotent,
        "probe_indices": probe_indices
    }

# ============================ END TODO (Task 4) ==============================


# ---------------------------------------------------------------- the stages
# Five stages, used by two pipelines in main(). DO NOT MODIFY.
# Every stage takes the shared context dict and returns (ok, message).

def stage_check_data(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. The cheapest gate: is the input what we think it is?"""
    shards = ctx["shards"]
    if not shards:
        return False, "no shards loaded"
    missing = [c for c in SHARD_COLUMNS if c not in shards[0]]
    if missing:
        return False, f"manifest is missing columns: {missing}"
    ids = [s["shard_id"] for s in shards]
    if len(set(ids)) != len(ids):
        return False, "duplicate shard_id in the manifest"
    return True, f"{len(shards)} shards, {sum(s['n_rows'] for s in shards)} rows"


def stage_run_job(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. The expensive stage: fingerprint every shard."""
    ctx["outputs"] = map_partitions(process_partition, ctx["shards"], ctx["n_workers"])
    ctx["digest"] = digest_of(ctx["outputs"])
    return True, (f"{len(ctx['outputs'])} fingerprints on {ctx['n_workers']} workers, "
                  f"digest {ctx['digest'][:12]}")


def stage_build_artifact(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. Package the job output with everything needed to check it."""
    payload = {"job": JOB_NAME, "n_outputs": len(ctx["outputs"]),
               "combined_digest": ctx["digest"], "outputs": ctx["outputs"]}
    ctx["manifest"] = build_artifact(payload, ctx["inputs"], ctx["build_env"],
                                     ctx["artifact_path"])
    return True, (f"payload {ctx['manifest']['payload_sha256'][:12]}, "
                  f"{ctx['manifest']['n_bytes']} bytes")


def stage_fetch_artifact(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. The downstream pipeline builds nothing; it receives a file."""
    path = Path(ctx["artifact_path"])
    if not path.exists() or not manifest_path(path).exists():
        return False, f"nothing to fetch at {path.name}"
    return True, f"fetched {path.name} ({path.stat().st_size} bytes) and its manifest"


def stage_verify_artifact(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. Check the artifact against the machine that is about to use it."""
    ok, problems = verify_artifact(ctx["artifact_path"], ctx["run_env"])
    ctx["verify_problems"] = problems
    return ok, "artifact verified" if ok else "; ".join(problems)


def stage_smoke_test(ctx: dict) -> tuple[bool, str]:
    """DO NOT MODIFY. Read the artifact back the way a consumer would."""
    payload = json.loads(Path(ctx["artifact_path"]).read_text(encoding="utf-8"))
    if payload.get("job") != JOB_NAME:
        return False, f"artifact holds job {payload.get('job')!r}"
    if payload.get("n_outputs") != len(ctx["shards"]):
        return False, (f"artifact holds {payload.get('n_outputs')} outputs for "
                       f"{len(ctx['shards'])} shards")
    return True, f"reloaded {payload['n_outputs']} outputs, digest {payload['combined_digest'][:12]}"


RELEASE_STAGES = [                       # DO NOT MODIFY
    Stage("check_data", stage_check_data),
    Stage("run_job", stage_run_job),
    Stage("build_artifact", stage_build_artifact),
    Stage("verify_artifact", stage_verify_artifact),
    Stage("smoke_test", stage_smoke_test),
]

# The other team's pipeline. Same five stages, but it fetches instead of
# building, and it verifies BEFORE it spends an hour of compute. DO NOT MODIFY.
DOWNSTREAM_STAGES = [
    Stage("check_data", stage_check_data),
    Stage("fetch_artifact", stage_fetch_artifact),
    Stage("verify_artifact", stage_verify_artifact),
    Stage("run_job", stage_run_job),
    Stage("smoke_test", stage_smoke_test),
]


def main() -> dict:
    """DO NOT MODIFY. Writes results.json with the course-wide schema."""
    set_seed()
    t0 = time.time()

    shards = load_data(DATA_PATH)
    inputs = {"dataset": DATA_PATH.name,
              "dataset_sha256": sha256_hex(DATA_PATH.read_bytes()),
              "n_shards": len(shards),
              "total_rows": sum(s["n_rows"] for s in shards)}
    build_env = current_env()

    # --- Pipeline A: the release pipeline, on the machine that built it -----
    release_ctx = {"shards": shards, "n_workers": max(WORKER_COUNTS),
                   "inputs": inputs, "build_env": build_env, "run_env": build_env,
                   "artifact_path": ARTIFACT_PATH}
    release = run_pipeline(RELEASE_STAGES, release_ctx)

    # --- The same artifact, tampered with, verified again ------------------
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / ARTIFACT_PATH.name
        shutil.copy(ARTIFACT_PATH, copy)
        shutil.copy(manifest_path(ARTIFACT_PATH), manifest_path(copy))
        raw = bytearray(copy.read_bytes())
        raw[-2] = raw[-2] ^ 0x01                  # one bit, same file size
        copy.write_bytes(bytes(raw))
        tamper_ok, tamper_problems = verify_artifact(copy, build_env)

    # --- Pipeline B: another team, one pin adrift --------------------------
    drifted_env = current_env({"pandas": "0.0.0-unpinned"})
    downstream_ctx = {"shards": shards, "n_workers": max(WORKER_COUNTS),
                      "inputs": inputs, "build_env": build_env, "run_env": drifted_env,
                      "artifact_path": ARTIFACT_PATH}
    downstream = run_pipeline(DOWNSTREAM_STAGES, downstream_ctx)

    # --- Task 4: does it scale, and does a retry change anything? ----------
    experiment = run_experiment(process_partition, shards, WORKER_COUNTS)
    seconds = {str(r["n_workers"]): r["seconds"] for r in experiment["runs"]}

    results = {
        "lab": "lab11_2",
        "student_id": STUDENT_ID,
        "name": STUDENT_NAME,
        "seed": SEED,
        "metrics": {
            "n_shards": len(shards),
            "total_rows": inputs["total_rows"],
            "n_stages": len(RELEASE_STAGES),
            "release_ok": int(release["ok"]),
            "release_stages_run": release["n_run"],
            "downstream_failed_stage": downstream["failed_stage"] or "none",
            "downstream_stages_run": downstream["n_run"],
            "downstream_stages_skipped": downstream["n_skipped"],
            "downstream_job_ran": int("outputs" in downstream_ctx),
            "payload_sha256": release_ctx["manifest"]["payload_sha256"],
            "manifest_sha256": release_ctx["manifest"]["manifest_sha256"],
            "artifact_bytes": release_ctx["manifest"]["n_bytes"],
            "tamper_detected": int(not tamper_ok),
            "tamper_problems": len(tamper_problems),
            "env_drift_problems": len(downstream_ctx["verify_problems"]),
            "n_outputs": experiment["runs"][0]["n_outputs"],
            "combined_digest": experiment["digest"],
            "digests_match": int(experiment["digests_match"]),
            "idempotent": int(experiment["idempotent"]),
            "probe_shard_ids": [shards[i]["shard_id"]
                                for i in experiment["probe_indices"]],
            "seconds_1": seconds["1"],
            "seconds_2": seconds["2"],
            "seconds_4": seconds["4"],
            "speedup_2": experiment["speedup"]["2"],
            "speedup_4": experiment["speedup"]["4"],
            "efficiency_2": experiment["efficiency"]["2"],
            "efficiency_4": experiment["efficiency"]["4"],
            "best_n_workers": experiment["best_n_workers"],
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out = LAB_ROOT / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print("\nrelease pipeline:")
    for record in release["stages"]:
        print(f"  {'ok  ' if record['ok'] else 'FAIL'} {record['name']:<16} "
              f"{record['duration_ms']:>9.1f} ms  {record['message']}")
    print(f"downstream pipeline (stopped at {downstream['failed_stage']}, "
          f"{downstream['n_skipped']} stage(s) never ran):")
    for record in downstream["stages"]:
        print(f"  {'ok  ' if record['ok'] else 'FAIL'} {record['name']:<16} "
              f"{record['duration_ms']:>9.1f} ms  {record['message']}")
    return results


if __name__ == "__main__":
    main()
