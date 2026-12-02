"""Lab 11-2 public tests. DO NOT MODIFY.

Run: python -m pytest tests/ -q
Grading also runs hidden tests (different data, edge cases, determinism).

Nothing here opens a port, downloads anything, or starts a container. The
parallel tests start local worker processes, which is why every function these
tests hand to map_partitions is defined at module level: a worker started with
`spawn` imports this file to find it, and a closure cannot be sent that way.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import lab11_2  # noqa: E402


# ---- workloads the worker processes run (module level on purpose) ----------

def double_partition(items: list[dict]) -> list[dict]:
    return [{"i": it["i"], "v": it["i"] * 2} for it in items]


def front_slow_partition(items: list[dict]) -> list[dict]:
    """Partition 0 finishes last, so combining by arrival always shows."""
    if items and items[0]["i"] == 0:
        time.sleep(0.4)
    return [{"i": it["i"], "v": it["i"] * 2} for it in items]


def exploding_partition(items: list[dict]) -> list[dict]:
    raise ValueError(f"worker refused {len(items)} items")


def tiny_shards(n: int = 24, n_rows: int = 400, offset: int = 0) -> list[dict]:
    """A small manifest, cheap enough to run several times inside a test."""
    return [{"shard_id": offset + i, "slice_name": "core", "n_rows": n_rows,
             "row_seed": 1000 + i} for i in range(n)]


# ---- Task 1 ---------------------------------------------------------------

def test_run_stage_reports_outcome_even_when_a_stage_raises():
    ok_stage = lab11_2.Stage("green", lambda ctx: (True, "all good"))
    bad_stage = lab11_2.Stage("red", lambda ctx: (False, "nope"))
    boom_stage = lab11_2.Stage("boom", lambda ctx: 1 / 0)

    good = lab11_2.run_stage(ok_stage, {})
    assert good["name"] == "green" and good["ok"] is True
    assert good["message"] == "all good"
    assert isinstance(good["duration_ms"], float) and good["duration_ms"] >= 0

    assert lab11_2.run_stage(bad_stage, {})["ok"] is False

    # a stage that raises is a failed stage, not a crashed runner
    crashed = lab11_2.run_stage(boom_stage, {})
    assert crashed["ok"] is False
    assert "ZeroDivisionError" in crashed["message"]


def test_run_pipeline_stops_at_the_first_failure():
    ctx = {"visited": []}

    def visit(name, ok):
        def run(context):
            context["visited"].append(name)
            return ok, f"{name} done"
        return run

    stages = [lab11_2.Stage("one", visit("one", True)),
              lab11_2.Stage("two", visit("two", True)),
              lab11_2.Stage("three", visit("three", False)),
              lab11_2.Stage("four", visit("four", True))]

    report = lab11_2.run_pipeline(stages, ctx)
    assert report["ok"] is False
    assert report["failed_stage"] == "three"
    assert report["n_run"] == 3 and report["n_skipped"] == 1
    assert ctx["visited"] == ["one", "two", "three"], "stage four must never run"
    assert [s["name"] for s in report["stages"]] == ["one", "two", "three"]

    clean = lab11_2.run_pipeline(stages[:2], {"visited": []})
    assert clean["ok"] is True and clean["failed_stage"] is None
    assert clean["n_run"] == 2 and clean["n_skipped"] == 0


# ---- Task 2 ---------------------------------------------------------------

def test_artifact_round_trip_and_manifest_contents(tmp_path):
    payload = {"job": lab11_2.JOB_NAME, "n_outputs": 2, "combined_digest": "abc",
               "outputs": [{"shard_id": 0}, {"shard_id": 1}]}
    inputs = {"dataset": "eval_shards.csv", "n_shards": 2}
    env = {"python": "3.10.14", "pandas": "2.2.2", "platform": "Linux"}
    path = tmp_path / "eval_run.json"

    manifest = lab11_2.build_artifact(payload, inputs, env, path)
    for key in lab11_2.MANIFEST_KEYS:
        assert key in manifest, f"manifest is missing {key!r}"
    assert manifest["artifact_version"] == lab11_2.ARTIFACT_VERSION
    assert manifest["inputs"] == inputs and manifest["env"] == env

    written = path.read_bytes()
    assert written == lab11_2.canonical_json(payload)
    assert manifest["n_bytes"] == len(written)
    assert manifest["payload_sha256"] == lab11_2.sha256_hex(written)
    assert lab11_2.manifest_path(path).exists()

    ok, problems = lab11_2.verify_artifact(path, env)
    assert ok is True and problems == []


def test_verify_artifact_catches_tampering_and_environment_drift(tmp_path):
    payload = {"job": lab11_2.JOB_NAME, "n_outputs": 1, "combined_digest": "abc",
               "outputs": [{"shard_id": 0}]}
    env = {"python": "3.10.14", "pandas": "2.2.2", "platform": "Linux"}
    path = tmp_path / "eval_run.json"
    lab11_2.build_artifact(payload, {"dataset": "x"}, env, path)

    # one byte of the payload changed: the hash no longer matches
    raw = bytearray(path.read_bytes())
    raw[-2] = raw[-2] ^ 0x01
    path.write_bytes(bytes(raw))
    ok, problems = lab11_2.verify_artifact(path, env)
    assert ok is False and problems, "a changed payload must be reported"
    assert any("hash" in p for p in problems)

    # the same inputs, a different machine: one pin has drifted
    lab11_2.build_artifact(payload, {"dataset": "x"}, env, path)
    drifted = {**env, "pandas": "3.0.1"}
    ok, problems = lab11_2.verify_artifact(path, drifted)
    assert ok is False
    assert any("pandas" in p for p in problems), problems

    # no manifest at all
    lab11_2.manifest_path(path).unlink()
    ok, problems = lab11_2.verify_artifact(path, env)
    assert ok is False and problems


# ---- Task 3 ---------------------------------------------------------------

def test_map_partitions_is_worker_count_independent_and_reports_failures():
    items = [{"i": i} for i in range(23)]
    reference = [{"i": i, "v": i * 2} for i in range(23)]

    for n_workers in (1, 2, 4):
        assert lab11_2.map_partitions(double_partition, items, n_workers) == reference, (
            f"{n_workers} workers changed the answer")

    # partition 0 is the slowest here: results must still come back in index order
    assert lab11_2.map_partitions(front_slow_partition, items, 4) == reference, (
        "results were combined in the order the workers finished")

    assert lab11_2.map_partitions(double_partition, [], 4) == []
    # more workers than items is allowed and must not change anything
    assert lab11_2.map_partitions(double_partition, items[:3], 8) == reference[:3]
    with pytest.raises(ValueError):
        lab11_2.map_partitions(double_partition, items, 0)

    # a worker that raises must not be reported as an empty partition
    for n_workers in (1, 4):
        with pytest.raises(lab11_2.PartitionError) as err:
            lab11_2.map_partitions(exploding_partition, items[:8], n_workers)
        assert "partition" in str(err.value)


# ---- Task 4 ---------------------------------------------------------------

def test_run_experiment_reports_identical_digests_and_a_speedup():
    shards = tiny_shards()
    report = lab11_2.run_experiment(lab11_2.process_partition, shards, (1, 2))

    assert report["worker_counts"] == [1, 2]
    assert [r["n_workers"] for r in report["runs"]] == [1, 2]
    assert all(r["n_outputs"] == len(shards) for r in report["runs"])
    assert report["digests_match"] is True
    assert len({r["digest"] for r in report["runs"]}) == 1
    assert report["digest"] == lab11_2.digest_of(
        lab11_2.map_partitions(lab11_2.process_partition, shards, 1))

    assert report["speedup"]["1"] == 1.0
    assert report["efficiency"]["1"] == 1.0
    assert report["speedup"]["2"] > 0 and report["efficiency"]["2"] > 0
    # speedup and efficiency follow from the reported times (not timing-sensitive)
    secs = {str(r["n_workers"]): r["seconds"] for r in report["runs"]}
    first = secs[str(report["worker_counts"][0])]
    for n, s in report["speedup"].items():
        assert s == pytest.approx(first / secs[n], rel=2e-2, abs=1e-3), n
        assert report["efficiency"][n] == pytest.approx(s / int(n), abs=1e-3), n
    assert report["best_n_workers"] in (1, 2)
    assert report["idempotent"] is True

    # the retry check replays a seeded selection of shards: same seed, same probe
    probe = report["probe_indices"]
    assert len(probe) == lab11_2.IDEMPOTENCY_PROBE and probe == sorted(probe)
    assert all(0 <= i < len(shards) for i in probe)
    lab11_2.set_seed()
    first = lab11_2.run_experiment(lab11_2.process_partition, shards, (1,))["probe_indices"]
    lab11_2.set_seed()
    second = lab11_2.run_experiment(lab11_2.process_partition, shards, (1,))["probe_indices"]
    assert first == second, "the same seed must replay the same shards"
