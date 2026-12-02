"""DO NOT MODIFY. Entry point for running the service locally.

    uvicorn app:app --app-dir src --port 8000
    open http://127.0.0.1:8000/

The artifact is loaded once, here, at import time. That one-off cost is the
cold start: the first request after a process starts pays for it, every later
request does not. Loading inside the request handler instead would make every
single request pay it, which is one of the easiest ways to make a service slow.

If the artifact file does not exist yet this module builds it, so the command
above works on a fresh checkout.
"""
import time

import lab11_1

_t0 = time.perf_counter()

if not lab11_1.ARTIFACT_PATH.exists():
    print(f"[app] no artifact at {lab11_1.ARTIFACT_PATH}, building one ...")
    lab11_1.set_seed()
    X, y = lab11_1.load_data(lab11_1.DATA_PATH)
    X_tr, _, y_tr, _ = lab11_1.split_data(X, y)
    lab11_1.save_artifact(lab11_1.train_pipeline(X_tr, y_tr), list(X.columns),
                        lab11_1.build_schema(X), lab11_1.ARTIFACT_PATH)

artifact = lab11_1.load_artifact(lab11_1.ARTIFACT_PATH)
app = lab11_1.create_app(artifact)

print(f"[app] cold start: {(time.perf_counter() - _t0) * 1000:.1f} ms "
      f"(version {artifact['version']}, "
      f"{lab11_1.ARTIFACT_PATH.stat().st_size / 1024:.1f} KiB)")
