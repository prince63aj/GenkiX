"""Consume the private Phase 16.3 preflight once. Never reset the run marker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from fatigue.config import INTERIM_DIR
from fatigue.data.features import FEATURE_PARQUET, TARGET_COLUMN
from fatigue.data.preprocess import _process_peak_rss_mb
from fatigue.models.holdout import KEY, predict, require, score, verified_inputs

PRIVATE = INTERIM_DIR / "phase16_3"
REVISION = "657939ceac33765cbfff31a35a1572fd61a0809c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(filename, payload):
    with (PRIVATE / filename).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def evaluate():
    started = time.perf_counter()
    audit = json.loads((PRIVATE / "audit.json").read_text("utf-8"))
    check = json.loads((PRIVATE / "integrity_passed.json").read_text("utf-8"))
    require(not (PRIVATE / "abort.log").exists() and audit["seed"] == 42
            and digest(PRIVATE / "integrity.log") == check["log_sha256"], "integrity preflight")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            == audit["revision"] == REVISION, "base revision")
    subprocess.run(["git", "diff", "--exit-code", "--quiet", REVISION, "--",
                    "src", "docs/MODEL_CARD.md", "tests", "reports"], cwd=ROOT, check=True)
    require(all(digest(ROOT / name) == value for name, value in audit["inputs"].items()),
            "input checksum mismatch")
    X, y, keys, predictors = verified_inputs()
    print("Frozen inputs and five-fold prediction parity verified.", flush=True)
    predictions = pd.concat([keys, predict(X, y, predictors)], axis=1)
    path = PRIVATE / "predictions.parquet"
    with path.open("xb") as stream:
        predictions.to_parquet(stream, index=False)
    seal = digest(path)
    record("freeze.json", dict(sha256=seal, frozen_at=time.time(), count=len(keys),
                               columns=list(X), revision=REVISION))
    frozen = pd.read_parquet(path)
    require(frozen.equals(predictions) and digest(path) == seal, "prediction freeze")
    print("All predictions sealed. Joining outcomes.", flush=True)
    labels = pd.read_parquet(FEATURE_PARQUET, columns=KEY + [TARGET_COLUMN],
                             filters=[("SubjectID", "in", keys.SubjectID.unique().tolist())])
    results = score(frozen, labels)
    require(digest(path) == seal, "prediction file changed")
    results.update(assessments=71, participants=5, development_rows=318,
                   development_participants=22, predictors=128, revision=REVISION,
                   bootstrap=dict(seed=42, draws=5000, clusters=5, interval="linear percentile"),
                   abstention=True, inference_enabled=False,
                   preflight_seconds=check["seconds"],
                   evaluation_seconds=time.perf_counter() - started,
                   evaluation_peak_mib=_process_peak_rss_mb())
    record("results.json", results)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    record("started.json", dict(started=time.time(), runner=digest(Path(__file__)),
                                implementation=digest(ROOT / "src/fatigue/models/holdout.py")))
    try:
        evaluate()
    except BaseException:
        (PRIVATE / "abort.log").write_text(traceback.format_exc(), encoding="utf-8")
        sys.exit("Stopped. Review private log. Renewed approval required before any rerun.")
