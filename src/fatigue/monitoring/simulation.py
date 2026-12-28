"""Chronological development replay adapter and separate offline parity check."""
from collections import Counter
from datetime import timedelta
from heapq import merge
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config import INTERIM_DIR, REPORTS_DIR
from ..data.features import FEATURE_PARQUET, SENSOR_CLEAN_DIR, predictor_columns
from ..data.preprocess import _process_peak_rss_mb
from ..data.temporal import KEY, OUTPUT as TEMPORAL
from ..explain.regression import load_report
from ..models.classification import development_folds
from .replay import Assessment, CHANNELS, Inference, Replay, SensorEvent

LOG = INTERIM_DIR / "phase13_replay.jsonl"
REPORT = REPORTS_DIR / "phase13_replay_report"


def sensor_stream(sid):
    """Bounded input batches. Only the next event is offered to the merge."""
    path = SENSOR_CLEAN_DIR / f"subjectID_{sid}.parquet"
    columns = ["Timestamp", "SubjectID", *CHANNELS]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns, use_threads=False):
        for row in batch.to_pylist():
            ts = row.pop("Timestamp")
            if row.pop("SubjectID") != sid:
                raise ValueError("Mismatched sensor partition")
            yield SensorEvent(sid, ts, row)


def schedule(ids):
    """Only timing metadata enters the event source. No answers or feature values."""
    rows = pd.read_parquet(FEATURE_PARQUET, columns=KEY + ["window_minutes", "tz_offset_hours"],
                           filters=[("SubjectID", "in", list(ids))])
    for a in rows.sort_values(KEY).itertuples(index=False):
        ts = a.day.to_pydatetime() + timedelta(minutes=a.window_minutes)
        yield Assessment(int(a.SubjectID), ts, int(a.tz_offset_hours))


def chronological(ids):
    def order(e):
        return e.timestamp, isinstance(e, Assessment), e.participant
    markers = sorted(schedule(ids), key=order)
    return merge(*(sensor_stream(sid) for sid in sorted(ids)), markers, key=order)


def parity(features):
    """Read label-free reference values only after replay has finished."""
    base = pd.read_parquet(FEATURE_PARQUET, columns=[c for c in pq.read_schema(FEATURE_PARQUET).names
                                                   if c != "Q1_fatigue"],
                           filters=[("SubjectID", "in", list(development_folds()))])
    ref = base[KEY + predictor_columns(base)].merge(pd.read_parquet(TEMPORAL), on=KEY,
                                                   validate="one_to_one").set_index(KEY).sort_index()
    actual = pd.concat(features).set_index(KEY).sort_index()
    if ref.shape != (318, 161) or not actual.index.equals(ref.index) or set(actual) != set(ref):
        raise ValueError("Replay assessment key or schema mismatch")
    a, b = actual[ref.columns].to_numpy(float), ref.to_numpy(float)
    if not np.allclose(a, b, rtol=1e-7, atol=1e-8, equal_nan=True):
        raise ValueError(f"Replay parity failed for {int((~np.isclose(a,b,rtol=1e-7,atol=1e-8,equal_nan=True)).sum())} cells")
    return dict(rows=len(ref), predictors=len(ref.columns), missing_cells=int(np.isnan(b).sum()),
                maximum_absolute_error=float(np.nanmax(abs(a-b))))


def markdown(r):
    p = r["parity"]
    return f"""# Phase 13 — Simulated wearable replay

Development participants only. Sensor clocks are assumed UTC and remain unverified.
Replay uses retrospective assessment markers. It cannot validate continuous prediction
or establish when a person's last answer will occur in a live setting.

## Event audit

- {r['participants']} participants, {r['sensors']} sensor events and {p['rows']} assessment cutoffs.
- Virtual speed {r['speed']}×. Elapsed simulation time {r['elapsed_seconds']} seconds, without sleeping.
- Peak retained minutes per participant {r['peak_buffer']}. The buffer holds at most four calendar days.
- Sensor outcomes {json.dumps(r['sensor_outcomes'], sort_keys=True)}.
- Assessment outcomes {json.dumps(r['assessment_outcomes'], sort_keys=True)}.
- Recommendation statuses {json.dumps(r['recommendations'], sort_keys=True)}.

## Validation

The replay rebuilt {p['predictors']} predictors per cutoff, including {p['missing_cells']}
missing cells with matching positions. Maximum absolute error was {p['maximum_absolute_error']}.
Comparison tolerances were 1e-7 relative and 1e-8 absolute. Reference predictors were
read after replay. No questionnaire values entered the stream.

Same-time sensor rows precede assessments. The first accepted reading wins.
Late rows, duplicates and malformed values cannot revise a closed cutoff. Gaps
remain missing. The Phase 4 coverage gate uses at least 20% pre-assessment
coverage. Dashboard coverage counts recorded slots and missingness measures
unusable step counts among those slots, following Phase 12.

No approved fitted pipeline is available. Phase 11 found weak performance.
The replay abstains from scoring and exposes only the aggregate explanation caveat.
No historical predictions are presented as live estimates. No screen-work context
or self-report is inferred. Timing and availability of assessment markers are
retrospective and the parity results apply only to previously eligible assessments.

Runtime {r['seconds']} s. Peak process RSS {r['peak_rss_mb']} MB.
"""


def run_simulation(speed=60.0):
    start = time.perf_counter()
    ids = development_folds()
    engine = Replay(ids, speed, Inference(reliability="weak", explanation=load_report()["caution"]))
    sensors, assessments, decisions = Counter(), Counter(), Counter()
    peak, features = 0, []
    with LOG.open("w", encoding="utf-8") as log:
        for e in chronological(ids):
            result, frame = engine.process(e)
            if isinstance(e, SensorEvent):
                sensors[result.reason] += 1
                peak = max(peak, len(engine.states[e.participant].samples))
                continue
            log.write(json.dumps(result.to_dict(), allow_nan=False) + "\n")
            assessments[result.reason] += 1
            decisions.update(d.status for d in result.recommendations)
            if frame is not None:
                features.append(frame.assign(SubjectID=e.participant, day=pd.Timestamp(e.timestamp).normalize()))
    report = dict(scope="simulated development replay", participants=len(ids), sensors=sum(sensors.values()),
                  sensor_outcomes=dict(sensors), assessment_outcomes=dict(assessments),
                  recommendations=dict(decisions), speed=speed, elapsed_seconds=engine.elapsed_seconds,
                  peak_buffer=peak, parity=parity(features), seconds=round(time.perf_counter()-start, 2),
                  peak_rss_mb=_process_peak_rss_mb())
    REPORT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return report
