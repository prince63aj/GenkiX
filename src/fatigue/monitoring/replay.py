"""Bounded event-time simulation. No file reads, sleeps, training or target inputs."""
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from math import isfinite, isnan
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from ..data.preprocess import CANONICAL_CHANNELS, ZERO_IS_INVALID
from ..models.classification import sensor_features
from ..recommend.wellness_rules import Recommendation, WellnessContext, recommend

CHANNELS = tuple(CANONICAL_CHANNELS)
CHANNEL_SET = frozenset(CHANNELS)
CAPACITY = 4 * 1440  # three prior calendar days plus the current day


@dataclass(frozen=True, slots=True)
class SensorEvent:
    participant: int
    timestamp: datetime
    readings: dict[str, float | None]


@dataclass(frozen=True, slots=True)
class Assessment:
    """Explicit assessment marker in the primary naive UTC frame, never a label."""
    participant: int
    timestamp: datetime
    offset_hours: int = 0
    screen_work: bool | None = None


@dataclass(frozen=True, slots=True)
class DashboardEvent:
    participant: int
    timestamp: datetime | None
    elapsed_seconds: float
    kind: Literal["sensor", "assessment"]
    status: Literal["observed", "abstained", "predicted", "rejected"]
    reason: str
    provenance: str = "simulated | UTC assumed | assessment only"
    prediction: float | None = None
    coverage: float | None = None
    missingness: float | None = None
    recommendations: tuple[Recommendation, ...] = ()
    explanation: str | None = None

    def to_dict(self):
        return {**asdict(self), "timestamp": self.timestamp.isoformat() if self.timestamp else None}


class Predictor(Protocol):
    feature_names_in_: np.ndarray

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class Inference:
    """Trusted configuration, separate from untrusted input events."""
    pipeline: Predictor | None = None
    reliability: Literal["weak", "unknown", "approved_for_assessment"] = "unknown"
    explanation: str | None = None


@dataclass
class State:
    samples: deque = field(default_factory=lambda: deque(maxlen=CAPACITY))
    last_assessment: datetime | None = None


def normalize(readings):
    if not isinstance(readings, dict) or not readings.keys() <= CHANNEL_SET:
        raise ValueError("Invalid sensor schema")
    values = []
    for c in CHANNELS:
        v = readings.get(c)
        if v is None or (type(v) is float and isnan(v)):
            values.append(np.nan)
        elif type(v) not in (int, float) or not isfinite(v) or (c == "Steps" and v < 0):
            raise ValueError("Invalid reading")
        else:
            values.append(np.nan if v == 0 and c in ZERO_IS_INVALID else v)
    return tuple(values)


class Replay:
    """Process one chronological event at a time. Equal-time sensors precede markers."""

    def __init__(self, participants, speed=60.0, inference=Inference()):
        if type(speed) not in (int, float) or not isfinite(speed) or speed <= 0:
            raise ValueError("Speed must be a positive finite multiplier")
        self.speed = speed
        self.inference = inference
        self.states = {sid: State() for sid in participants}
        self.start = self.now = None

    @property
    def elapsed_seconds(self):
        return (self.now - self.start).total_seconds() / self.speed if self.start else 0.0

    def process(self, event: SensorEvent | Assessment) -> tuple[DashboardEvent, pd.DataFrame | None]:
        sid, ts = event.participant, event.timestamp
        marker = isinstance(event, Assessment)
        kind = "assessment" if marker else "sensor"

        def reject(reason):
            return DashboardEvent(sid, self.now, self.elapsed_seconds, kind, "rejected", reason), None

        if type(sid) is not int or sid not in self.states:
            return reject("unknown_participant")
        if not isinstance(ts, datetime) or pd.isna(ts) or ts.tzinfo is not None:
            return reject("invalid_timestamp")
        if self.now is not None and ts < self.now:
            return reject("delayed")
        state = self.states[sid]
        if state.last_assessment == ts:
            return reject("duplicate" if marker else "closed_cutoff")
        if marker:
            if state.last_assessment and state.last_assessment.date() == ts.date():
                return reject("duplicate_assessment_day")
            if (type(event.offset_hours) is not int or event.offset_hours not in (0, 1, 2)
                    or (ts + timedelta(hours=event.offset_hours)).date() != ts.date()
                    or (event.screen_work is not None and type(event.screen_work) is not bool)):
                return reject("invalid_assessment")
        else:
            if ts.second or ts.microsecond:
                return reject("off_grid")
            if state.samples and state.samples[-1][0] == ts:
                return reject("duplicate")
            try:
                values = normalize(event.readings)
            except (ValueError, OverflowError):
                return reject("invalid_reading")

        self.start = self.start or ts
        self.now = ts
        earliest = ts.date() - timedelta(days=3)
        while state.samples and state.samples[0][0].date() < earliest:
            state.samples.popleft()
        if not marker:
            state.samples.append((ts, *values))
            reason = "missing" if all(isnan(v) for v in values) else "buffered"
            return DashboardEvent(sid, ts, self.elapsed_seconds, kind, "observed", reason), None

        state.last_assessment = ts
        return self._assess(event, state)

    def _assess(self, event, state):
        sid, ts = event.participant, event.timestamp
        day = pd.Timestamp(ts).normalize()
        data = pd.DataFrame(list(state.samples), columns=["Timestamp", *CHANNELS])
        data["Timestamp"] = pd.to_datetime(data.Timestamp)
        data["SubjectID"] = sid
        today = data.loc[data.Timestamp >= day]
        slots = int((ts - day).total_seconds() // 60) + 1
        steps = today.Steps.dropna()
        context = WellnessContext(screen_work=event.screen_work, coverage=len(today) / slots,
                                  missingness=1 - len(steps) / len(today) if len(today) else None,
                                  steps=int(steps.sum()) if len(steps) and float(steps.sum()).is_integer() else None)
        markers = pd.DataFrame([dict(SubjectID=sid, day=day, cutoff_utc=ts,
                                     cutoff_local=ts + timedelta(hours=event.offset_hours),
                                     tz_offset_hours=event.offset_hours)])
        X = sensor_features(data, markers) if len(today) else pd.DataFrame()
        prediction = None
        model = self.inference.pipeline
        if X.empty:
            reason = "insufficient_coverage"
        elif self.inference.reliability != "approved_for_assessment":
            reason = "unreliable_model"
        elif model is None:
            reason = "no_fitted_pipeline"
        else:
            columns = list(getattr(model, "feature_names_in_", ()))
            if not columns or len(set(columns)) != len(columns) or not set(columns).issubset(X):
                reason = "unsupported_features"
            else:
                value = float(model.predict(X[columns])[0])
                if isfinite(value) and 1 <= value <= 10:
                    prediction, reason = value, "assessment_only"
                else:
                    reason = "invalid_prediction"
        result = DashboardEvent(sid, ts, self.elapsed_seconds, "assessment",
                                "predicted" if prediction is not None else "abstained", reason,
                                prediction=prediction, coverage=context.coverage, missingness=context.missingness,
                                recommendations=recommend(context), explanation=self.inference.explanation)
        return result, None if X.empty else X
