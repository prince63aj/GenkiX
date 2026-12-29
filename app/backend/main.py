"""Loopback dashboard with a stateless self-report endpoint and separate demo APIs."""
from datetime import datetime, timedelta
from functools import lru_cache
import json
from math import sin
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from fatigue.config import REPORTS_DIR
from fatigue.explain.regression import load_report
from fatigue.monitoring.replay import Assessment, Inference, Replay, SensorEvent
from fatigue.recommend.wellness_rules import Recommendation, WellnessContext, recommend

app = FastAPI(title="GenkiX local dashboard", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
LENGTH = 240
WINDOW = 60


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Cursor(Request):
    minute: int = Field(ge=0, lt=LENGTH)


class CheckIn(Request):
    q1: int | None = Field(default=None, ge=1, le=10)
    screen_work: bool = False


Frequency = Literal["Never", "Sometimes", "Regularly", "Often", "Always"]


class SelfReport(Request):
    q1: int = Field(ge=1, le=10)
    q2: Literal["Better", "Same", "Worse"]
    q3: Frequency
    q4: Frequency
    screen_work: bool | None = None


class AssessmentResult(BaseModel):
    source: Literal["self_report"] = "self_report"
    prediction: None = None
    decisions: list[Recommendation]


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # Default validation details can include submitted answers or unknown fields.
    return JSONResponse({"detail": "Invalid request. Check the required fields and choices."},
                        status_code=422, headers={"Cache-Control": "no-store"})


@app.post("/api/assessments", response_model=AssessmentResult)
def assess(case: SelfReport, response: Response):
    """Validate one check-in without receiving history, identifiers or replay frames."""
    response.headers["Cache-Control"] = "no-store"
    context = WellnessContext(q1=case.q1, screen_work=case.screen_work)
    return AssessmentResult(decisions=list(recommend(context)))


class Frame(BaseModel):
    minute: int
    time: str
    HR: int
    HRV: int
    RESP: float
    SkinTemperature: float
    Steps: int
    status: Literal["observed", "abstained"]
    reason: str
    prediction: None = None


class Packet(BaseModel):
    source: Literal["synthetic"] = "synthetic"
    length: int = LENGTH
    frames: list[Frame] = Field(min_length=1, max_length=WINDOW)


class Score(BaseModel):
    participant_macro_mae: float
    pooled_rmse: float
    pooled_r2: float
    ci95: tuple[float, float]


class ClassificationScore(BaseModel):
    balanced_accuracy: float
    macro_f1: float


class Classification(BaseModel):
    eligible: int
    models: dict[str, ClassificationScore]


class Importance(BaseModel):
    delta_mae: float
    positive_folds: int


class Ranking(BaseModel):
    mean_rank_correlation: float
    importance: dict[str, Importance]


class Explanation(BaseModel):
    groups: Ranking
    features: Ranking
    shap: dict[str, float]
    r2: float


class Quality(BaseModel):
    sensors: int
    rows: int
    predictors: int
    missing_cells: int
    maximum_absolute_error: float


class Summary(BaseModel):
    participants: int
    assessments: int
    caution: str
    xai: dict[Literal["ridge", "extra_trees"], Explanation]
    regression: dict[str, Score]
    classification: dict[Literal["Q2", "Q3", "Q4"], Classification]
    forecast: dict[str, Score]
    pairs: int
    quality: Quality


@lru_cache(maxsize=1)
def synthetic_frames():
    """Build an immutable-size demo tape. No participant files or inferred labels."""
    replay = Replay([1], inference=Inference(reliability="weak"))
    frames = []
    for i in range(LENGTH):
        timestamp = datetime(2000, 1, 1, 8) + timedelta(minutes=i)
        activity = max(0, sin(i / 13 - 1.4))
        readings = dict(HR=round(73 + 15*activity + 4*sin(i*.43) + 2*sin(i*1.33)),
                        HRV=round(52 - 7*activity + 4*sin(i*.74) + 5*sin(i*.24)),
                        RESP=round(15 + 2*activity + 1.2*sin(i*.51) + .4*sin(i*1.87), 1),
                        SkinTemperature=round(33.4 + .6*sin(i*.14) + .12*sin(i*1.4), 1),
                        Steps=round(76*activity + 9*abs(sin(i*.71))))
        event, _ = replay.process(SensorEvent(1, timestamp, readings))
        if i == LENGTH - 1:
            event, _ = replay.process(Assessment(1, timestamp))
        frames.append(Frame(minute=i, time=timestamp.strftime("%H:%M"), **readings,
                            status=event.status, reason=event.reason, prediction=event.prediction))
    return tuple(frames)


@app.websocket("/api/replay")
async def replay_socket(socket: WebSocket):
    origin = socket.headers.get("origin")
    if origin and origin not in {f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
                                 for port in (5173, 8000)}:
        await socket.close(code=1008)
        return
    await socket.accept()
    tape = synthetic_frames()
    try:
        while True:
            try:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                cursor = Cursor.model_validate_json(message.get("text") or "")
            except ValidationError:
                await socket.send_json({"error": "Invalid replay minute"})
                continue
            end = cursor.minute + 1
            packet = Packet(frames=list(tape[max(0, end-WINDOW):end]))
            await socket.send_json(packet.model_dump())
    except WebSocketDisconnect:
        return


@app.post("/api/wellness", response_model=list[Recommendation])
def wellness(case: CheckIn):
    return [r.to_dict() for r in recommend(WellnessContext(**case.model_dump()))]


def report(name):
    return json.loads((REPORTS_DIR / (name + ".json")).read_text(encoding="utf-8"))


@app.get("/api/summary", response_model=Summary)
def summary():
    try:
        xai = load_report()
        forecast = report("phase10_forecast_report")
        quality = report("phase13_replay_report")
        classes = report("phase8_classification_report")["targets"]
        return Summary.model_validate({
            "participants": xai["participants"], "assessments": xai["assessments"],
            "caution": xai["caution"],
            "xai": {name: dict(groups=m["groups"], features=m["features"],
                               shap=m["mean_absolute_shap"], r2=m["pooled_r2"])
                    for name, m in xai["models"].items()},
            "regression": report("phase9_optimization_report")["metrics"],
            "classification": {q: dict(eligible=a["eligible"], models=a["models"]) for q,a in classes.items()},
            "forecast": forecast["metrics"], "pairs": forecast["audit"]["evaluated_pairs"],
            "quality": {"sensors": quality["sensors"], **quality["parity"]},
        })
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Aggregate reports unavailable") from exc


dist = Path(__file__).resolve().parents[1] / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
