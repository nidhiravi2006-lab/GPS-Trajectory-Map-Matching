"""PathSnap FastAPI backend (Laptop 1).

Env vars:
  PATHSNAP_DATA       dataset root containing partition folders (default: data/raw)
  PATHSNAP_PARTITION  partition served to the UI: 'evaluator_test' (final demo) or
                      'student_test' (development mode). Default: evaluator_test if it
                      exists, else student_test (development mode is flagged in /health).
  PATHSNAP_ARTIFACTS  folder with final_model.json + model file (default: artifacts)

Separation of concerns:
  * Prediction uses pathsnap.inference.Predictor, which only receives track/nodes/arcs.
  * The reference route is read AFTER prediction, server-side only, by
    pathsnap.evaluate / pathsnap.align, to compute metrics. It is never returned.
Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import io

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pathsnap.inference import Predictor, segments_to_lonlat  # noqa: E402
from pathsnap.io import TripInputs, list_trips, load_inference_inputs  # noqa: E402
from pathsnap import server_eval  # noqa: E402  (server-side metrics; reads reference after prediction)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pathsnap.api")

DATA = Path(os.environ.get("PATHSNAP_DATA", ROOT / "data" / "raw"))
ART = Path(os.environ.get("PATHSNAP_ARTIFACTS", ROOT / "artifacts"))
_default_part = "evaluator_test" if (DATA / "evaluator_test").exists() else "student_test"
PARTITION = os.environ.get("PATHSNAP_PARTITION", _default_part)
MODE = "evaluator" if PARTITION == "evaluator_test" else "development"

app = FastAPI(title="PathSnap API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

predictor = Predictor(ART)
log.info("Loaded model %s | data=%s | partition=%s | mode=%s", predictor.meta["model_name"], DATA, PARTITION, MODE)


class PredictRequest(BaseModel):
    trip_id: str = Field(..., pattern=r"^[0-9A-Za-z_\-]{1,64}$")
    use_hmm: bool = True


@app.middleware("http")
async def access_log(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    log.info("%s %s from %s -> %s in %.1f ms", request.method, request.url.path,
             request.client.host if request.client else "?", resp.status_code, 1000 * (time.perf_counter() - t0))
    return resp


@app.get("/health")
def health():
    return dict(status="ok", mode=MODE, partition=PARTITION, model=predictor.meta["model_name"],
                n_trips=len(list_trips(PARTITION, DATA)), hmm=predictor.meta["hmm"])


@app.get("/trips")
def trips():
    ids = list_trips(PARTITION, DATA)
    if not ids:
        raise HTTPException(404, f"No trips found in {DATA / PARTITION}")
    return dict(mode=MODE, partition=PARTITION, trips=ids)


@app.post("/predict")
def predict(req: PredictRequest):
    if req.trip_id not in set(list_trips(PARTITION, DATA)):
        raise HTTPException(404, f"Unknown trip_id {req.trip_id} in partition {PARTITION}")
    try:
        T = load_inference_inputs(req.trip_id, PARTITION, DATA)
    except Exception as e:  # malformed files
        log.exception("load failed")
        raise HTTPException(422, f"Could not read trip files: {e}")
    return _run(T, req.use_hmm, lambda G, xy, t, arcs, ra: server_eval.evaluate_prediction(
        req.trip_id, PARTITION, DATA, G, xy, t, arcs, ra), source=f"partition:{PARTITION}")


def _run(T, use_hmm, scorer, source, extra=None):
    log.info("PREDICT trip=%s source=%s n_obs=%d n_nodes=%d n_arcs=%d use_hmm=%s", T.trip_id, source, len(T.track), len(T.nodes), len(T.arcs), use_hmm)
    out = predictor.predict(T, use_hmm=use_hmm)
    G = out["G"]
    arcs = out["hmm_arc"] if use_hmm else out["clf_arc"]
    if use_hmm:
        segments = out["route_segments"]
    else:  # classifier-only: each run of identical arcs is shown as its own arc (no invented joins)
        seq = arcs[arcs >= 0]
        segments = [[int(a)] for a in seq[np.r_[True, seq[1:] != seq[:-1]]]] if len(seq) else []
    status = out.get("status") or ["ok" if a >= 0 else "no_candidates" for a in arcs]
    counts = {s: int(sum(1 for x in status if x == s)) for s in set(status)}
    # ---- evaluation (reference used here, after prediction) ----
    t_eval = time.perf_counter()
    try:
        metrics = scorer(G, out["xy"], out["t"], arcs, [a for s in segments for a in s])
    except ValueError as e:
        raise HTTPException(422, f"Reference route invalid: {e}")
    eval_s = time.perf_counter() - t_eval
    log.info("RESULT trip=%s source=%s top1=%s route_f1=%s continuity=%.4f restarts=%s timing=%s eval_s=%.3f",
             T.trip_id, source, metrics.get("top1"), metrics.get("route_f1"), metrics["continuity"],
             out.get("n_restarts"), {k: round(v, 3) for k, v in out["timing"].items()}, eval_s)
    track = T.track
    res = dict(
        trip_id=T.trip_id, mode=MODE, source=source, use_hmm=use_hmm, n_obs=int(len(track)),
        gps=[[float(la), float(lo), float(t)] for lo, la, t in track],
        predicted_arcs=[int(a) for a in arcs],
        predicted_route=segments_to_lonlat(G, segments),
        status_counts=counts, n_restarts=out.get("n_restarts"),
        timing={k: round(v, 4) for k, v in out["timing"].items()} | {"eval_s": round(eval_s, 4)},
        metrics=metrics,
    )
    if extra:
        res.update(extra(G))
    return res


def _parse(upload: UploadFile, dtype, ncols, name):
    raw = upload.file.read()
    if not raw.strip():
        raise HTTPException(422, f"{name} file is empty")
    try:
        a = np.loadtxt(io.BytesIO(raw), dtype=dtype, ndmin=2)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"Could not parse {name} file ({upload.filename}): {e}")
    if a.shape[1] != ncols:
        raise HTTPException(422, f"{name} file must have {ncols} whitespace-separated columns, found {a.shape[1]}")
    return a


@app.post("/predict_upload")
def predict_upload(track: UploadFile = File(...), nodes: UploadFile = File(...), arcs: UploadFile = File(...),
                   route: UploadFile | None = File(None), use_hmm: bool = Form(True)):
    """Custom trip: predict from uploaded .track/.nodes/.arcs. The optional .route is
    read only after prediction to score it (same metrics as the evaluator flow)."""
    tid = Path(track.filename or "custom").stem[:64] or "custom"
    tr = _parse(track, float, 3, "track")
    nd = _parse(nodes, float, 2, "nodes")
    ar = _parse(arcs, np.int64, 2, "arcs")
    if not (np.abs(tr[:, 1]) <= 90).all() or not (np.abs(tr[:, 0]) <= 180).all():
        raise HTTPException(422, "track coordinates must be longitude latitude (degrees)")
    if ar.min() < 0 or ar.max() >= len(nd):
        raise HTTPException(422, f"arcs reference node ids outside 0..{len(nd) - 1}")
    if len(tr) < 2 or not (np.diff(tr[:, 2]) > 0).all():
        raise HTTPException(422, "track needs >= 2 points with strictly increasing timestamps")
    ref = _parse(route, np.int64, 1, "route").ravel() if route is not None and route.filename else None
    T = TripInputs(tid, tr, nd, ar)  # reference route is NOT part of the predictor input

    def scorer(G, xy, t, pred, ra):
        if ref is None:
            m = server_eval.route_continuity(G, np.asarray(pred), t)
            return {**{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in m.items()}, "reference_available": False}
        return server_eval.score_against_reference(G, xy, t, pred, ra, ref)

    extra = (lambda G: {"uploaded_reference_route": segments_to_lonlat(G, [list(ref)])}) if ref is not None else None
    return _run(T, use_hmm, scorer, source="upload", extra=extra)
