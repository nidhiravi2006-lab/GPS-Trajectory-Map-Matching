"""Integrity checks. Run: python -m pytest -q tests"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathsnap.io import list_trips, load_inference_inputs, load_reference_route  # noqa: E402
from pathsnap.geo import LocalProjection, haversine_m  # noqa: E402
from pathsnap.graph import build_graph  # noqa: E402

INFERENCE_MODULES = ["inference.py", "candidates.py", "features.py", "hmm.py", "graph.py", "geo.py"]
FORBIDDEN = {"align", "evaluate", "server_eval", "expdata"}


def _imports(path):
    tree = ast.parse(path.read_text())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            names.add(n.module.split(".")[-1])
        elif isinstance(n, ast.Import):
            names.update(a.name.split(".")[-1] for a in n.names)
    return names


@pytest.mark.parametrize("mod", INFERENCE_MODULES)
def test_inference_modules_never_touch_reference(mod):
    p = ROOT / "src" / "pathsnap" / mod
    assert not (_imports(p) & FORBIDDEN), f"{mod} imports reference-side module"
    src = p.read_text()
    assert "load_reference_route" not in src and ".route" not in src.replace("route_segments", "")


def test_predictor_runs_without_route_file(tmp_path):
    """Copy a trip WITHOUT its .route file and predict: must work."""
    from pathsnap.inference import Predictor
    tid = list_trips("student_test")[0]
    d = tmp_path / "evaluator_test" / tid
    d.mkdir(parents=True)
    src = ROOT / "data" / "raw" / "student_test" / tid
    for ext in ("track", "nodes", "arcs"):
        (d / f"{tid}.{ext}").write_bytes((src / f"{tid}.{ext}").read_bytes())
    T = load_inference_inputs(tid, "evaluator_test", tmp_path)
    out = Predictor(ROOT / "artifacts").predict(T)
    assert len(out["hmm_arc"]) == len(T.track)
    assert (out["hmm_arc"] >= 0).mean() > 0.95


def test_arc_ids_map_to_original_rows():
    tid = list_trips("train")[0]
    T = load_inference_inputs(tid, "train")
    G = build_graph(T.track, T.nodes, T.arcs)
    raw = np.loadtxt(ROOT / "data" / "raw" / "train" / tid / f"{tid}.arcs", dtype=int)
    assert np.array_equal(G.arcs, raw)
    # canonical id points to an arc with identical endpoints
    assert np.array_equal(G.arcs[G.canon], G.arcs)


def test_coordinate_order_and_units():
    tid = list_trips("train")[0]
    T = load_inference_inputs(tid, "train")
    lon, lat = T.track[:, 0], T.track[:, 1]
    assert (np.abs(lat) <= 90).all() and (np.abs(lon) <= 180).all()
    P = LocalProjection.for_track(T.track)
    xy = P.fwd(T.track[:, :2])
    d_proj = np.hypot(*np.diff(xy, axis=0).T)
    d_hav = haversine_m(lon[:-1], lat[:-1], lon[1:], lat[1:])
    assert np.max(np.abs(d_proj - d_hav)) < 1.0  # metres
    assert np.allclose(P.inv(xy), T.track[:, :2], atol=1e-9)


def test_folds_have_no_trip_overlap():
    fa = pd.read_csv(ROOT / "results" / "models" / "fold_assignment.csv", dtype={"trip_id": str})
    assert fa.trip_id.is_unique and len(fa) == 80
    assert set(fa.trip_id) == set(list_trips("train"))
    assert not set(fa.trip_id) & set(list_trips("student_test"))


def test_route_has_more_obs_than_entries_and_is_not_zipped():
    tid = "00000001"
    T = load_inference_inputs(tid, "train")
    r = load_reference_route(tid, "train")
    assert len(T.track) == 1315 and len(r) == 525


def test_hmm_handles_disconnected_candidates():
    from pathsnap.hmm import decode
    tid = list_trips("student_test")[0]
    T = load_inference_inputs(tid, "student_test")
    G = build_graph(T.track, T.nodes, T.arcs)
    xy = G.proj.fwd(T.track[:3, :2]); t = np.array([0.0, 1.0, 2.0])
    # observation 1 has no candidates; obs 2 only an arc far away / unrelated
    far = int(np.argmax(np.hypot(*(G.A - xy[0]).T)))
    near = int(G.canon[G.arcs_near(xy[0], 50)[0]])
    res = decode(G, xy, t, np.array([0, 2]), np.array([near, far]), np.array([0.5, 0.5]), np.array([0.9, 0.9]))
    assert res.status[1] == "no_candidates" and res.status[2] == "restart"
    assert len(res.route_segments) == 2  # not joined by a straight line


def test_api_inference_roundtrip():
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT))
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    tid = c.get("/trips").json()["trips"][0]
    r = c.post("/predict", json={"trip_id": tid}).json()
    assert "route" not in {k for k in r if k != "predicted_route"}
    assert set(r) >= {"gps", "predicted_route", "metrics", "timing"}
    assert "reference_route" not in r and "labels" not in r
    assert c.post("/predict", json={"trip_id": "nope"}).status_code == 404


def test_live_inference_matches_offline_probabilities():
    """API/predictor features + probabilities must equal the offline evaluation ones."""
    from pathsnap.inference import Predictor
    from pathsnap.candidates import generate_candidates
    from pathsnap.features import build_features, model_input
    P = Predictor(ROOT / "artifacts")
    tid = "00000077"
    T = load_inference_inputs(tid, "student_test")
    G = build_graph(T.track, T.nodes, T.arcs)
    xy = G.proj.fwd(T.track[:, :2])
    c, _ = generate_candidates(G, xy)
    f = build_features(G, xy, T.track[:, 2], c)
    p = P.model.predict_proba(model_input(f))[:, 1]
    stored = pd.read_parquet(ROOT / "results" / "hmm" / f"test_probs_{P.meta['model_name']}.parquet")
    stored = stored[stored.trip_id == tid]
    live = f[["obs", "arc"]].assign(p=p)
    m = live.merge(stored[["obs", "arc", "p"]], on=["obs", "arc"], how="outer", suffixes=("_live", "_stored"), indicator=True)
    assert (m._merge == "both").all()  # identical candidate sets (order may differ on ties across OS)
    assert np.allclose(m.p_live, m.p_stored, atol=1e-3)  # float rounding differs slightly across OS/BLAS


def test_upload_endpoint_matches_id_based_and_validates():
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT))
    from api.main import app
    c = TestClient(app)
    tid = "00000009"
    d = ROOT / "data" / "raw" / "student_test" / tid
    f = lambda ext: (f"{tid}.{ext}", (d / f"{tid}.{ext}").read_bytes())  # noqa: E731
    up = c.post("/predict_upload", files={"track": f("track"), "nodes": f("nodes"), "arcs": f("arcs"), "route": f("route")}).json()
    ref = c.post("/predict", json={"trip_id": tid}).json()
    assert up["metrics"]["top1"] == ref["metrics"]["top1"] and up["metrics"]["route_f1"] == ref["metrics"]["route_f1"]
    no_ref = c.post("/predict_upload", files={"track": f("track"), "nodes": f("nodes"), "arcs": f("arcs")}).json()
    assert no_ref["metrics"]["reference_available"] is False and no_ref["predicted_arcs"] == up["predicted_arcs"]
    bad = c.post("/predict_upload", files={"track": f("nodes"), "nodes": f("nodes"), "arcs": f("arcs")})
    assert bad.status_code == 422
