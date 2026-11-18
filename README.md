# PathSnap — Map-Matching & Route Reconstruction

Our solution matches noisy GPS points to the road network and rebuilds the route the vehicle drove. It has four stages:

1. Generate candidate road segments near each GPS point.
2. Score each candidate with a classifier (we compared five).
3. Decode the most likely route with an HMM and the Viterbi algorithm.
4. Serve the result through a FastAPI backend (Laptop 1) and a Streamlit + Folium UI (Laptop 2).

## Repository layout

```
src/pathsnap/      library code
  io.py            raw-file loaders (inference loader never opens .route)
  geo.py           per-trip local metric projection (+ haversine check)
  graph.py         directed road graph, canonical arc ids, KD-tree segment index
  candidates.py    adaptive-radius candidate generation        [inference]
  features.py      candidate features                          [inference]
  hmm.py           HMM + log-space Viterbi + route reconstruction [inference]
  inference.py     Predictor (loads artifacts once)            [inference]
  align.py         reference alignment -> proxy labels         [training/eval only]
  evaluate.py      metrics                                     [training/eval only]
  server_eval.py   API-side scoring after prediction           [eval only]
  models.py        the five model configurations
scripts/           01_audit 02_align 03_build_dataset 04_train_models 05_tune 06_final_and_hmm 07_eda_plots 08_result_plots
api/main.py        FastAPI backend (Laptop 1)
ui/app.py          Streamlit UI (Laptop 2)
artifacts/         final_model.json + models/*.joblib
results/           audit/ models/ tuning/ hmm/ plots/ maps/  (all CSV/JSON/PNG/HTML evidence)
tests/             integrity tests (leakage, ids, folds, units, API)
report/            technical report draft
```

## Setup (both laptops)

You need Python 3.10–3.13.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to the version the model was trained with. Saved joblib models must be loaded with that same version.

## Data layout (Laptop 1)

```
data/raw/train/<trip>/<trip>.{track,nodes,arcs,route}
data/raw/student_test/<trip>/...
data/raw/evaluator_test/<trip>/...     # put the 10 reserved trips here on evaluation day
```

To use a different location, set `PATHSNAP_DATA=<folder containing the partition folders>`.

## Reproduce training (Laptop 1, ~30–40 min on a 2-core CPU)

```bash
python scripts/01_audit.py            # dataset audit -> results/audit
python scripts/02_align.py            # proxy observation labels (reference alignment)
python scripts/03_build_dataset.py    # candidates + features -> data/features/*.parquet
python scripts/04_train_models.py     # 5 models, grouped 5-fold CV + student_test
python scripts/05_tune.py 30 1200     # Optuna TPE on HistGradientBoosting
python scripts/06_final_and_hmm.py    # tuned vs untuned, decoder grid, classifier vs HMM, artifacts
python scripts/07_eda_plots.py        # EDA figures + Folium maps
python scripts/08_result_plots.py     # comparison figures + prediction maps
python -m pytest -q tests             # integrity checks
```

## Two-laptop demo

Both laptops must be on the same Wi-Fi or hotspot.

**Laptop 1 (API):**

```bash
ipconfig            # note the IPv4 address, e.g. 192.168.1.20  (macOS/Linux: ifconfig / ip a)
# evaluator mode is selected automatically when data/raw/evaluator_test exists; otherwise development mode
set PATHSNAP_PARTITION=evaluator_test          # PowerShell: $env:PATHSNAP_PARTITION="evaluator_test"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

If Windows asks about the firewall, allow access on private networks. Otherwise, add an inbound rule for TCP port 8000.

Check from Laptop 2: `curl http://192.168.1.20:8000/health`

The terminal on Laptop 1 shows request logs for every call: `PREDICT trip=…`, `RESULT trip=… top1=… timing=…`, and `POST /predict from <laptop-2-ip> -> 200`.

**Laptop 2 (UI):**

```bash
set PATHSNAP_API_URL=http://192.168.1.20:8000   # or type it into the sidebar
streamlit run ui/app.py
```

Pick one of the trips and click **Run prediction**. The UI shows Top-1 accuracy (proxy labels), route F1, continuity, server time, the raw GPS points and the predicted route.

### API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | /health | – | status, mode, partition, model, decoder settings |
| GET | /trips | – | trip ids in the served partition |
| POST | /predict | `{"trip_id": "00000040", "use_hmm": true}` | GPS points, predicted arc per point, predicted route polylines, status counts, timing, server-side metrics |

| POST | /predict_upload | multipart: `track`, `nodes`, `arcs` files (+ optional `route`), `use_hmm` | same as /predict; when a `route` is uploaded, also its geometry (`uploaded_reference_route`) and the accuracy metrics |

**Custom trips.** In the UI, the **Upload custom trip** tab sends the files to `/predict_upload`. The model uses only `.track`, `.nodes` and `.arcs`. If you also upload a `.route`, it is read only after prediction finishes, to compute the same metrics as for the evaluation trips. Example from the command line:
`curl -X POST http://<ip>:8000/predict_upload -F track=@x.track -F nodes=@x.nodes -F arcs=@x.arcs -F route=@x.route`

The reference route is read on the server only after prediction finishes, and only to compute metrics. Reference geometry and labels are never sent in responses.

## Key design decisions (defend in viva)

- **Labels.** `.route` is a sequence of arcs, not one label per GPS point; for example, trip 00000001 has 1,315 points but 525 route entries. We create *proxy* per-point labels with a monotone alignment along the route sequence (`align.py`). It enforces route order, keeps repeated traversals as separate positions, and marks points with no route arc within 50 m as *unaligned*. Those points are reported separately and never counted as correct.
- **Distances.** Each trip gets its own local equirectangular projection centred on that trip. The data covers about 89 locations worldwide, so one shared projection would be wrong. Over every GPS step, the maximum error against haversine distance is 0.68 m.
- **Leakage.** The inference modules never import alignment or evaluation code (enforced by a test). We use trip-grouped 5-fold CV, and the fold map is in `results/models/fold_assignment.csv`. Student-test was used only for development comparisons.
- **Metrics.** See the docstring in `src/pathsnap/evaluate.py` for the denominators and the obs-weighted versus trip-mean definitions.
