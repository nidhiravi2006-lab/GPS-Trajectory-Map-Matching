"""PathSnap evaluator UI (Laptop 2). Talks ONLY to the API; holds no data or model.
Run:  streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501
Set the backend URL in the sidebar (or env PATHSNAP_API_URL), e.g. http://192.168.1.20:8000

Tabs:
  * Evaluation trips  - pick a server-side trip id; reference stays on the server.
  * Upload custom trip - upload .track/.nodes/.arcs (+ optional .route to score it).
"""
import math
import os

import folium
import requests
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="PathSnap", layout="wide")
st.title("PathSnap — Map-Matching & Route Reconstruction")

api = st.sidebar.text_input("Backend URL", os.environ.get("PATHSNAP_API_URL", "http://localhost:8000")).rstrip("/")
use_hmm = st.sidebar.checkbox("Use HMM / Viterbi decoding", value=True)
max_pts = st.sidebar.slider("Max GPS points drawn", 200, 5000, 1500, step=100)

try:
    h = requests.get(f"{api}/health", timeout=5).json()
    st.sidebar.success(f"API online · mode: {h['mode']} · partition: {h['partition']} · model: {h['model']}")
    if h["mode"] != "evaluator":
        st.sidebar.warning("Development mode (student_test trips). Evaluator trips not loaded on the server.")
    trips = requests.get(f"{api}/trips", timeout=10).json()["trips"]
except Exception as e:  # noqa: BLE001
    st.error(f"Cannot reach API at {api}: {e}")
    st.stop()


def call(fn):
    try:
        r = fn()
        if r.status_code >= 400:
            st.error(f"API error {r.status_code}: {r.text}")
            return None
        return r.json()
    except Exception as e:  # noqa: BLE001
        st.error(f"Request failed: {e}")
        return None


def render(res, key):
    m = res["metrics"]
    c = st.columns(5)
    c[0].metric("Top-1 accuracy (proxy labels)", f"{m['top1']:.2%}" if "top1" in m else "n/a (no reference)")
    c[1].metric("Route F1 (length-weighted)", f"{m['route_f1']:.2%}" if "route_f1" in m else "n/a (no reference)")
    c[2].metric("Route continuity", f"{m['continuity']:.2%}")
    c[3].metric("GPS observations", res["n_obs"])
    c[4].metric("Server time (s)", res["timing"]["total_s"])
    with st.expander("Details"):
        st.json({k: res.get(k) for k in ("trip_id", "source", "mode", "use_hmm", "status_counts", "n_restarts", "timing", "metrics")})

    gps = res["gps"]
    step = max(1, len(gps) // max_pts)
    lat = [p[0] for p in gps]; lon = [p[1] for p in gps]
    fmap = folium.Map(tiles="OpenStreetMap")
    if res.get("uploaded_reference_route"):
        ref_layer = folium.FeatureGroup(name="Your uploaded reference route (green)")
        for line in res["uploaded_reference_route"]:
            folium.PolyLine(line, color="green", weight=8, opacity=0.45).add_to(ref_layer)
        ref_layer.add_to(fmap)
    g_layer = folium.FeatureGroup(name="GPS observations (blue)")
    for p in gps[::step]:
        folium.CircleMarker([p[0], p[1]], radius=2, color="#1f77b4", fill=True, fill_opacity=0.7, weight=0).add_to(g_layer)
    g_layer.add_to(fmap)
    r_layer = folium.FeatureGroup(name="Predicted route (red)")
    for line in res["predicted_route"]:
        if len(line) >= 2:
            folium.PolyLine(line, color="#d62728", weight=4, opacity=0.85).add_to(r_layer)
    r_layer.add_to(fmap)
    folium.Marker([lat[0], lon[0]], tooltip="Start", icon=folium.Icon(color="green")).add_to(fmap)
    folium.Marker([lat[-1], lon[-1]], tooltip="End", icon=folium.Icon(color="black")).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    # explicit centre + zoom (st_folium can ignore fit_bounds): zoom so the trip fills ~900 px
    span = max(max(lon) - min(lon), (max(lat) - min(lat)) * 1.6, 1e-4)
    zoom = int(min(17, max(3, math.floor(math.log2(360 * 900 / (256 * span))))))
    center = [(min(lat) + max(lat)) / 2, (min(lon) + max(lon)) / 2]
    st_folium(fmap, center=center, zoom=zoom, height=620, use_container_width=True,
              returned_objects=[], key=f"map_{key}_{res['trip_id']}_{res['use_hmm']}")


tab_eval, tab_up = st.tabs(["Evaluation trips", "Upload custom trip"])

with tab_eval:
    trip = st.selectbox(f"Select one of the {len(trips)} trips", trips)
    if st.button("Run prediction", type="primary", key="run_eval"):
        with st.spinner(f"Sending trip {trip} to the API..."):
            out = call(lambda: requests.post(f"{api}/predict", json={"trip_id": trip, "use_hmm": use_hmm}, timeout=300))
            if out:
                st.session_state["res"] = out
    if st.session_state.get("res"):
        render(st.session_state["res"], "eval")
        st.caption("Blue dots: raw GPS (subsampled for drawing). Red: route reconstructed by the API. "
                   "Reference routes stay on the server and are never sent to this UI.")

with tab_up:
    st.markdown("Upload a trip in the dataset format. **.track**, **.nodes** and **.arcs** are used for prediction; "
                "the optional **.route** is used only afterwards, to score the prediction.")
    c1, c2 = st.columns(2)
    f_track = c1.file_uploader(".track  (lon lat t)", key="u_track")
    f_nodes = c1.file_uploader(".nodes  (lon lat)", key="u_nodes")
    f_arcs = c2.file_uploader(".arcs  (from_node to_node)", key="u_arcs")
    f_route = c2.file_uploader(".route  (arc_id per line) — optional, for accuracy", key="u_route")
    ready = f_track is not None and f_nodes is not None and f_arcs is not None
    if st.button("Run prediction on uploaded trip", type="primary", disabled=not ready, key="run_up"):
        files = {"track": (f_track.name, f_track.getvalue()), "nodes": (f_nodes.name, f_nodes.getvalue()),
                 "arcs": (f_arcs.name, f_arcs.getvalue())}
        if f_route is not None:
            files["route"] = (f_route.name, f_route.getvalue())
        with st.spinner("Uploading and predicting..."):
            out = call(lambda: requests.post(f"{api}/predict_upload", files=files,
                                             data={"use_hmm": str(use_hmm).lower()}, timeout=600))
            if out:
                st.session_state["res_up"] = out
    if not ready:
        st.info("Upload .track, .nodes and .arcs to enable prediction.")
    if st.session_state.get("res_up"):
        render(st.session_state["res_up"], "up")
        st.caption("Green: the reference route you uploaded (if any). Red: route reconstructed by the API from track/nodes/arcs only.")
