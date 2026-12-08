"""
Cora GCN Explorer — Streamlit UI
Talks to the FastAPI service (main.py) that serves the ONNX GCN model.

Run with:
    pip install streamlit requests pandas
    streamlit run streamlit_app.py
"""

import json
import random
import time

import pandas as pd
import requests
import streamlit as st

# ----------------------------------------------------------------------------
# Config / constants (mirrors the FastAPI service)
# ----------------------------------------------------------------------------

st.set_page_config(
    page_title="Cora GCN Explorer",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API = "https://cora-project-p6f6.onrender.com"
FEATURE_DIM = 1433
NUM_CORA_NODES = 2708

CORA_CLASSES = {
    0: "Case_Based",
    1: "Genetic_Algorithms",
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory",
}

CLASS_COLORS = {
    0: "#e3a548",
    1: "#7fb77e",
    2: "#4fd1c5",
    3: "#8c7ae6",
    4: "#e0705f",
    5: "#5b9bd5",
    6: "#d488b9",
}

# ----------------------------------------------------------------------------
# Theming — dark (near-black bg, amber + teal accents)
# ----------------------------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,500;0,600;1,500&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; }

.stApp {
    background:
      radial-gradient(circle at 12% 8%, rgba(227,165,72,0.06), transparent 40%),
      radial-gradient(circle at 88% 92%, rgba(79,209,197,0.06), transparent 40%),
      #0a0c10;
    color: #e8e6df;
}

h1, h2, h3 { font-family: 'Newsreader', serif !important; font-weight: 600 !important; color: #f4f2ea !important; }

.eyebrow {
    display:inline-flex; align-items:center; gap:8px; font-size:11px; letter-spacing:0.14em;
    text-transform:uppercase; color:#4fd1c5; border:1px solid rgba(79,209,197,0.3);
    background:rgba(79,209,197,0.06); padding:5px 12px; border-radius:100px; margin-bottom:14px;
}

section[data-testid="stSidebar"] { background: #12151c; border-right: 1px solid #232733; }

div[data-testid="stMetric"] {
    background: #161a22; border: 1px solid #232733; border-radius: 12px; padding: 12px 16px;
}
div[data-testid="stMetricLabel"] { color: #8b90a0 !important; }

.card { background:#161a22; border:1px solid #232733; border-radius:12px; padding:18px 20px; margin-bottom:14px; }
.node-tag { font-size:11px; color:#565c6d; letter-spacing:0.05em; }
.predicted-name { font-family:'Newsreader', serif; font-size:19px; font-weight:600; }
.conf-text { font-size:11px; color:#8b90a0; }

.legend-chip {
    display:inline-flex; align-items:center; gap:6px; font-size:11px; color:#8b90a0;
    border:1px solid #1b1f29; padding:5px 10px; border-radius:100px; background:#161a22; margin:2px;
}
.legend-sw { width:8px; height:8px; border-radius:50%; display:inline-block; }

.stButton > button {
    background:#e3a548; color:#171207; border:none; font-weight:700; border-radius:9px;
    font-family:'JetBrains Mono', monospace; letter-spacing:0.02em;
}
.stButton > button:hover { filter:brightness(1.08); color:#171207; }

div[data-baseweb="tab-list"] { gap: 4px; }
button[data-baseweb="tab"] { font-family:'JetBrains Mono', monospace; }

.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background:#161a22 !important; border:1px solid #232733 !important; color:#e8e6df !important;
    font-family:'JetBrains Mono', monospace !important;
}

hr { border-color: #1b1f29 !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# API helpers
# ----------------------------------------------------------------------------


def check_health(base: str, wait: bool = False, max_wait: int = 90):
    """Return (ok, message). With wait=True, keep retrying while Render wakes up."""
    deadline = time.time() + (max_wait if wait else 0)
    last = "no response"
    while True:
        try:
            res = requests.get(f"{base}/health", timeout=10)
            if res.status_code == 200:
                providers = ", ".join(res.json().get("providers", [])) or "ready"
                return True, f"online · {providers}"
            last = f"HTTP {res.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
        except ValueError:
            last = "invalid response"
        if time.time() >= deadline:
            return False, last
        time.sleep(5)


def call_api(base: str, path: str, payload: dict):
    """POST to the API. Returns (data, error_message)."""
    try:
        res = requests.post(f"{base}{path}", json=payload, timeout=120)
    except requests.RequestException as exc:
        return None, f"Could not reach the API: {exc}"

    if res.status_code == 200:
        try:
            return res.json(), None
        except ValueError:
            return None, "The API returned an invalid response."

    detail = ""
    try:
        detail = res.json().get("detail", "")
    except Exception:  # noqa: BLE001
        pass
    if res.status_code in (502, 503, 504):
        return None, (
            f"The server is not available (HTTP {res.status_code}). It may be waking up — "
            "click 'Wake up / check health' in the sidebar and try again."
        )
    return None, f"HTTP {res.status_code}: {detail or res.text[:200]}"


def get_probs(pred: dict):
    """The API spells this key 'probabilites'; accept the correct spelling too."""
    probs = pred.get("probabilities")
    if probs is None:
        probs = pred.get("probabilites")
    return probs


# ----------------------------------------------------------------------------
# Sidebar — API connection
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Connection")
    api_base = st.text_input("API base URL", value=DEFAULT_API).rstrip("/")

    wake = st.button("Wake up / check health")
    if wake:
        with st.spinner("Contacting the server, this can take up to a minute…"):
            st.session_state["health"] = (api_base, *check_health(api_base, wait=True))
    elif st.session_state.get("health", (None,))[0] != api_base:
        st.session_state["health"] = (api_base, *check_health(api_base, wait=False))

    _, health_ok, health_msg = st.session_state["health"]
    if health_ok:
        st.success(health_msg)
    else:
        st.warning(
            f"Not responding ({health_msg}). Free Render servers sleep when idle — "
            "click the button above and wait."
        )

    st.markdown("---")
    st.markdown("### Model")
    st.caption("SimpleGCN · ONNX Runtime")
    st.markdown(
        f"""
- **Feature dimension:** {FEATURE_DIM}
- **Classes:** {len(CORA_CLASSES)}
- **Dataset:** Cora citation network
"""
    )
    st.markdown("---")
    st.markdown("### Topic legend")
    legend_html = "".join(
        f'<span class="legend-chip"><span class="legend-sw" style="background:{CLASS_COLORS[i]}"></span>'
        f'{name.replace("_", " ")}</span>'
        for i, name in CORA_CLASSES.items()
    )
    st.markdown(legend_html, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

st.markdown(
    '<div class="eyebrow">◆ graph neural network · node classification</div>',
    unsafe_allow_html=True,
)
st.title("Cora GCN Explorer")
st.caption(
    "Classify citation-network papers into one of seven research topics using a trained "
    "graph convolutional network, served over ONNX Runtime."
)
st.write("")

# ----------------------------------------------------------------------------
# Result rendering
# ----------------------------------------------------------------------------


def render_predictions(data: dict):
    col1, col2 = st.columns(2)
    col1.metric("Nodes in graph", data.get("num_nodes", "–"))
    col2.metric("Edges in graph", data.get("num_edges", "–"))
    st.write("")

    for pred in data.get("predictions", []):
        probs = get_probs(pred)
        if probs is None:
            st.error("The API response has no probabilities field.")
            continue

        class_id = pred["predicted_class_id"]
        color = CLASS_COLORS.get(class_id, "#8b90a0")
        name = pred["predicted_class_name"].replace("_", " ")
        conf = probs[class_id] * 100

        st.markdown(
            f'<div class="card">'
            f'<div class="node-tag">NODE #{pred["node_index"]}</div>'
            f'<div style="display:flex; align-items:center; gap:8px; margin-top:4px;">'
            f'<span style="width:10px;height:10px;border-radius:3px;background:{color};display:inline-block;"></span>'
            f'<span class="predicted-name">{name}</span>'
            f'<span class="conf-text">{conf:.1f}% confidence</span>'
            f"</div></div>",
            unsafe_allow_html=True,
        )

        df = pd.DataFrame(
            {
                "topic": [c.replace("_", " ") for c in CORA_CLASSES.values()],
                "probability": probs,
                "class_id": list(CORA_CLASSES.keys()),
            }
        ).sort_values("probability", ascending=True)

        for _, row in df.iterrows():
            cid = int(row["class_id"])
            pct = row["probability"] * 100
            label_color = "#f4f2ea" if cid == class_id else "#8b90a0"
            bcol1, bcol2, bcol3 = st.columns([2.2, 5, 1])
            bcol1.markdown(
                f"<span style='font-size:12px;color:{label_color}'>{row['topic']}</span>",
                unsafe_allow_html=True,
            )
            bcol2.markdown(
                f'<div style="background:#1b1f29;border-radius:100px;height:8px;overflow:hidden;margin-top:4px;">'
                f'<div style="width:{pct:.1f}%;height:100%;background:{CLASS_COLORS[cid]};border-radius:100px;"></div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            bcol3.markdown(
                f"<span style='font-size:11px;color:#565c6d;'>{pct:.1f}%</span>",
                unsafe_allow_html=True,
            )

        with st.expander("Raw logits"):
            st.code(json.dumps([round(v, 4) for v in pred["logits"]]), language="json")

        st.write("")


# ----------------------------------------------------------------------------
# Main tabs — real Cora nodes vs. custom graph
# ----------------------------------------------------------------------------

tab_cora, tab_custom = st.tabs(["Real Cora papers", "Custom graph"])

with tab_cora:
    st.markdown(f"Query real papers from the Cora citation dataset by index (0–{NUM_CORA_NODES - 1}).")
    indices_raw = st.text_input("Node indices (comma-separated)", value="0, 1, 2, 3", key="cora_indices")

    if st.button("Classify these papers", key="run_cora"):
        try:
            indices = [int(x.strip()) for x in indices_raw.split(",") if x.strip() != ""]
            if not indices:
                raise ValueError("enter at least one node index")
            out_of_range = [i for i in indices if i < 0 or i >= NUM_CORA_NODES]
            if out_of_range:
                raise ValueError(f"{out_of_range} outside 0–{NUM_CORA_NODES - 1}")
        except ValueError as exc:
            st.error(f"Invalid node indices: {exc}")
        else:
            with st.spinner("Running inference over the Cora graph…"):
                data, err = call_api(api_base, "/predict/cora_node", {"node_indices": indices})
            if err:
                st.error(err)
            else:
                render_predictions(data)

with tab_custom:
    st.markdown(
        f"Submit your own node features (each a vector of **{FEATURE_DIM}** numbers) and optional edges."
    )

    gen_col1, gen_col2 = st.columns([1, 3])
    with gen_col1:
        gen_count = st.number_input("Random nodes", min_value=1, max_value=20, value=4, step=1)
    with gen_col2:
        st.write("")
        st.write("")
        generate = st.button("Generate random graph", key="gen_random")

    # Must run BEFORE the text areas below are created.
    if generate:
        n = int(gen_count)
        feats = [[1 if random.random() > 0.94 else 0 for _ in range(FEATURE_DIM)] for _ in range(n)]
        src, dst = [], []
        for i in range(n):
            j = (i + 1) % n
            src += [i, j]
            dst += [j, i]
        st.session_state["custom_features"] = json.dumps(feats)
        st.session_state["custom_edges"] = json.dumps([src, dst])

    features_raw = st.text_area(
        "Node features (JSON array of arrays)",
        height=140,
        key="custom_features",
        placeholder="[[0, 0, 1, ...], [0, 1, 0, ...]]",
    )
    edges_raw = st.text_area(
        "Edge indices — optional, shape [2, num_edges]",
        height=90,
        key="custom_edges",
        placeholder="[[0, 1, 2], [1, 2, 0]]  (leave blank for self-loops only)",
    )
    st.caption("If edges are omitted, the API self-loops every node — no message passing between nodes.")

    if st.button("Classify custom graph", key="run_custom"):
        payload = None
        try:
            features = json.loads(features_raw)
            if not isinstance(features, list) or not features:
                raise ValueError("must be a non-empty array of arrays")
            bad = [
                i for i, v in enumerate(features)
                if not isinstance(v, list) or len(v) != FEATURE_DIM
            ]
            if bad:
                raise ValueError(f"nodes at index {bad} do not have {FEATURE_DIM} features")
            payload = {"node_features": features}
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid node features: {exc}")

        if payload is not None and edges_raw.strip():
            try:
                edges = json.loads(edges_raw)
                if not (isinstance(edges, list) and len(edges) == 2):
                    raise ValueError("must have shape [2, num_edges]")
                payload["edge_indices"] = edges
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(f"Invalid edge indices: {exc}")
                payload = None

        if payload is not None:
            with st.spinner("Running inference…"):
                data, err = call_api(api_base, "/predict", payload)
            if err:
                st.error(err)
            else:
                render_predictions(data)

st.markdown("---")
st.caption(
    f"Cora GCN Explorer · talks to `{api_base}` · 7-class topic model over {FEATURE_DIM}-dim bag-of-words features"
)
