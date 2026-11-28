import glob
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="ParkSense | Smart Parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)




SIZE = 96
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THRESHOLD = 0.50

MODELS = {
    "Small CNN": "models/cnn_best.onnx",
    "ResNet18": "models/resnet18_best.onnx",
    "HOG + Linear SVM": "models/hog_svm.joblib",
}


OCCUPIED = (70, 70, 235)   
VACANT = (90, 200, 90)     
MISMATCH = (0, 215, 255)   

SUPPORTED_UPLOAD_LOTS = ("PUCPR", "UFPR05")
layout_file = Path("layouts/layouts.json")
try:
    all_layouts = json.loads(layout_file.read_text(encoding="utf-8")) if layout_file.exists() else {}
except (OSError, json.JSONDecodeError):
    all_layouts = {}
LAYOUTS = {name: all_layouts[name] for name in SUPPORTED_UPLOAD_LOTS if name in all_layouts}




with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-mark">P</div>
      <div class="sidebar-brand-copy">
        <div class="sidebar-name">ParkSense</div>
        <div class="sidebar-tagline">PARKING INTELLIGENCE</div>
      </div>
    </div>
    <div class="sidebar-section-label">APPEARANCE</div>
    """, unsafe_allow_html=True)
    theme_mode = st.radio(
        "Appearance",
        options=["Light", "Dark"],
        horizontal=True,
        index=0,
        label_visibility="collapsed",
        help="Choose a light cream-and-navy theme or a dark navy theme.",
        key="parksense_appearance",
    )
    st.markdown('<div class="sidebar-divider"></div><div class="sidebar-section-label">PREDICTION SETTINGS</div>', unsafe_allow_html=True)
    model_name = st.selectbox("Prediction model", list(MODELS.keys()), index=1)
    st.caption("Decision threshold is fixed at 0.50")
    show_mistakes = st.toggle(
        "Highlight XML disagreements",
        value=True,
        help="Yellow outlines mark spaces where a prediction differs from a supplied XML ground-truth label. This is unavailable in layout-only uploads.",
    )
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.caption("AIC354 · Machine Learning Fundamentals · COMSATS Lahore")

if theme_mode == "Light":
    C = {
        "bg": "#F5F2EA", "surface": "#FFFFFF", "surface2": "#ECE8DF",
        "text": "#171D26", "muted": "#465363", "line": "#D8DEE7",
        "sidebar": "#E9E5DB", "sidebar_text": "#171D26", "sidebar_muted": "#465363",
        "accent": "#E87524", "accent_hover": "#C95F18",
        "accent_soft": "#FFF0E4", "hero1": "#172B49", "hero2": "#315A7C",
        "plot_template": "plotly_white", "grid": "#DCE2E8", "plot_text": "#202A36",
        "card_shadow": "0 10px 28px rgba(27,48,75,.07)",
        "chart_blue": "#4D7599", "chart_green": "#5A8C79", "chart_gold": "#C89435", "chart_slate": "#8795A4",
    }
else:
    C = {
        "bg": "#0B1422", "surface": "#142238", "surface2": "#1C2D43",
        "text": "#F3F0E7", "muted": "#B9C4D1", "line": "#30445D",
        "sidebar": "#081321", "sidebar_text": "#F3F0E7", "sidebar_muted": "#B9C4D1",
        "accent": "#F28B3B", "accent_hover": "#FFAA63",
        "accent_soft": "#3A291D", "hero1": "#101E32", "hero2": "#284D6C",
        "plot_template": "plotly_dark", "grid": "#34475C", "plot_text": "#F0F3F6",
        "card_shadow": "0 12px 32px rgba(0,0,0,.22)",
        "chart_blue": "#78A9D3", "chart_green": "#75B99F", "chart_gold": "#E2B35C", "chart_slate": "#93A0B0",
    }

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root {{
  --ps-bg:{C['bg']}; --ps-surface:{C['surface']}; --ps-surface2:{C['surface2']};
  --ps-text:{C['text']}; --ps-muted:{C['muted']}; --ps-line:{C['line']};
  --ps-accent:{C['accent']}; --ps-accent-hover:{C['accent_hover']}; --ps-accent-soft:{C['accent_soft']};
  color-scheme:{'light' if theme_mode == 'Light' else 'dark'};
}}
html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; font-size:16px; }}
.stApp, [data-testid="stAppViewContainer"] {{ background:var(--ps-bg); color:var(--ps-text); }}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:1480px; padding-top:1.7rem; padding-bottom:2.8rem; }}
[data-testid="stSidebar"] {{ background:{C['sidebar']}; border-right:1px solid {C['line']}; }}
[data-testid="stSidebar"] {{ color:{C['sidebar_text']}; font-size:1rem; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] p {{ color:{C['sidebar_text']} !important; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color:{C['sidebar_muted']} !important; }}
.sidebar-brand {{ display:flex; align-items:center; gap:.7rem; padding:.3rem .1rem .85rem; }}
.sidebar-mark {{ width:38px; height:38px; display:flex; align-items:center; justify-content:center; border-radius:13px; background:linear-gradient(140deg,{C['accent']},#F4A261); color:#fff; font-family:'Manrope',sans-serif; font-size:1.3rem; font-weight:800; box-shadow:0 6px 16px rgba(232,117,36,.22); }}
.sidebar-name {{ color:{C['sidebar_text']}; font-family:'Manrope',sans-serif; font-size:1.15rem; font-weight:800; letter-spacing:-.04em; line-height:1.1; }}
.sidebar-tagline {{ color:{C['sidebar_muted']}; font-size:.72rem; font-weight:800; letter-spacing:.12em; margin-top:.25rem; }}
.sidebar-section-label {{ color:{C['sidebar_muted']}; font-size:.74rem; font-weight:800; letter-spacing:.13em; margin:.25rem 0 .45rem; }}
.sidebar-divider {{ height:1px; background:{C['line']}; margin:1.1rem 0; }}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {{ display:flex; gap:.55rem; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ min-height:2.55rem; justify-content:center; background:{C['surface']}; border:1px solid {C['line']}; border-radius:11px; padding:.48rem .78rem; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {{ color:{C['text']} !important; font-weight:700; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{ background:{C['accent_soft']}; border-color:{C['accent']}; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {{ color:{C['accent']} !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {{ background:{C['surface']}; border:1px solid {C['line']}; border-radius:11px; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] * {{ color:{C['text']} !important; }}
h1,h2,h3,h4 {{ font-family:'Manrope','DM Sans',sans-serif; letter-spacing:-.035em; color:var(--ps-text); }}
.hero {{ position:relative; isolation:isolate; overflow:hidden; padding:1.9rem 2.2rem; border-radius:24px; margin:.2rem 0 1.35rem; background:linear-gradient(115deg,{C['hero1']} 0%,{C['hero2']} 100%); border:1px solid rgba(232,117,36,.42); box-shadow:{C['card_shadow']}; }}
.hero:after {{ content:"P"; position:absolute; z-index:-1; right:3.2rem; top:-4.7rem; font-family:'Manrope',sans-serif; font-size:15rem; font-weight:800; line-height:1; color:rgba(232,117,36,.105); pointer-events:none; }}
.hero-head {{ display:flex; align-items:center; gap:1rem; }}
.hero-mark {{ flex:0 0 50px; width:50px; height:50px; display:flex; align-items:center; justify-content:center; background:linear-gradient(145deg,{C['accent']},#F4A261); color:#fff; border-radius:17px; font-family:'Manrope',sans-serif; font-size:1.75rem; font-weight:800; box-shadow:0 8px 22px rgba(232,117,36,.22); }}
.hero-kicker {{ color:#FFE0BD; font-size:.78rem; font-weight:800; letter-spacing:.17em; text-transform:uppercase; margin-bottom:.3rem; }}
.hero h1 {{ margin:0; font-family:'Manrope',sans-serif; font-size:clamp(2.1rem,3.2vw,3rem); font-weight:800; line-height:1.08; color:#F8FAFC !important; letter-spacing:-.055em; }}
.hero p, .hero .hero-description {{ margin:1.05rem 0 0; max-width:900px; color:#F7F1E7 !important; -webkit-text-fill-color:#F7F1E7 !important; opacity:1 !important; font-size:1.12rem; line-height:1.6; font-weight:500; }}
.hero-pills {{ display:flex; gap:.6rem; flex-wrap:wrap; margin-top:1.2rem; }}
.pill {{ display:inline-flex; align-items:center; padding:.42rem .85rem; border-radius:999px; background:rgba(232,117,36,.16); border:1px solid rgba(251,146,60,.48); color:#FFF0DE !important; font-size:.92rem; font-weight:750; }}
.section-intro {{ color:var(--ps-muted); font-size:1.05rem; margin-top:-.2rem; margin-bottom:1.2rem; line-height:1.7; }}
.panel {{ background:var(--ps-surface); border:1px solid var(--ps-line); border-radius:20px; padding:1.55rem 1.7rem; box-shadow:{C['card_shadow']}; margin-bottom:.65rem; }}
[data-testid="stHorizontalBlock"] {{ gap:1.35rem !important; }}
[data-testid="stVerticalBlock"] {{ gap:1.15rem; }}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:.55rem; border-bottom:1px solid var(--ps-line); padding-bottom:.15rem; }}
[data-testid="stTabs"] button[role="tab"] {{ border-radius:12px 12px 0 0; padding:.75rem 1.1rem; font-weight:750; font-size:1rem; color:var(--ps-muted) !important; }}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{ color:var(--ps-accent) !important; background:var(--ps-accent-soft); border-bottom:3px solid var(--ps-accent); }}
[data-testid="stWidgetLabel"] p {{ color:var(--ps-text) !important; font-weight:700; font-size:1.02rem; }}
[data-testid="stRadio"] > div {{ gap:.6rem; }}
[data-testid="stRadio"] label {{ background:var(--ps-surface); border:1px solid var(--ps-line); padding:.52rem .72rem; border-radius:12px; }}
[data-testid="stRadio"] label p {{ color:var(--ps-text) !important; font-weight:650; }}
[data-testid="stRadio"] label:has(input:checked) {{ background:var(--ps-accent-soft); border-color:var(--ps-accent); }}
[data-testid="stRadio"] label:has(input:checked) p {{ color:var(--ps-accent) !important; }}
[data-testid="stRadio"] label:focus-within {{ outline:2px solid var(--ps-accent); outline-offset:2px; }}
[data-testid="stToggle"] button[role="switch"][aria-checked="true"] {{ background:var(--ps-accent) !important; border-color:var(--ps-accent) !important; }}
[data-testid="stToggle"] button[role="switch"] {{ border-color:var(--ps-line) !important; }}
[data-testid="stSelectbox"] > div > div {{ background:var(--ps-surface); border:1px solid var(--ps-line); border-radius:12px; }}
[data-testid="stSelectbox"] * {{ color:var(--ps-text) !important; }}

[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{ background:{C['surface']} !important; border:1px solid {C['line']} !important; }}
[role="option"] {{ background:{C['surface']} !important; color:{C['text']} !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"] {{ background:{C['accent_soft']} !important; color:{C['accent']} !important; }}
input, textarea {{ color:var(--ps-text) !important; }}
input::placeholder, textarea::placeholder {{ color:var(--ps-muted) !important; opacity:1 !important; }}

[data-testid="stFileUploader"] {{ background:transparent; }}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{ background:{C['surface2']} !important; border:1.5px dashed {C['line']} !important; border-radius:14px !important; padding:.8rem !important; }}
[data-testid="stFileUploader"] section *,
[data-testid="stFileUploaderDropzone"] * {{ color:{C['text']} !important; opacity:1 !important; }}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] p {{ color:{C['muted']} !important; opacity:1 !important; }}
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button {{ background:{C['accent']} !important; border:1px solid {C['accent']} !important; border-radius:9px !important; }}
[data-testid="stFileUploader"] button *,
[data-testid="stFileUploaderDropzone"] button * {{ color:#FFFFFF !important; font-weight:800 !important; }}
[data-testid="stMetric"] {{ background:var(--ps-surface); border:1px solid var(--ps-line); border-radius:17px; padding:.8rem .9rem; box-shadow:{C['card_shadow']}; }}
[data-testid="stMetricLabel"] {{ color:var(--ps-muted) !important; font-size:1rem; }}
[data-testid="stMetricValue"] {{ color:var(--ps-text) !important; font-family:'Manrope',sans-serif; font-weight:800; font-size:2.1rem; }}
[data-testid="stDataFrame"],[data-testid="stTable"] {{ border:1px solid var(--ps-line); border-radius:14px; overflow:hidden; font-size:.94rem; }}
[data-testid="stAlert"] {{ border-radius:14px; }}
.stButton > button,.stDownloadButton > button {{ border:1px solid var(--ps-accent); border-radius:11px; background:var(--ps-accent); color:#fff !important; font-weight:800; min-height:2.65rem; padding:.5rem .9rem; font-size:.95rem; transition:transform .15s ease,box-shadow .15s ease; }}
.stButton > button:hover,.stDownloadButton > button:hover {{ border-color:var(--ps-accent-hover); background:var(--ps-accent-hover); box-shadow:0 8px 22px rgba(232,117,36,.2); transform:translateY(-1px); color:#fff !important; }}
[data-testid="stExpander"] {{ border:1px solid var(--ps-line); border-radius:14px; background:var(--ps-surface); }}
[data-testid="stImage"] img {{ border-radius:14px; border:1px solid var(--ps-line); max-width:100%; height:auto; }}
[data-testid="stCaptionContainer"] p {{ color:var(--ps-muted) !important; font-size:.92rem !important; line-height:1.5; }}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li {{ color:var(--ps-text) !important; font-size:1.05rem; line-height:1.6; }}
.hero p.hero-description {{ color:#F7F1E7 !important; -webkit-text-fill-color:#F7F1E7 !important; font-size:1.02rem !important; line-height:1.6 !important; }}
.chart-heading {{
  display:flex;
  align-items:center;
  gap:.55rem;
  color:{C['text']} !important;
  font-family:'Manrope','DM Sans',sans-serif;
  font-size:1.2rem;
  line-height:1.35;
  font-weight:800;
  letter-spacing:-.02em;
  margin:1.25rem 0 .15rem;
  padding:.15rem 0 .35rem;
}}
.chart-heading:before {{
  content:"";
  display:block;
  width:4px;
  height:1.25rem;
  border-radius:6px;
  background:{C['accent']};
  flex:0 0 4px;
}}
.chart-note {{
  color:{C['muted']} !important;
  font-size:.92rem;
  line-height:1.55;
  margin:0 0 .35rem;
}}
[data-testid="stPlotlyChart"] {{ margin:.1rem 0 1.1rem; }}
hr {{ border-color:var(--ps-line); }}
a {{ color:var(--ps-accent) !important; }}
/* Fluid sizing for desktop, tablet and phone screens */
@media (min-width: 1500px) {{
  .block-container {{ max-width:1560px; padding-left:3rem; padding-right:3rem; }}
}}
@media (max-width: 1100px) {{
  .block-container {{ padding-left:1.5rem; padding-right:1.5rem; }}
  .hero {{ padding:1.7rem 1.8rem; }}
  [data-testid="stHorizontalBlock"] {{ gap:1rem !important; }}
}}
@media (max-width: 800px) {{
  .block-container {{ padding:1.1rem .9rem 2.2rem; }}
  .hero {{ padding:1.35rem; border-radius:19px; }}
  .hero-mark {{ width:44px; height:44px; flex-basis:44px; border-radius:13px; font-size:1.5rem; }}
  .hero h1 {{ font-size:clamp(1.9rem,6vw,2.5rem); }}
  .hero p, .hero .hero-description {{ font-size:1rem !important; line-height:1.5 !important; }}
  .hero-kicker {{ font-size:.68rem; letter-spacing:.12em; }}
  .hero:after {{ right:.15rem; top:-1.5rem; font-size:8rem; }}
  .pill {{ font-size:.82rem; padding:.35rem .7rem; }}
  [data-testid="stHorizontalBlock"] {{ gap:.7rem !important; }}
  [data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:.15rem; overflow-x:auto; }}
  [data-testid="stTabs"] button[role="tab"] {{ padding:.65rem .75rem; font-size:.9rem; white-space:nowrap; }}
  .panel {{ padding:1.15rem; border-radius:16px; }}
  .chart-heading {{ font-size:1.05rem; }}
  [data-testid="stMetricValue"] {{ font-size:1.8rem; }}
  .stButton > button, .stDownloadButton > button {{ min-height:2.5rem; padding:.45rem .7rem; }}
}}
@media (max-width: 520px) {{
  html, body, [class*="css"] {{ font-size:15px; }}
  .block-container {{ padding:.8rem .65rem 1.8rem; }}
  .hero {{ padding:1.05rem; margin-bottom:1rem; }}
  .hero-head {{ gap:.65rem; }}
  .hero-mark {{ width:38px; height:38px; flex-basis:38px; font-size:1.3rem; }}
  .hero h1 {{ font-size:1.85rem; }}
  .hero-kicker {{ font-size:.58rem; letter-spacing:.09em; }}
  .hero-pills {{ gap:.4rem; margin-top:.85rem; }}
  .pill {{ font-size:.74rem; padding:.3rem .55rem; }}
  .section-intro {{ font-size:.95rem; line-height:1.5; }}
  .panel {{ padding:.9rem; }}
  [data-testid="stTabs"] button[role="tab"] {{ padding:.55rem .55rem; font-size:.82rem; }}
  [data-testid="stWidgetLabel"] p {{ font-size:.92rem; }}
  [data-testid="stCaptionContainer"] p {{ font-size:.85rem !important; }}
  [data-testid="stHorizontalBlock"] {{ gap:.5rem !important; flex-wrap:wrap !important; }}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {{ flex:1 1 calc(50% - .5rem) !important; min-width:calc(50% - .5rem) !important; }}
  .chart-heading {{ font-size:1rem; }}
  .takeaway {{ padding:1rem; font-size:.95rem; }}
}}

</style>
""", unsafe_allow_html=True)


def kpi(value, label):
    return f'<div class="panel" style="text-align:center;min-height:140px;display:flex;flex-direction:column;justify-content:center"><div style="font-family:Manrope,sans-serif;font-size:2.25rem;font-weight:800;color:{C["accent"]};line-height:1.15">{value}</div><div style="color:{C["muted"]};font-size:1rem;text-transform:uppercase;letter-spacing:.08em;font-weight:800;margin-top:.55rem">{label}</div></div>'


def parse_spaces(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = []
    for node in root.iter():
        if "occupied" not in node.attrib:
            continue
        kids = {child.tag.lower(): child for child in node}
        if "contour" not in kids:
            continue
        raw = node.attrib["occupied"].strip().lower()
        label = 1 if raw in ("1", "true", "yes", "occupied") else 0 if raw in ("0", "false", "no", "vacant", "not occupied") else None
        points = [(float(point.attrib["x"]), float(point.attrib["y"])) for point in kids["contour"].iter() if "x" in point.attrib and "y" in point.attrib]
        if len(points) >= 3:
            out.append((points, label))
    return out


def crop_polygon(img, points):
    height, width = img.shape[:2]
    points = [(int(round(x)), int(round(y))) for x, y in points]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x1, x2 = max(0, min(xs)), min(width, max(xs))
    y1, y2 = max(0, min(ys)), min(height, max(ys))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = img[y1:y2, x1:x2]
    mask = np.zeros(crop.shape[:2], np.uint8)
    local_points = np.array([(x - x1, y - y1) for x, y in points], np.int32)
    cv2.fillPoly(mask, [local_points], 255)
    crop = cv2.resize(cv2.bitwise_and(crop, crop, mask=mask), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", crop)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR) if ok else crop


def to_batch(crops):
    images = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops]).astype(np.float32) / 255.0
    return np.ascontiguousarray(((images - MEAN) / STD).transpose(0, 3, 1, 2))


@st.cache_resource
def load_onnx_session(path):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@st.cache_resource
def load_hog_model(path):
    return joblib.load(path)


def predict_onnx_scores(session, crops):
    input_name = session.get_inputs()[0].name
    outputs = []

    for crop in crops:
        input_batch = to_batch([crop])

        logits = session.run(
            None,
            {input_name: input_batch}
        )[0]

        logits = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(logits)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)

        outputs.append(probabilities[0, 1])

    return np.asarray(outputs, dtype=np.float32)

def predict_hog_scores(classifier, crops):
    
    from skimage.feature import hog
    features = []
    for crop in crops:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        features.append(hog(rgb, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), channel_axis=2))
    matrix = np.asarray(features, dtype=np.float32)
    decision = classifier.decision_function(matrix)
    
    return 1.0 / (1.0 + np.exp(-np.clip(decision, -30, 30)))


def draw_overlay(img, kept, scores, show_mistakes):
    fill = img.copy()
    predictions = scores >= THRESHOLD
    for (points, _), occupied in zip(kept, predictions):
        cv2.fillPoly(fill, [np.array(points, np.int32)], OCCUPIED if occupied else VACANT)
    output = cv2.addWeighted(fill, 0.30, img, 0.70, 0)
    for (points, label), occupied in zip(kept, predictions):
        polygon = np.array(points, np.int32)
        cv2.polylines(output, [polygon], True, OCCUPIED if occupied else VACANT, 2)
        if show_mistakes and label is not None and label != int(occupied):
            cv2.polylines(output, [polygon], True, MISMATCH, 4)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def style_figure(fig, height=390):
    
    
    fig.update_layout(
        template=C["plot_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=C["plot_text"], size=15),
        title=None,
        height=height,
        margin=dict(l=34, r=24, t=18, b=92),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="left",
            x=0,
            font=dict(family="DM Sans, sans-serif", size=14, color=C["plot_text"]),
            tracegroupgap=10,
            itemwidth=65,
        ),
        hoverlabel=dict(
            bgcolor=C["surface"],
            bordercolor=C["line"],
            font=dict(family="DM Sans, sans-serif", size=14, color=C["text"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        color=C["muted"],
        tickfont=dict(size=14, color=C["muted"]),
        title_font=dict(size=14, color=C["muted"]),
    )
    fig.update_yaxes(
        gridcolor=C["grid"],
        zeroline=False,
        color=C["muted"],
        tickfont=dict(size=14, color=C["muted"]),
        title_font=dict(size=14, color=C["muted"]),
    )
    return fig





st.markdown("""
<div class="hero">
  <div class="hero-head">
    <div class="hero-mark">P</div>
    <div>
      <div class="hero-kicker">Smart parking intelligence · Machine learning</div>
      <h1>ParkSense</h1>
    </div>
  </div>
  <p class="hero-description">See which parking spaces are free from a single image. Three machine-learning models, tested on two datasets.</p>
  <div class="hero-pills">
    <span class="pill">PKLot · 693,755 labelled crops</span>
    <span class="pill">Open-Space · 5,236 external test spaces</span>
    <span class="pill">3 models</span>
  </div>
</div>
""", unsafe_allow_html=True)


st.markdown("""<style>
.stButton > button[kind="secondary"] { background: var(--ps-surface); color: var(--ps-text) !important; border: 1px solid var(--ps-line); box-shadow: none; }
.stButton > button[kind="secondary"]:hover { border-color: var(--ps-accent); background: var(--ps-accent-soft); color: var(--ps-text) !important; }
.takeaway { background: var(--ps-accent-soft); border: 1px solid var(--ps-accent); border-radius: 20px; padding: 1.6rem 2rem; font-size: 1.25rem; line-height: 1.7; }
.takeaway b { color: var(--ps-accent); }
.step-title { font-size: .95rem; letter-spacing: .12em; font-weight: 800; color: var(--ps-accent); }
.step-text { font-size: 1.3rem; font-weight: 700; margin-top: .6rem; line-height: 1.35; }
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def thumbnail(path):
    img = cv2.imread(path)
    scale = 520 / img.shape[1]
    return cv2.cvtColor(cv2.resize(img, (520, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def sample_label(path):
    parts = Path(path).stem.split("_")
    if parts[0] == "OpenSpace":
        return f"Open-Space · test {parts[-1].lstrip('0')}"
    return f"PKLot · {parts[0]} · {parts[1]}" if len(parts) > 1 else Path(path).stem


def pick_sample(path):
    st.session_state["sample_choice"] = path

tab_demo, tab_results, tab_about = st.tabs(["◉  Live demo", "▥  Results", "ⓘ  About"])




with tab_demo:
    st.markdown("## Try it on a parking lot")
    st.markdown('<div class="section-intro">Pick an image below. The app marks every space as occupied (red) or vacant (green).</div>', unsafe_allow_html=True)
    source = st.radio(
        "Image source",
        ["Sample parking lots", "Upload image · saved layout", "Advanced · image + XML"],
        horizontal=True,
        label_visibility="collapsed",
    )

    image_bytes = xml_bytes = None
    layout_spaces = None
    layout_size = None

    if source == "Sample parking lots":
        samples = sorted((p for p in glob.glob("samples/*.jpg") if not Path(p).name.startswith("UFPR04_")), key=lambda p: (Path(p).name.startswith("OpenSpace"), p))
        if not samples:
            st.info("No demo samples found. Add image + XML pairs to the samples/ folder.")
        else:
            if st.session_state.get("sample_choice") not in samples:
                st.session_state["sample_choice"] = samples[0]
            for start in range(0, len(samples), 4):
                for col, path in zip(st.columns(4), samples[start:start + 4]):
                    with col:
                        st.image(thumbnail(path), width="stretch")
                        chosen = st.session_state["sample_choice"] == path
                        st.button(("✓ " if chosen else "") + sample_label(path), key=f"pick_{path}", width="stretch",
                                  type="primary" if chosen else "secondary", on_click=pick_sample, args=(path,))
            selected_sample = st.session_state["sample_choice"]
            sample_xml = Path(selected_sample).with_suffix(".xml")
            if not sample_xml.exists():
                st.error(f"Matching XML was not found for {Path(selected_sample).name}.")
            else:
                image_bytes = Path(selected_sample).read_bytes()
                xml_bytes = sample_xml.read_bytes()

    elif source == "Upload image · saved layout":
        if not LAYOUTS:
            st.warning("No supported saved camera layouts found. Check layouts/layouts.json.")
        else:
            selected_lot = st.selectbox("Select the camera / parking lot", list(LAYOUTS.keys()))
            st.caption("Supported fixed-camera layouts: PUCPR and UFPR05. Use an image from the same camera and framing for the outlines to align.")
            uploaded_image = st.file_uploader("Upload parking-lot image", type=["jpg", "jpeg", "png"], key="saved_layout_image")
            if uploaded_image is not None:
                image_bytes = uploaded_image.getvalue()
                layout_size = tuple(LAYOUTS[selected_lot]["size"])
                layout_spaces = [(polygon, None) for polygon in LAYOUTS[selected_lot]["spaces"]]

    else:
        st.caption("Upload an image and its matching XML annotation. The XML supplies the parking-space geometry and reference labels for evaluation.")
        image_col, xml_col = st.columns(2)
        with image_col:
            uploaded_image = st.file_uploader("Parking-lot image", type=["jpg", "jpeg", "png"], key="advanced_image")
        with xml_col:
            uploaded_xml = st.file_uploader("Matching XML annotation", type=["xml"], key="advanced_xml")
        if uploaded_image is not None and uploaded_xml is not None:
            image_bytes = uploaded_image.getvalue()
            xml_bytes = uploaded_xml.getvalue()

    has_layout = layout_spaces is not None
    ready = image_bytes is not None and (xml_bytes is not None or has_layout)
    if ready:
        model_path = MODELS[model_name]
        if not Path(model_path).exists():
            st.error(f"Model file not found: {model_path}. Check the models/ folder.")
            st.stop()

        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("The uploaded image could not be read. Please try a JPG or PNG image.")
            st.stop()

        if has_layout:
            if image.shape[1::-1] != layout_size:
                st.warning(f"Image size is {image.shape[1]}×{image.shape[0]}, while the saved layout is {layout_size[0]}×{layout_size[1]}. Resizing may affect alignment if the camera framing is different.")
                image = cv2.resize(image, layout_size)
            spaces = layout_spaces
        else:
            try:
                spaces = parse_spaces(xml_bytes)
            except (ET.ParseError, ValueError, KeyError) as error:
                st.error(f"Could not parse the XML annotation: {error}")
                st.stop()

        crops, kept = [], []
        for points, label in spaces:
            crop = crop_polygon(image, points)
            if crop is not None:
                crops.append(crop)
                kept.append((points, label))

        if not crops:
            st.error("No valid parking-space crops were produced. Check the camera layout or matching XML file.")
            st.stop()

        try:
            if model_name == "HOG + Linear SVM":
                scores = predict_hog_scores(load_hog_model(model_path), crops)
                score_label = "SVM score (sigmoid display; not calibrated probability)"
            else:
                scores = predict_onnx_scores(load_onnx_session(model_path), crops)
                score_label = "P(occupied)"
        except ModuleNotFoundError as error:
            if error.name == "skimage":
                st.error("HOG requires scikit-image. Install it with: python -m pip install scikit-image")
            else:
                st.error(f"A required package is missing: {error}")
            st.stop()
        except Exception as error:
            st.error(f"The selected model could not complete prediction: {error}")
            st.stop()

        predicted_occupied = scores >= THRESHOLD
        total_spaces = len(scores)
        occupied_count = int(predicted_occupied.sum())
        available_count = total_spaces - occupied_count
        occupancy_percent = 100.0 * occupied_count / total_spaces

        st.markdown("---")
        st.markdown("#### Occupancy overview")
        metric_cols = st.columns(3)
        metric_cols[0].metric("Total marked spaces", f"{total_spaces:,}")
        metric_cols[1].metric("Occupied", f"{occupied_count:,}")
        metric_cols[2].metric("Available", f"{available_count:,}")

        image_col, summary_col = st.columns([2.15, 1], gap="large")
        with image_col:
            overlay = draw_overlay(image, kept, scores, show_mistakes and xml_bytes is not None)
            st.image(
                overlay,
                caption="Red = occupied  ·  Green = vacant  ·  Yellow outline = prediction differs from XML label",
                width="stretch",
            )
        with summary_col:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=occupancy_percent,
                number={"suffix": "%", "font": {"color": C["plot_text"], "size": 42}},
                title={"text": "Parking occupancy rate", "font": {"color": C["plot_text"], "size": 17}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": C["muted"], "tickfont": {"color": C["muted"]}},
                    "bar": {"color": C["accent"]},
                    "bgcolor": C["surface2"],
                    "bordercolor": C["line"],
                    "steps": [{"range": [0, 100], "color": C["surface2"]}],
                },
            ))
            gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": C["plot_text"]}, height=260, margin=dict(l=18, r=18, t=55, b=18))
            st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

            labels = np.array([label if label is not None else -1 for _, label in kept])
            has_ground_truth = labels >= 0
            if has_ground_truth.any():
                incorrect = int((labels[has_ground_truth] != predicted_occupied[has_ground_truth].astype(int)).sum())
                agreement = 1 - incorrect / int(has_ground_truth.sum())
                st.metric("Agreement with XML labels", f"{agreement:.1%}", f"{incorrect} of {int(has_ground_truth.sum())} spaces differ", delta_color="off")
            else:
                st.info("No ground-truth XML labels were supplied in this upload mode. Predictions are shown without an agreement score.")

        if model_name == "HOG + Linear SVM":
            st.caption("HOG+SVM uses the SVM decision boundary at 0. Its sigmoid display score is not a calibrated probability.")
        else:
            st.caption("Classification threshold: 0.50. A score at or above 0.50 is labelled occupied.")

        details = pd.DataFrame({
            "Parking space": range(1, total_spaces + 1),
            "Prediction": np.where(predicted_occupied, "Occupied", "Vacant"),
            score_label: scores.round(4),
            "XML ground truth": ["" if label is None else ("Occupied" if label else "Vacant") for _, label in kept],
        })
        if has_ground_truth.any():
            details["Correct"] = [
                "" if label is None else ("Yes" if int(label) == int(pred) else "No")
                for (_, label), pred in zip(kept, predicted_occupied)
            ]

        with st.expander("View per-space predictions", expanded=False):
            st.dataframe(details, width="stretch", hide_index=True)
            csv_bytes = details.to_csv(index=False).encode("utf-8")
            st.download_button("Download prediction report (CSV)", csv_bytes, "parksense_prediction_report.csv", "text/csv")

        ok, png_bytes = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button("Download annotated parking image", png_bytes.tobytes(), "parksense_annotated_result.png", "image/png")




MODEL_NAMES = ["HOG + SVM", "Small CNN", "ResNet18"]
PKLOT_ACC = [98.81, 99.87, 99.85]
EXTERNAL = pd.DataFrame([
    {"Model": "ResNet18", "Accuracy": 89.46, "F1": 92.57, "Occupied recall": 89.21, "Vacant recall": 90.14, "TN": 1244, "FP": 136, "FN": 416, "TP": 3440},
    {"Model": "Small CNN", "Accuracy": 86.13, "F1": 90.19, "Occupied recall": 86.57, "Vacant recall": 84.93, "TN": 1172, "FP": 208, "FN": 518, "TP": 3338},
    {"Model": "HOG + SVM", "Accuracy": 80.31, "F1": 87.35, "Occupied recall": 92.30, "Vacant recall": 46.81, "TN": 646, "FP": 734, "FN": 297, "TP": 3559},
])
OPEN_ACC = [80.31, 86.13, 89.46]

with tab_results:
    st.markdown("## How well does it work?")
    st.markdown('<div class="section-intro">Two tests: the same cameras on new days, and a completely different dataset.</div>', unsafe_allow_html=True)

    k1, k2 = st.columns(2)
    k1.markdown(kpi("99.85%", "ResNet18 · PKLot test, new days"), unsafe_allow_html=True)
    k2.markdown(kpi("89.46%", "ResNet18 · Open-Space test"), unsafe_allow_html=True)

    st.markdown('<div class="chart-heading">Accuracy of each model on both tests</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_bar(name="PKLot test (same cameras)", x=MODEL_NAMES, y=PKLOT_ACC, marker_color=C["chart_blue"],
                text=[f"{v:.1f}%" for v in PKLOT_ACC], textposition="outside", textfont=dict(size=17))
    fig.add_bar(name="Open-Space (different dataset)", x=MODEL_NAMES, y=OPEN_ACC, marker_color=C["accent"],
                text=[f"{v:.1f}%" for v in OPEN_ACC], textposition="outside", textfont=dict(size=17))
    fig.update_layout(barmode="group", bargap=0.3, yaxis=dict(range=[0, 112], tickvals=[0, 25, 50, 75, 100], ticksuffix="%"))
    style_figure(fig, 430)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown(
        '<div class="takeaway"><b>What this shows</b><br>'
        '• On new days at the <b>same cameras</b>, all models score about <b>99%</b>.<br>'
        '• On a <b>different dataset</b>, accuracy drops to <b>80–89%</b>. This is the realistic number.<br>'
        '• <b>ResNet18</b> holds up best. HOG + SVM leans towards “occupied”.</div>', unsafe_allow_html=True)

    with st.expander("More detail (optional)"):
        st.markdown("**Open-Space test: 69 images, 5,236 spaces, evaluated without retraining**")
        external_display = EXTERNAL[["Model", "Accuracy", "F1", "Occupied recall", "Vacant recall"]].copy()
        percent_columns = ["Accuracy", "F1", "Occupied recall", "Vacant recall"]
        external_display[percent_columns] = external_display[percent_columns] * 100
        st.dataframe(external_display, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f%%") for c in percent_columns})
        st.dataframe(EXTERNAL[["Model", "TN", "FP", "FN", "TP"]], width="stretch", hide_index=True)
        st.caption("TN = vacant correct · FP = vacant marked occupied · FN = occupied missed · TP = occupied correct. "
                   "Always answering “occupied” would score 73.64% on this test, so HOG + SVM (80.31%) is only slightly better than that. "
                   "These are the stored Colab evaluation figures. Re-running with the app crop/JPEG pipeline can shift results slightly: the earlier app re-run gave 86.08% (CNN), 89.82% (ResNet18) and 82.47% (HOG). HOG is more sensitive to small crop/JPEG differences.")
        st.markdown("**PKLot split (by acquisition day, never mixed):** 500,721 training · 112,405 validation · 80,629 test crops. Scores above use a 20,000-crop test sample.")




with tab_about:
    st.markdown("## How ParkSense works")
    st.markdown('<div class="section-intro">From a parking-lot photo to a free-space count, in four steps.</div>', unsafe_allow_html=True)
    steps = [("01 · INPUT", "Parking image and the outlines of its spaces"), ("02 · CROP", "Cut out each space, 96 × 96 pixels"),
             ("03 · PREDICT", "A model says occupied or vacant"), ("04 · SHOW", "Coloured map and free-space count")]
    for col, (title, text) in zip(st.columns(4), steps):
        col.markdown(f'<div class="panel" style="min-height:170px"><div class="step-title">{title}</div><div class="step-text">{text}</div></div>', unsafe_allow_html=True)

    st.markdown("## The data")
    d1, d2 = st.columns(2)
    d1.markdown(f'<div class="panel" style="min-height:190px"><div class="step-title">PKLOT · TRAINING AND TESTING</div><div style="font-size:2.2rem;font-weight:800;margin:.4rem 0">693,755</div><div style="color:{C["muted"]};font-size:1.15rem">labelled parking spaces from 3 cameras in sun, cloud and rain</div></div>', unsafe_allow_html=True)
    d2.markdown(f'<div class="panel" style="min-height:190px"><div class="step-title">OPEN-SPACE · EXTRA TEST ONLY</div><div style="font-size:2.2rem;font-weight:800;margin:.4rem 0">5,236</div><div style="color:{C["muted"]};font-size:1.15rem">spaces in 69 images from a different dataset, never used for training</div></div>', unsafe_allow_html=True)

    st.markdown("## Good to know")
    st.markdown("""
- The app needs the **outlines of the parking spaces**. It does not find spaces by itself.
- It works on **still images**, not live video.
- Accuracy on a new dataset (**80–89%**) is lower than on PKLot (**about 99%**).
""")
    with st.expander("Models and dataset citation"):
        st.markdown("""
- **HOG + SVM**: hand-made image features with a linear classifier. **Small CNN**: a compact neural network trained from scratch. **ResNet18**: a deeper network pre-trained on ImageNet.
- **PKLot:** Almeida et al. (2015), *Expert Systems with Applications*, 42(11), 4937–4949. CC BY 4.0. [Official page](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)
""")

st.markdown(f'<div style="margin-top:2.5rem;padding:1.2rem 0;border-top:1px solid {C["line"]};color:{C["muted"]};font-size:.95rem">ParkSense · AIC354 Machine Learning Fundamentals · COMSATS Lahore</div>', unsafe_allow_html=True)
