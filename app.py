import html
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="E-Commerce Customer Churn Prediction", layout="wide")

# ==========================================
# DESIGN SYSTEM TOKENS & MATPLOTLIB THEME
# ==========================================
COLOR_INK = "#1c1917"
COLOR_MUTED = "#78716c"
COLOR_BORDER = "#e8e6e5"
COLOR_DASHED = "#d6d3d1"
COLOR_CYAN = "#3ba6f1"
COLOR_IRIS = "#c094e4"
COLOR_PERIWINKLE = "#7089ba"
CHURN_PALETTE = {0: "#7295C2", 1: "#0F2942"}
CORR_CMAP = LinearSegmentedColormap.from_list(
    "editorial_div",
    [(0.0, "#B8A48E"), (0.25, "#D6C7B2"), (0.5, "#FAF8F5"), (0.75, "#7295C2"), (1.0, "#0F2942")],
)
CM_CMAP = LinearSegmentedColormap.from_list(
    "editorial_seq",
    ["#FAF8F5", "#E2ECF8", "#7295C2", "#0F2942"],
)
FI_CMAP = LinearSegmentedColormap.from_list(
    "editorial_fi",
    ["#0F2942", "#7295C2", "#C6D8EC"],
)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": COLOR_DASHED,
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": 500,
    "axes.titlecolor": COLOR_INK,
    "axes.titlepad": 12,
    "axes.labelsize": 10,
    "axes.labelcolor": COLOR_MUTED,
    "axes.labelpad": 8,
    "xtick.color": COLOR_MUTED,
    "ytick.color": COLOR_MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": COLOR_BORDER,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": COLOR_BORDER,
    "legend.fontsize": 9,
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "sans-serif"],
})

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: #F7F5F0;
    --bg-sidebar: rgba(250, 248, 244, 0.92);
    --bg-card: rgba(255, 255, 255, 0.82);
    --border-hairline: rgba(255, 255, 255, 0.7);
    --border-dashed: rgba(15, 23, 42, 0.16);
    --text-primary: #0F172A;
    --text-secondary: #1E293B;
    --accent-cyan: #38BDF8;
    --accent-cyan-edge: #3398e1;
    --accent-sky-wash: #c1e1f7;
    --accent-iris: #c094e4;
    --accent-periwinkle: #7089ba;
    --wash-mint: #daf7ee;
    --wash-blush: #fce0ee;
    --wash-meringue: #ffe9cf;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #1E293B;
}

.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #1E293B;
    background-color: #F7F5F0 !important;
    background-image:
        radial-gradient(circle at 12% 35%, rgba(114, 149, 194, 0.42) 0%, rgba(164, 190, 222, 0.22) 38%, rgba(247, 245, 240, 0) 70%),
        radial-gradient(circle at 88% 15%, rgba(196, 214, 236, 0.38) 0%, rgba(247, 245, 240, 0) 55%),
        radial-gradient(circle at 80% 85%, rgba(132, 164, 206, 0.28) 0%, rgba(247, 245, 240, 0) 60%) !important;
    background-attachment: fixed !important;
}

/* Subtle Film Grain Texture Overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.03;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: transparent !important;
}

[data-testid="stMain"] .stMarkdown p,
[data-testid="stMain"] .stMarkdown li,
[data-testid="stMain"] label {
    color: #1E293B;
}

div[data-testid="stFormSubmitButton"] button *,
div.stButton > button * {
    color: #FFFFFF !important;
}

/* Transparent Header Bar */
header[data-testid="stHeader"] {
    position: sticky !important;
    top: 0 !important;
    background: transparent !important;
    background-color: transparent !important;
    border-bottom: none !important;
    box-shadow: none !important;
    z-index: 999990 !important;
    pointer-events: none;
}

header[data-testid="stHeader"] button {
    pointer-events: auto;
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span,
button[data-testid="stExpandSidebarButton"],
button[data-testid="stExpandSidebarButton"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}

.block-container {
    padding-top: 6rem !important;
    padding-bottom: 4.5rem !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Inter', sans-serif !important;
    color: #0F172A !important;
    letter-spacing: -0.025em !important;
}

[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
    margin-top: 2.5rem !important;
    margin-bottom: 1rem !important;
    text-align: center !important;
    line-height: 1.25 !important;
}

/* Hero Banner */
.hero-wrapper {
    text-align: center;
    margin-bottom: 1.5rem;
}

.eyebrow-chip {
    display: inline-block;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-secondary);
    background: var(--bg-card);
    border: 1px dashed var(--border-dashed);
    border-radius: 9999px;
    padding: 4px 12px;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 2.35rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    line-height: 1.18;
    color: #0F172A;
    margin: 0 auto 0.65rem auto;
    text-align: center;
}

.hero-highlight {
    color: #1E3A8A;
    background-color: transparent;
}

.hero-subtitle {
    font-size: 1.02rem;
    color: var(--text-secondary);
    line-height: 1.6;
    margin: 0 auto 1.2rem auto !important;
    max-width: 680px;
    text-align: center !important;
}

/* Liquid Glass Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(248, 246, 242, 0.68) !important;
    backdrop-filter: blur(22px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(160%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.85) !important;
    box-shadow: 8px 0 32px rgba(15, 23, 42, 0.06) !important;
}

section[data-testid="stSidebar"] > div:first-child {
    background: transparent !important;
}

section[data-testid="stSidebar"] button[data-testid="stCollapseSidebarButton"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"],
section[data-testid="stSidebar"] button[kind="header"],
section[data-testid="stSidebar"] button[aria-label="Collapse sidebar"],
section[data-testid="stSidebar"] button svg,
section[data-testid="stSidebar"] button span {
    color: #0F2942 !important;
    fill: #0F2942 !important;
    opacity: 1 !important;
}

.sidebar-eyebrow {
    display: inline-block;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #334155;
    background: rgba(255, 255, 255, 0.65);
    border: 1px dashed rgba(15, 41, 66, 0.18);
    border-radius: 999px;
    padding: 4px 12px;
    margin-bottom: 10px;
}

.sidebar-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.25;
    color: #0F2942;
    margin: 0 0 16px 0;
}

section[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.82) !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
    padding: 16px 20px !important;
}

.sidebar-info-box {
    background: rgba(226, 236, 248, 0.65);
    border: 1px solid rgba(114, 149, 194, 0.28);
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.5;
    color: #0F2942;
    font-weight: 500;
}

/* Inline code tags */
code {
    background-color: rgba(255, 255, 255, 0.72) !important;
    color: #0F172A !important;
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 4px;
    padding: 1px 5px;
}

/* Metric Cards (Glassmorphism) */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.7) !important;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    font-size: 0.74rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #334155 !important;
    opacity: 1 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    font-family: 'Inter', sans-serif !important;
    font-size: 1.65rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: #0F172A !important;
}

/* Centered Floating Liquid Glass Navigation Pill (supports both React Aria [role="tab"] and BaseWeb) */
.stTabs [role="tablist"],
.stTabs [data-baseweb="tab-list"] {
    position: fixed !important;
    top: 16px !important;
    left: 50% !important;
    right: auto !important;
    transform: translateX(-50%) !important;
    z-index: 999995 !important;
    width: fit-content !important;
    max-width: 92vw !important;
    height: auto !important;
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    padding: 6px !important;
    margin: 0 !important;
    border-radius: 999px !important;
    background: rgba(255, 255, 255, 0.45) !important;
    backdrop-filter: blur(20px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.75) !important;
    box-shadow: 0 8px 32px rgba(15, 23, 42, 0.08), inset 0 1px 1px rgba(255, 255, 255, 0.85) !important;
    border-bottom: none !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    scrollbar-width: none;
}

.stTabs [role="tablist"]::-webkit-scrollbar,
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
    display: none;
}

/* Re-center floating glass pill within main canvas when desktop sidebar is expanded */
@media (min-width: 1024px) {
    .stApp:not(:has(button[aria-label="Expand sidebar"])) .stTabs [role="tablist"],
    .stApp:not(:has(button[aria-label="Expand sidebar"])) .stTabs [data-baseweb="tab-list"],
    .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .stTabs [role="tablist"],
    .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .stTabs [data-baseweb="tab-list"] {
        left: calc(50% + 150px) !important;
        max-width: calc(100vw - 340px) !important;
    }
}

.stTabs [role="tab"],
.stTabs [data-testid="stTab"],
.stTabs [data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 10px 20px !important;
    height: auto !important;
    background: transparent !important;
    border: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    color: #1E293B !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
    cursor: pointer;
    transition: all 0.25s ease !important;
}

.stTabs [role="tab"] *,
.stTabs [data-testid="stTab"] *,
.stTabs [data-baseweb="tab"] * {
    font-size: 15px !important;
    font-weight: inherit !important;
    color: inherit !important;
    margin: 0 !important;
}

.stTabs [role="tab"]:hover,
.stTabs [data-testid="stTab"]:hover,
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.35) !important;
    color: #0F172A !important;
}

.stTabs [role="tab"][aria-selected="true"],
.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: rgba(255, 255, 255, 0.85) !important;
    color: #0F172A !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.07) !important;
}

.stTabs [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-highlight"],
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"],
.stTabs .react-aria-SelectionIndicator {
    display: none !important;
    height: 0 !important;
    background: transparent !important;
}

.stTabs [data-baseweb="tab-list"],
.stTabs [role="tablist"] {
    border-bottom: none !important;
    box-shadow: 0 8px 32px rgba(15, 23, 42, 0.08), inset 0 1px 1px rgba(255, 255, 255, 0.85) !important;
}

.stTabs [data-baseweb="tab-list"]::after,
.stTabs [data-baseweb="tab-list"]::before,
.stTabs [role="tablist"]::after,
.stTabs [role="tablist"]::before {
    display: none !important;
    content: none !important;
}

/* Dashed Blueprint Dividers */
hr {
    border: none !important;
    border-top: 1px dashed var(--border-dashed) !important;
    margin: 3.25rem 0 2.25rem 0 !important;
}

/* Pill Buttons */
div[data-testid="stFormSubmitButton"] button,
div.stButton > button {
    background-color: #0F2942 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    letter-spacing: -0.01em;
    box-shadow: 0 6px 20px rgba(15, 41, 66, 0.18) !important;
    transition: all 0.2s ease !important;
}

div[data-testid="stFormSubmitButton"] button:hover,
div.stButton > button:hover {
    background-color: #1E3A8A !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(30, 58, 138, 0.24) !important;
}

/* Form Container (iOS Liquid Glass) */
div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.48) !important;
    backdrop-filter: blur(22px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.8) !important;
    border-radius: 24px !important;
    padding: 36px 40px !important;
    box-shadow: 0 10px 36px rgba(15, 23, 42, 0.06), inset 0 1px 1px rgba(255, 255, 255, 0.85) !important;
}

div[data-testid="stForm"] div[data-testid="stNumberInput"],
div[data-testid="stForm"] div[data-testid="stSelectbox"],
div[data-testid="stForm"] div[data-testid="stSlider"] {
    margin-bottom: 16px !important;
}

div[data-testid="stForm"] [data-testid="stWidgetLabel"] {
    margin-bottom: 6px !important;
}

div[data-testid="stForm"] [data-testid="stWidgetLabel"] p {
    font-size: 14.5px !important;
    letter-spacing: 0.01em !important;
}

div[data-testid="stFormSubmitButton"] {
    margin-top: 20px !important;
}

/* Callout / Info / Warning / Success / Error Boxes (Frosted Glass) */
div[data-testid="stAlert"] {
    background: rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    border-left: 1px solid rgba(255, 255, 255, 0.9) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.5rem !important;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.05) !important;
    color: #0F172A !important;
}

div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] div[role="alert"],
div[data-testid="stAlert"] div[data-testid="stAlertContainer"],
div[data-testid="stAlert"] div[data-baseweb="notification"] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #0F172A !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] li,
div[data-testid="stAlert"] strong,
div[data-testid="stAlert"] span {
    color: #1E293B !important;
}

div[data-testid="stAlert"] code {
    background: rgba(226, 236, 248, 0.85) !important;
    color: #0F2942 !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    border: none !important;
}

/* Light-Theme Liquid Glass Form Controls & Captions Contrast */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #0F172A !important;
    opacity: 1 !important;
}

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] * {
    color: #0F2942 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    opacity: 1 !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="base-input"],
div[data-testid="stNumberInput"] > div > div,
div[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
div[data-testid="stSelectbox"] div[role="group"] {
    background-color: rgba(255, 255, 255, 0.68) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    color: #0F172A !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

[data-baseweb="select"] > div:hover,
[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"]:hover,
[data-baseweb="input"]:focus-within,
div[data-testid="stNumberInput"] > div > div:hover,
div[data-testid="stNumberInput"] > div > div:focus-within,
div[data-testid="stSelectbox"] div[role="group"]:hover,
div[data-testid="stSelectbox"] div[role="group"]:focus-within {
    border-color: #7295C2 !important;
    box-shadow: 0 0 0 3px rgba(114, 149, 194, 0.16) !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input,
[data-baseweb="input"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] input[role="combobox"],
div[data-testid="stSelectbox"] div[role="group"] * {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    background-color: transparent !important;
}

[data-baseweb="select"] svg,
div[data-testid="stNumberInput"] button,
div[data-testid="stNumberInput"] button svg,
div[data-testid="stSelectbox"] button,
div[data-testid="stSelectbox"] button svg {
    color: #0F2942 !important;
    fill: #0F2942 !important;
    background-color: transparent !important;
}

ul[data-baseweb="menu"],
div[data-baseweb="popover"] > div,
div[role="listbox"],
.react-aria-Popover {
    background-color: rgba(255, 255, 255, 0.97) !important;
    color: #0F172A !important;
    border: 1px solid rgba(114, 149, 194, 0.3) !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.1) !important;
}

ul[data-baseweb="menu"] li,
div[role="listbox"] [role="option"] {
    color: #0F172A !important;
    background-color: transparent !important;
}

ul[data-baseweb="menu"] li:hover,
div[role="listbox"] [role="option"]:hover,
div[role="listbox"] [role="option"][data-focused="true"] {
    background-color: rgba(226, 236, 248, 0.78) !important;
    color: #0F2942 !important;
}

div[data-testid="stSlider"],
div[data-testid="stSlider"] > div {
    background: transparent !important;
}

/* Slider Active 4px Track Line (BaseWeb & React Aria) */
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
    background: #1E3A8A !important;
}

div[data-testid="stSlider"] div[role="group"] > div[data-rac] > div:not([data-rac]) {
    filter: hue-rotate(220deg) saturate(0.85) brightness(0.72);
}

/* Slider Thumb (BaseWeb & React Aria) */
div[data-testid="stSlider"] div[role="slider"],
div[data-testid="stSlider"] .react-aria-SliderThumb,
div[data-testid="stSlider"] div[role="group"] > div[data-rac] > div[data-rac] {
    background-color: #1E3A8A !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 2px 8px rgba(15, 41, 66, 0.28) !important;
}

/* Slider Value & Tick Labels */
div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"],
div[data-testid="stSlider"] [data-testid="stThumbValue"],
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"],
div[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
div[data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
    color: #0F2942 !important;
    font-weight: 600 !important;
}

/* Plot Cards (Glassmorphism) */
div[data-testid="stImage"],
div[data-testid="stPyplotChart"] {
    background: rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.7) !important;
    border-radius: 14px;
    padding: 12px;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
}

/* Custom Glassmorphism Styled Table */
.table-card {
    width: 100%;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 16px;
    box-shadow: 0 8px 30px rgba(15, 23, 42, 0.05);
    overflow: auto;
    margin-bottom: 1.25rem;
    scrollbar-width: thin;
    scrollbar-color: rgba(114, 149, 194, 0.45) transparent;
}

.table-card::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}

.table-card::-webkit-scrollbar-track {
    background: transparent;
}

.table-card::-webkit-scrollbar-thumb {
    background: rgba(114, 149, 194, 0.45);
    border-radius: 999px;
}

.table-card::-webkit-scrollbar-thumb:hover {
    background: rgba(114, 149, 194, 0.7);
}

.styled-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.styled-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: rgba(226, 236, 248, 0.92);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    color: #0F2942 !important;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 13px 18px;
    text-align: left;
    white-space: nowrap;
    border-bottom: 1px solid rgba(114, 149, 194, 0.35);
}

.styled-table tbody td {
    color: #1E293B !important;
    font-size: 14px;
    padding: 13px 18px;
    white-space: nowrap;
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
    font-variant-numeric: tabular-nums;
}

.styled-table tbody tr:last-child td {
    border-bottom: none;
}

.styled-table tbody tr:nth-child(even) {
    background: rgba(241, 245, 249, 0.45);
}

.styled-table tbody tr:hover {
    background: rgba(196, 214, 236, 0.32);
    transition: background-color 0.12s ease;
}

.table-null {
    color: #94A3B8 !important;
}

/* Progress Bar */
div[data-testid="stProgress"] > div > div > div > div {
    background: linear-gradient(90deg, #7295C2 0%, #0F2942 100%) !important;
    border-radius: 9999px;
}

/* 4-Column Pastel Card Grid (Tab 1 - Soft Translucent Glass) */
.pastel-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
    margin-top: 1.25rem;
    margin-bottom: 0.5rem;
}

@media (max-width: 900px) {
    .pastel-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}

@media (max-width: 560px) {
    .pastel-grid {
        grid-template-columns: 1fr;
    }
}

.pastel-card {
    border-radius: 16px;
    padding: 24px;
    border: 1px solid rgba(255, 255, 255, 0.68);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.pastel-card-1 { background-color: rgba(232, 238, 252, 0.80); }
.pastel-card-2 { background-color: rgba(226, 241, 239, 0.80); }
.pastel-card-3 { background-color: rgba(250, 238, 226, 0.82); }
.pastel-card-4 { background-color: rgba(239, 235, 252, 0.80); }

.pastel-card-eyebrow {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    font-weight: 600;
    color: #334155;
    text-transform: uppercase;
}

.pastel-card-title {
    font-family: 'Inter', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    margin: 10px 0;
    line-height: 1.25;
}

.pastel-card-body {
    font-size: 14px;
    line-height: 1.5;
    color: #334155;
    margin: 0 0 20px 0;
}

.pastel-card-pill {
    display: block;
    background: #0F172A;
    color: #FFFFFF !important;
    border-radius: 999px;
    padding: 8px 16px;
    text-align: center;
    font-size: 13px;
    font-weight: 500;
    text-decoration: none !important;
    transition: background-color 0.15s ease;
}

a.pastel-card-pill:hover {
    background: #1E3A8A;
    color: #FFFFFF !important;
}

/* 3-Column Horizontal Insight Cards (Tab 2, Tab 3, Tab 4) */
.insight-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-top: 16px;
    margin-bottom: 24px;
}

@media (max-width: 820px) {
    .insight-grid {
        grid-template-columns: 1fr;
    }
}

.insight-card {
    padding: 20px 22px;
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 6px 22px rgba(15, 23, 42, 0.04);
}

.insight-card-1 { background: rgba(232, 240, 252, 0.78); }
.insight-card-2 { background: rgba(252, 246, 236, 0.82); }
.insight-card-3 { background: rgba(232, 244, 244, 0.78); }

.insight-eyebrow {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F2942;
    margin-bottom: 8px;
}

.insight-text {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    line-height: 1.55;
    color: #1E293B;
    margin: 0;
}

.insight-card code {
    background: rgba(255, 255, 255, 0.92) !important;
    color: #0F2942 !important;
    border: 1px solid rgba(15, 41, 66, 0.14) !important;
    padding: 2px 7px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}

/* Encoding Info Strip (Tab 3) */
.encoding-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: rgba(255, 255, 255, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 14px;
    padding: 12px 18px;
    margin-top: 16px;
    margin-bottom: 12px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}

.encoding-strip-left,
.encoding-strip-right {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}

.encoding-label {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #0F2942;
    margin-right: 4px;
}

.encoding-col-pill {
    display: inline-block;
    background: rgba(226, 236, 248, 0.85);
    color: #0F2942;
    border: 1px solid rgba(114, 149, 194, 0.3);
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 12.5px;
    font-weight: 600;
}

.encoding-summary {
    font-size: 13.5px;
    color: #334155;
}

.encoding-summary code {
    background: rgba(255, 255, 255, 0.92) !important;
    color: #0F2942 !important;
    border: 1px solid rgba(15, 41, 66, 0.14) !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}

.encoding-sublabel {
    font-size: 13px;
    font-weight: 600;
    color: #334155;
}

.encoding-count-pill {
    display: inline-block;
    background: #0F2942;
    color: #FFFFFF !important;
    border-radius: 999px;
    padding: 5px 13px;
    font-size: 12.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

/* Tab 5: Why Random Forest (2x2) & Pipeline Architecture (3-Col) Glass Cards */
.rf-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 18px;
    margin-top: 16px;
    margin-bottom: 12px;
}

@media (max-width: 768px) {
    .rf-grid {
        grid-template-columns: 1fr;
    }
}

.pipeline-intro {
    font-size: 15.5px;
    line-height: 1.65;
    color: #1E293B;
    max-width: 860px;
    margin: 0 auto 22px auto !important;
    text-align: center !important;
}

.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-top: 12px;
    margin-bottom: 12px;
}

@media (max-width: 820px) {
    .pipeline-grid {
        grid-template-columns: 1fr;
    }
}

.rf-card,
.pipeline-card {
    padding: 22px 24px;
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 6px 22px rgba(15, 23, 42, 0.04);
}

.rf-card-1, .pipeline-card-1 { background: rgba(232, 240, 252, 0.78); }
.rf-card-2, .pipeline-card-2 { background: rgba(252, 246, 236, 0.82); }
.rf-card-3, .pipeline-card-3 { background: rgba(232, 244, 244, 0.78); }
.rf-card-4 { background: rgba(255, 255, 255, 0.82); }

.pipeline-step {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F2942;
    margin-bottom: 8px;
}

.rf-card-title,
.pipeline-card-title {
    font-family: 'Inter', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #0F2942;
    margin: 0 0 8px 0;
    line-height: 1.3;
}

.rf-card-body,
.pipeline-card-body {
    font-family: 'Inter', sans-serif;
    font-size: 15px;
    line-height: 1.6;
    color: #1E293B;
    margin: 0;
}

.rf-card code,
.pipeline-card code,
.pipeline-intro code {
    background: rgba(255, 255, 255, 0.92) !important;
    color: #0F2942 !important;
    border: 1px solid rgba(15, 41, 66, 0.14) !important;
    padding: 2px 7px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}
</style>
""", unsafe_allow_html=True)

def render_styled_table(df_in, max_height=520):
    data = df_in.copy()
    if not isinstance(data.index, pd.RangeIndex):
        idx_name = data.index.name if data.index.name else "Feature"
        data = data.reset_index().rename(columns={"index": idx_name})

    def _fmt(val):
        if pd.isna(val):
            return '<span class="table-null">&mdash;</span>'
        if isinstance(val, (bool, np.bool_)):
            return html.escape(str(val))
        if isinstance(val, (int, np.integer)):
            return f"{int(val)}"
        if isinstance(val, (float, np.floating)):
            if val != 0 and abs(val) < 0.01:
                return f"{val:.4f}"
            formatted = f"{val:.2f}"
            if "." in formatted:
                formatted = formatted.rstrip("0").rstrip(".")
            return formatted
        return html.escape(str(val))

    headers_html = "".join(f"<th>{html.escape(str(c))}</th>" for c in data.columns)
    rows_html = []
    for row in data.itertuples(index=False, name=None):
        cells = "".join(f"<td>{_fmt(v)}</td>" for v in row)
        rows_html.append(f"<tr>{cells}</tr>")

    table_html = (
        f'<div class="table-card" style="max-height: {int(max_height)}px;">'
        f'<table class="styled-table">'
        f'<thead><tr>{headers_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

def render_insight_cards(
    what_it_shows,
    observation,
    impact,
    titles=("WHAT IT SHOWS", "KEY OBSERVATION", "CLASSIFICATION IMPACT"),
):
    cards_html = f"""
    <div class="insight-grid">
        <div class="insight-card insight-card-1">
            <div class="insight-eyebrow">&bull; {html.escape(titles[0])}</div>
            <p class="insight-text">{what_it_shows}</p>
        </div>
        <div class="insight-card insight-card-2">
            <div class="insight-eyebrow">&bull; {html.escape(titles[1])}</div>
            <p class="insight-text">{observation}</p>
        </div>
        <div class="insight-card insight-card-3">
            <div class="insight-eyebrow">&bull; {html.escape(titles[2])}</div>
            <p class="insight-text">{impact}</p>
        </div>
    </div>
    """
    st.markdown(cards_html, unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_excel("data/E Commerce Dataset.xlsx", sheet_name="E Comm")
    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])
    return df

@st.cache_resource
def train_model(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_features),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_features,
            ),
        ],
        verbose_feature_names_out=False,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    error_rate = 1 - accuracy

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    feature_imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )

    return model, accuracy, error_rate, feature_imp_df, X_train, X_test, y_test, y_pred

df = load_data()
model, accuracy, error_rate, feature_imp_df, X_train, X_test, y_test, y_pred = train_model(df)

with st.sidebar:
    st.markdown("""
    <div class="sidebar-eyebrow">&bull; LIVE MODEL METRICS</div>
    <div class="sidebar-title">Model Performance (Test Set)</div>
    """, unsafe_allow_html=True)
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Error Rate", f"{error_rate * 100:.2f}%")
    st.markdown(
        '<div class="sidebar-info-box">Random Forest Classifier evaluated on the 20% stratified test split.</div>',
        unsafe_allow_html=True,
    )

st.markdown("""
<div class="hero-wrapper">
    <div class="eyebrow-chip">E-COMMERCE ANALYTICS · CLASSIFICATION PIPELINE</div>
    <h1 class="hero-title">E-Commerce Customer <span class="hero-highlight">Churn Analysis</span> &amp; Prediction</h1>
    <p class="hero-subtitle">An end-to-end classification workflow to predict whether an e-commerce customer will churn.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Data Overview",
    "Data Visualization",
    "Data Pre-processing",
    "Feature Importance",
    "Classification Model",
    "Make a Prediction"
])

# ==========================================
# TAB 1: DATA OVERVIEW
# ==========================================
with tab1:
    st.header("Data Overview & Problem Definition")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Customers", f"{len(df):,}")
    with kpi2:
        st.metric("Churn Rate", f"{df['Churn'].mean() * 100:.1f}%")
    with kpi3:
        st.metric("Avg. Tenure", f"{df['Tenure'].mean():.1f} mos")
    with kpi4:
        st.metric("Avg. Cashback", f"${df['CashbackAmount'].mean():.2f}")

    st.divider()

    st.subheader("Why This Problem Matters Today?")
    st.markdown("""
    <div class="pastel-grid">
        <div class="pastel-card pastel-card-1">
            <div>
                <div class="pastel-card-eyebrow">&bull; BUSINESS IMPACT</div>
                <div class="pastel-card-title">Why It Matters</div>
                <p class="pastel-card-body">Acquiring new customers costs far more than retaining existing ones. Predicting churn lets marketing teams act early with targeted discounts and support.</p>
            </div>
            <div class="pastel-card-pill">Proactive Retention</div>
        </div>
        <div class="pastel-card pastel-card-2">
            <div>
                <div class="pastel-card-eyebrow">&bull; DATA SOURCE</div>
                <div class="pastel-card-title">Dataset &amp; Scope</div>
                <p class="pastel-card-body">E-Commerce Customer Churn Dataset (5,630 rows). Each row captures a unique customer's platform usage, order history, and demographic profile.</p>
            </div>
            <a class="pastel-card-pill" href="https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction" target="_blank" rel="noopener noreferrer">View on Kaggle &rarr;</a>
        </div>
        <div class="pastel-card pastel-card-3">
            <div>
                <div class="pastel-card-eyebrow">&bull; TARGET VARIABLE</div>
                <div class="pastel-card-title">Churn Classification</div>
                <p class="pastel-card-body">Predicts the binary target variable Churn to identify whether a customer stays (0 = Retained) or leaves the platform (1 = Churned).</p>
            </div>
            <div class="pastel-card-pill">Binary: 0 vs 1</div>
        </div>
        <div class="pastel-card pastel-card-4">
            <div>
                <div class="pastel-card-eyebrow">&bull; KEY PREDICTORS</div>
                <div class="pastel-card-title">18 Customer Features</div>
                <p class="pastel-card-body">Combines numeric signals (Tenure, Cashback, Complain, SatisfactionScore) with categorical traits (LoginDevice, Gender, MaritalStatus).</p>
            </div>
            <div class="pastel-card-pill">Numeric + Categorical</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Dataset Preview")
    render_styled_table(df.head(10))

    st.divider()

    st.subheader("Dataset Dimensions & Target Balance")
    st.markdown(f"<p style='text-align:center; color:#57534E; margin-bottom:1rem;'><strong>Rows:</strong> {df.shape[0]:,} &nbsp;|&nbsp; <strong>Columns:</strong> {df.shape[1]}</p>", unsafe_allow_html=True)

    churn_counts = df["Churn"].value_counts()
    fig_target, ax_target = plt.subplots(figsize=(7.5, 4))
    sns.barplot(
        x=churn_counts.index,
        y=churn_counts.values,
        hue=churn_counts.index,
        palette=CHURN_PALETTE,
        legend=False,
        width=0.5,
        edgecolor="none",
        ax=ax_target,
    )
    ax_target.set_title("Target Variable Distribution (Churn)")
    ax_target.set_xlabel("Churn (0 = No, 1 = Yes)")
    ax_target.set_ylabel("Number of Customers")
    for i, v in enumerate(churn_counts.values):
        ax_target.text(i, v + 50, str(v), ha='center', fontweight='600', color=COLOR_INK)
    ax_target.set_ylim(0, churn_counts.max() * 1.14)
    fig_target.tight_layout()
    st.pyplot(fig_target)

    st.divider()

    st.subheader("Data Types")
    dtypes_df = pd.DataFrame(df.dtypes, columns=["Data Type"]).astype(str)
    render_styled_table(dtypes_df)

    st.divider()

    st.subheader("Summary Statistics (Numeric Features)")
    render_styled_table(df.describe().T)

# ==========================================
# TAB 2: DATA VISUALIZATION
# ==========================================
with tab2:
    st.header("Exploratory Data Visualization")
    st.markdown("<p style='text-align:center; color:#57534E;'>Explore how key customer attributes behave and differ between retained (<code>0</code>) and churned (<code>1</code>) customers.</p>", unsafe_allow_html=True)

    st.subheader("1. Tenure vs. Churn (Box Plot)")
    fig1, ax1 = plt.subplots(figsize=(8, 4.3))
    sns.boxplot(
        data=df,
        x="Churn",
        y="Tenure",
        hue="Churn",
        palette=CHURN_PALETTE,
        legend=False,
        width=0.45,
        ax=ax1,
    )
    ax1.set_title("Customer Tenure Distribution by Churn Status")
    ax1.set_xlabel("Churn (0 = Retained, 1 = Churned)")
    ax1.set_ylabel("Tenure (Months)")
    fig1.tight_layout()
    st.pyplot(fig1)

    render_insight_cards(
        "This box plot compares how long customers have been with the platform (<code>Tenure</code>) across retained and churned groups.",
        "Churned customers (<code>1</code>) have a noticeably lower median tenure (mostly within the first few months) compared to retained customers (<code>0</code>), though there are several high-tenure outliers.",
        "<code>Tenure</code> is a strong discriminative feature; newer customers are at a significantly higher risk of churning.",
    )

    st.divider()

    st.subheader("2. Distribution of Cashback Amount (Histogram)")
    fig2, ax2 = plt.subplots(figsize=(8, 4.3))
    sns.histplot(data=df, x="CashbackAmount", hue="Churn", kde=True, bins=30, palette=CHURN_PALETTE, alpha=0.65, edgecolor="none", ax=ax2)
    ax2.set_title("Cashback Amount Distribution by Churn")
    ax2.set_xlabel("Cashback Amount ($)")
    ax2.set_ylabel("Frequency")
    fig2.tight_layout()
    st.pyplot(fig2)

    render_insight_cards(
        "The histogram displays the frequency distribution of <code>CashbackAmount</code> earned by customers, separated by churn status.",
        "The distribution is slightly right-skewed with multiple peaks, and customers receiving lower cashback amounts (around $110–$160) show a higher concentration of churn.",
        "Promotional incentives like cashback appear linked to customer retention and will help the model separate risk segments.",
    )

    st.divider()

    st.subheader("3. Interactive Relationship Explorer (Scatter Plot)")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("Churn").tolist()
    
    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        x_var = st.selectbox("Select X-axis variable:", numeric_cols, index=numeric_cols.index("Tenure") if "Tenure" in numeric_cols else 0)
    with sel_col2:
        y_var = st.selectbox("Select Y-axis variable:", numeric_cols, index=numeric_cols.index("CashbackAmount") if "CashbackAmount" in numeric_cols else 1)

    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=df, x=x_var, y=y_var, hue="Churn", alpha=0.65, palette=CHURN_PALETTE, edgecolor="none", ax=ax3)
    ax3.set_title(f"{x_var} vs. {y_var} Coloured by Churn")
    fig3.tight_layout()
    st.pyplot(fig3)

    render_insight_cards(
        f"A scatter plot illustrating the relationship between <code>{html.escape(x_var)}</code> and <code>{html.escape(y_var)}</code> colored by the target variable <code>Churn</code>.",
        "Clusters of churned customers (<code>1</code>) tend to gather in specific low-tenure or low-engagement regions rather than being uniformly scattered.",
        "Visualizing two-dimensional boundaries helps evaluate whether distance-based models (like kNN) or tree-based splits (Random Forest) can separate the classes effectively.",
    )

# ==========================================
# TAB 3: DATA PRE-PROCESSING
# ==========================================
with tab3:
    st.header("Data Pre-processing")
    st.markdown("<p style='text-align:center; color:#57534E;'>Prepare the dataset for modeling by handling missing values, encoding categorical variables, examining feature correlations, and checking feature scales.</p>", unsafe_allow_html=True)

    # 1. Missing Value Detection & Imputation
    st.subheader("1. Missing Value Detection & Imputation")
    missing_before = df.isnull().sum()
    missing_before = missing_before[missing_before > 0]

    df_clean = df.copy()
    num_cols_all = df_clean.select_dtypes(include=[np.number]).columns
    for col in num_cols_all:
        if df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    st.markdown("**Before Imputation (Columns with Missing Values)**")
    missing_before_df = pd.DataFrame({
        "Missing Values": missing_before,
        "Missing (%)": (missing_before / len(df) * 100).round(2)
    })
    render_styled_table(missing_before_df)

    st.markdown("**After Imputation (Median Applied to Numeric Columns)**")
    missing_after = df_clean[missing_before.index].isnull().sum()
    missing_after_df = pd.DataFrame({
        "Missing Values": missing_after,
        "Missing (%)": (missing_after / len(df_clean) * 100).round(2)
    })
    render_styled_table(missing_after_df)
    st.success(f"Total missing values remaining across entire dataset: {int(df_clean.isnull().sum().sum())}")

    st.info(
        "**Why Median Imputation?** Several numeric features (such as `Tenure` and `WarehouseToHome`) have skewed distributions and extreme outliers that would pull the mean away from typical customer values. "
        "Replacing missing entries with the median is robust against outliers and preserves the underlying distribution of each feature."
    )

    st.divider()

    # 2. Categorical Variable Encoding (One-Hot Encoding)
    st.subheader("2. Categorical Variable Encoding (One-Hot Encoding)")
    cat_cols = df_clean.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    df_encoded = pd.get_dummies(df_clean, drop_first=True)

    cat_pills_html = "".join(
        f'<span class="encoding-col-pill">{html.escape(c)}</span>' for c in cat_cols
    )
    st.markdown(
        f"""
        <div class="encoding-strip">
            <div class="encoding-strip-left">
                <span class="encoding-label">CATEGORICAL COLUMNS ({len(cat_cols)})</span>
                {cat_pills_html}
            </div>
            <div class="encoding-strip-right">
                <span class="encoding-sublabel">Before Encoding</span>
                <span class="encoding-count-pill">{df_clean.shape[1]} Columns</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_styled_table(df_clean.head(5))

    st.markdown(
        f"""
        <div class="encoding-strip">
            <div class="encoding-strip-left">
                <span class="encoding-label">ONE-HOT ENCODED</span>
                <span class="encoding-summary"><code>drop_first=True</code> applied to {len(cat_cols)} categorical features</span>
            </div>
            <div class="encoding-strip-right">
                <span class="encoding-sublabel">After Encoding</span>
                <span class="encoding-count-pill">{df_encoded.shape[1]} Columns</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_styled_table(df_encoded.head(5))

    st.info(
        "**Why One-Hot Encoding?** Machine learning algorithms perform mathematical operations on numbers and cannot directly process raw text categories. "
        "One-Hot Encoding converts each categorical column into binary indicator variables (with `drop_first=True` to avoid redundant collinear columns)."
    )

    st.divider()

    # 3. Correlation Analysis (Heatmap)
    st.subheader("3. Correlation Analysis (Heatmap)")
    corr_matrix = df_clean.select_dtypes(include=[np.number]).corr()
    fig_corr, ax_corr = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        corr_matrix,
        cmap=CORR_CMAP,
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="#ffffff",
        annot_kws={"size": 8},
        ax=ax_corr
    )
    ax_corr.set_title("Correlation Matrix of Numeric Features")
    fig_corr.tight_layout()
    st.pyplot(fig_corr)

    render_insight_cards(
        "<code>Tenure</code> shows the strongest negative correlation with <code>Churn</code>, confirming that newer customers are substantially more likely to leave than long-term customers.",
        "Conversely, <code>Complain</code> exhibits a notable positive correlation with <code>Churn</code>, meaning customers who have filed complaints are at a much higher risk of churning.",
        "These two signals will be key predictors in the classification model.",
        titles=("NEGATIVE CORRELATION", "POSITIVE CORRELATION", "CLASSIFICATION IMPACT"),
    )

    st.divider()

    # 4. Scale Check & Data Leakage Note
    st.subheader("4. Feature Scale Check & Data Leakage Note")
    scale_features = df_clean.select_dtypes(include=[np.number]).drop(columns=["Churn"])
    scale_df = scale_features.agg(["min", "max", "mean", "std"]).T.round(2)
    render_styled_table(scale_df)

    st.info(
        "**Feature Scaling Assessment:** The numeric features operate on very different scales (for example, `CashbackAmount` spans hundreds of dollars while `HourSpendOnApp` ranges from 0 to 5). "
        "Because we will train a tree-based **Random Forest** classifier in Tab 5—which splits on feature thresholds and is invariant to feature scaling—normalization or standardization is not required. "
        "However, if we were using a distance-based algorithm like kNN, scaling all features to a comparable range would be mandatory."
    )

    st.warning(
        "**Data Leakage Note:** The imputation and encoding transformations displayed in this tab are for exploratory analysis and visualization purposes only. "
        "During model training in Tab 5, all preprocessing steps (imputation and encoding) will be executed inside a `scikit-learn Pipeline` and fitted exclusively on the training split (`X_train`) to prevent data leakage into the test set."
    )

# ==========================================
# TAB 4: FEATURE IMPORTANCE
# ==========================================
with tab4:
    st.header("Feature Importance & Selection")

    st.markdown(
        "We use **Random Forest Feature Importance** (Mean Decrease in Impurity) because it naturally captures non-linear relationships and interaction effects across both numerical and one-hot encoded categorical variables. "
        "Crucially, these importance scores are computed **exclusively on the training set (`X_train`, `y_train`)** inside our leakage-free pipeline so that no information from the test set influences feature ranking or selection."
    )

    st.divider()

    top15_df = feature_imp_df.head(15).copy()

    st.subheader("Top 15 Most Important Features")
    top15_display = top15_df.copy()
    top15_display["Importance"] = top15_display["Importance"].round(4)
    render_styled_table(top15_display)

    st.divider()

    st.subheader("Feature Importance Ranking (Top 15)")
    fi_colors = [FI_CMAP(i / max(len(top15_df) - 1, 1)) for i in range(len(top15_df))]
    fig_fi, ax_fi = plt.subplots(figsize=(8.5, 6))
    sns.barplot(
        data=top15_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette=fi_colors,
        legend=False,
        edgecolor="none",
        ax=ax_fi,
    )
    ax_fi.set_title("Top 15 Predictive Features (Random Forest)")
    ax_fi.set_xlabel("Importance Score")
    ax_fi.set_ylabel("Feature")
    ax_fi.grid(axis="y", visible=False)
    fig_fi.tight_layout()
    st.pyplot(fig_fi)

    render_insight_cards(
        "The top-ranked features—especially <code>Tenure</code>, <code>CashbackAmount</code>, <code>Complain</code>, and <code>WarehouseToHome</code>—dominate the Random Forest importance ranking.",
        "Newer customers with short tenure have not yet built platform loyalty, dissatisfied customers who file complaints are far more likely to leave, and promotional cashback incentives directly influence retention.",
        "These results align closely with our <strong>Tab 2</strong> visualizations, where the Box Plot revealed a much lower median <code>Tenure</code> among churned customers and the Histogram highlighted higher churn concentration at lower <code>CashbackAmount</code> levels.",
        titles=("TOP PREDICTORS", "BUSINESS RATIONALE", "ALIGNMENT WITH EDA"),
    )

# ==========================================
# TAB 5: CLASSIFICATION MODEL
# ==========================================
with tab5:
    st.header("Classification Model")

    st.subheader("1. Train / Test Split Strategy")
    split_c1, split_c2, split_c3 = st.columns(3)
    with split_c1:
        st.metric("Split Ratio", "80% / 20%")
    with split_c2:
        st.metric("Training Set Rows", f"{len(X_train):,}")
    with split_c3:
        st.metric("Test Set Rows", f"{len(X_test):,}")
    st.markdown(
        '<p class="pipeline-intro" style="margin-top: 14px !important;">'
        'Split performed with <code>test_size=0.2</code>, <code>random_state=42</code>, and <code>stratify=y</code> to preserve the original Churn class balance in both splits.'
        '</p>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("2. Why Random Forest?")
    st.markdown("""
    <div class="rf-grid">
        <div class="rf-card rf-card-1">
            <div class="rf-card-title">Mixed Data Types</div>
            <p class="rf-card-body">Handles both numerical features and one-hot encoded categorical variables effectively without extensive manual feature engineering.</p>
        </div>
        <div class="rf-card rf-card-2">
            <div class="rf-card-title">Outlier Robustness</div>
            <p class="rf-card-body">Decision tree splits depend on value ordering rather than distances, making the ensemble resilient to extreme outliers (e.g., high <code>Tenure</code> or <code>WarehouseToHome</code> values).</p>
        </div>
        <div class="rf-card rf-card-3">
            <div class="rf-card-title">No Scaling Required</div>
            <p class="rf-card-body">Tree-based models are invariant to monotonic feature scaling, so features on vastly different scales work seamlessly together.</p>
        </div>
        <div class="rf-card rf-card-4">
            <div class="rf-card-title">Non-Linear Relationships</div>
            <p class="rf-card-body">Captures complex interactions between customer behavior, complaints, and demographics that linear models may miss.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("3. Leakage-Free Pipeline Architecture")
    st.markdown("""
    <p class="pipeline-intro">
        Consistent with our <strong>Tab 3</strong> scale assessment, feature normalization/standardization is intentionally omitted because Random Forest does not require it. Instead, all necessary preprocessing is encapsulated inside a <code>scikit-learn Pipeline</code>:
    </p>
    <div class="pipeline-grid">
        <div class="pipeline-card pipeline-card-1">
            <div class="pipeline-step">&bull; STEP 01</div>
            <div class="pipeline-card-title">Numeric Branch</div>
            <p class="pipeline-card-body"><code>SimpleImputer(strategy="median")</code> fitted only on <code>X_train</code>.</p>
        </div>
        <div class="pipeline-card pipeline-card-2">
            <div class="pipeline-step">&bull; STEP 02</div>
            <div class="pipeline-card-title">Categorical Branch</div>
            <p class="pipeline-card-body"><code>SimpleImputer(strategy="most_frequent")</code> &rarr; <code>OneHotEncoder(handle_unknown="ignore")</code> fitted only on <code>X_train</code>.</p>
        </div>
        <div class="pipeline-card pipeline-card-3">
            <div class="pipeline-step">&bull; STEP 03</div>
            <div class="pipeline-card-title">Classifier</div>
            <p class="pipeline-card-body"><code>RandomForestClassifier(n_estimators=100, random_state=42)</code> trained strictly on the transformed <code>X_train, y_train</code>.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("4. Model Evaluation on Test Set")
    eval_m1, eval_m2 = st.columns(2)
    with eval_m1:
        st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
    with eval_m2:
        st.metric("Test Error Rate", f"{error_rate * 100:.2f}%")
    st.info(
        "Accuracy represents the proportion of correctly classified customers on the unseen 20% test set, while Error Rate (`1 - Accuracy`) measures the overall misclassification rate."
    )

    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=CM_CMAP,
        linewidths=1.2,
        linecolor="#ffffff",
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        ax=ax_cm,
    )
    ax_cm.set_title("Confusion Matrix (Test Set)")
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)

# ==========================================
# TAB 6: MAKE A PREDICTION
# ==========================================
with tab6:
    st.header("Make a Prediction")
    st.markdown("<p style='text-align:center; color:#57534E;'>Enter a customer's profile details below to predict their churn risk using the trained Random Forest pipeline.</p>", unsafe_allow_html=True)

    X_cols = df.drop(columns=["Churn"]).columns.tolist()
    FIELD_LABELS = {
        "Tenure": "Tenure (Months)",
        "PreferredLoginDevice": "Preferred Login Device",
        "CityTier": "City Tier",
        "WarehouseToHome": "Warehouse to Home",
        "PreferredPaymentMode": "Preferred Payment Mode",
        "Gender": "Gender",
        "HourSpendOnApp": "Hours Spent on App",
        "NumberOfDeviceRegistered": "Registered Devices",
        "PreferedOrderCat": "Preferred Order Category",
        "SatisfactionScore": "Satisfaction Score",
        "MaritalStatus": "Marital Status",
        "NumberOfAddress": "Number of Addresses",
        "Complain": "Complain",
        "OrderAmountHikeFromlastYear": "Order Amount Hike (%)",
        "CouponUsed": "Coupons Used",
        "OrderCount": "Order Count",
        "DaySinceLastOrder": "Days Since Last Order",
        "CashbackAmount": "Cashback Amount ($)",
    }
    user_inputs = {}

    with st.form("prediction_form"):
        form_cols = st.columns(3, gap="large")

        for idx, col in enumerate(X_cols):
            label = FIELD_LABELS.get(col, col)
            with form_cols[idx % 3]:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    options = sorted(df[col].dropna().unique().tolist())
                    user_inputs[col] = st.selectbox(label, options=options, key=f"pred_{col}")
                else:
                    non_null = df[col].dropna()
                    unique_vals = set(non_null.unique().tolist())
                    median_val = float(non_null.median())

                    if unique_vals.issubset({0, 1}):
                        default_idx = 1 if int(round(median_val)) == 1 else 0
                        user_inputs[col] = st.selectbox(
                            label,
                            options=[0, 1],
                            index=default_idx,
                            format_func=lambda v: "0 = No" if v == 0 else "1 = Yes",
                            key=f"pred_{col}",
                        )
                    elif non_null.nunique() <= 6 and (non_null % 1 == 0).all():
                        user_inputs[col] = st.slider(
                            label,
                            min_value=int(non_null.min()),
                            max_value=int(non_null.max()),
                            value=int(round(median_val)),
                            step=1,
                            key=f"pred_{col}",
                        )
                    else:
                        user_inputs[col] = st.number_input(
                            label,
                            min_value=0.0,
                            value=median_val,
                            key=f"pred_{col}",
                        )

        submitted = st.form_submit_button("Predict Customer Churn")

    if submitted:
        input_df = pd.DataFrame([user_inputs])[X_cols]
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error("⚠️ High Risk: Customer is likely to CHURN")
            st.write(f"**Churn Probability:** `{proba[1] * 100:.2f}%`")
            st.progress(float(proba[1]))
        else:
            st.success("✅ Low Risk: Customer is likely to STAY")
            st.write(f"**Retention (Stay) Probability:** `{proba[0] * 100:.2f}%`")
            st.progress(float(proba[0]))

        st.divider()
        st.subheader("Model Reliability (Test Set)")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric("Accuracy", f"{accuracy * 100:.2f}%")
        with m_col2:
            st.metric("Error Rate", f"{error_rate * 100:.2f}%")
        st.caption(
            f"This Random Forest model achieved {accuracy * 100:.2f}% accuracy (error rate: {error_rate * 100:.2f}%) on the unseen 20% test set, providing high confidence for retention decision support."
        )



