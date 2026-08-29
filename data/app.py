"""
Bird Species Observation Analysis — Advanced Analytics Platform (v2.0)
Forest vs Grassland bird diversity across 11 NPS administrative units.
Adds: biodiversity indices, ML clustering & prediction, statistical tests,
rare-species treemap, species explorer, observer leaderboard, AI insights.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# sklearn is optional at runtime — the ML tab degrades gracefully if missing
try:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

# ──────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & THEME
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bird Species Observation Analysis",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

TEMPLATE = "plotly_white"
COLORS = {"Forest": "#2E7D32", "Grassland": "#C9A227"}
ACCENT = "#2E7D32"

PARK_COORDS = {
    "ANTI": (39.4757, -77.7203), "CATO": (39.6455, -77.4499),
    "CHOH": (38.9977, -77.2519), "GWMP": (38.8977, -77.0365),
    "HAFE": (39.3253, -77.7397), "MANA": (38.8130, -77.5247),
    "MONO": (39.3856, -77.3661), "NACE": (38.8626, -76.9459),
    "PRWI": (38.5636, -77.3711), "ROCR": (38.9556, -77.0596),
    "WOTR": (38.9384, -77.2653),
}
PARK_NAMES = {
    "ANTI": "Antietam National Battlefield", "CATO": "Catoctin Mountain Park",
    "CHOH": "Chesapeake & Ohio Canal NHP", "GWMP": "George Washington Memorial Pkwy",
    "HAFE": "Harpers Ferry NHP", "MANA": "Manassas National Battlefield Park",
    "MONO": "Monocacy National Battlefield", "NACE": "National Capital Parks-East",
    "PRWI": "Prince William Forest Park", "ROCR": "Rock Creek Park",
    "WOTR": "Wolf Trap National Park for the Performing Arts",
}

CUSTOM_CSS = f"""
<style>
    .main > div {{ padding-top: 1.2rem; }}
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .stMetric {{
        background: #F7F9F6;
        border: 1px solid #E3E8DF;
        border-radius: 10px;
        padding: 12px 14px 8px 14px;
    }}
    .stMetric label {{ color: #4B5563 !important; font-weight: 600; }}
    div[data-testid="stMetricValue"] {{ color: {ACCENT}; }}
    h1, h2, h3 {{ color: #1F2937; }}
    .hero {{
        background: linear-gradient(120deg, #2E7D32 0%, #4A9B4E 55%, #C9A227 100%);
        padding: 26px 32px; border-radius: 14px; color: white; margin-bottom: 18px;
    }}
    .hero h1 {{ color: white; margin-bottom: 4px; font-size: 1.9rem;}}
    .hero p {{ color: #F0F4EC; margin: 0; font-size: 0.95rem; }}
    .badge {{
        display: inline-block; background: rgba(255,255,255,0.18); color: white;
        padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; margin-right: 6px;
    }}
    .caveat-box {{
        background: #FFF8E6; border-left: 4px solid #C9A227; padding: 10px 14px;
        border-radius: 6px; font-size: 0.88rem; color: #4B4126;
    }}
    .insight-card {{
        background: #F2F8F1; border: 1px solid #D9E8D6; border-left: 4px solid {ACCENT};
        border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; font-size: 0.9rem;
        color: #1F2937;
    }}
    .stat-box {{
        background: #F5F7FB; border: 1px solid #DCE3F0; border-left: 4px solid #3B5BA9;
        border-radius: 6px; padding: 10px 14px; font-size: 0.88rem; color: #22314F;
        margin-bottom: 10px;
    }}
    .rank-badge {{
        display: inline-block; width: 24px; height: 24px; border-radius: 50%;
        background: {ACCENT}; color: white; text-align: center; line-height: 24px;
        font-size: 0.78rem; font-weight: 700; margin-right: 8px;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent


@st.cache_data(show_spinner=False)
def load_data(filename: str = "bird_cleaned.csv") -> pd.DataFrame:
    csv_path = APP_DIR / filename
    if not csv_path.exists():
        st.error(
            f"Could not find **{filename}** next to app.py.\n\n"
            f"Expected it at: `{csv_path}`\n\n"
            "Make sure bird_cleaned.csv is in the same folder as app.py, "
            "regardless of which folder you run `streamlit run` from."
        )
        st.stop()
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    season_order = ["Winter", "Spring", "Summer", "Fall"]
    df["Season"] = pd.Categorical(df["Season"], categories=season_order, ordered=True)
    return df


df_raw = load_data()

# Optional-column detection — lets every new feature degrade gracefully
# instead of crashing when a dataset doesn't have a given field.
HAS_HUMIDITY = "Humidity" in df_raw.columns and pd.api.types.is_numeric_dtype(df_raw["Humidity"])
HAS_WIND = "Wind" in df_raw.columns
HAS_SKY = "Sky" in df_raw.columns
HAS_DISTANCE = "Distance" in df_raw.columns
HAS_INTERVAL = "Interval_Length" in df_raw.columns
HAS_AOU = "AOU_Code" in df_raw.columns


# ──────────────────────────────────────────────────────────────────────────
# ANALYTICS HELPERS — biodiversity indices, stats, ML, rule-based insights
# ──────────────────────────────────────────────────────────────────────────
def shannon_index(counts: pd.Series) -> float:
    """Shannon diversity index H' = -sum(p_i * ln(p_i))."""
    counts = counts[counts > 0]
    if counts.empty:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def simpson_index(counts: pd.Series) -> float:
    """Simpson diversity index D = 1 - sum(p_i^2). Higher = more diverse."""
    counts = counts[counts > 0]
    if counts.empty:
        return 0.0
    p = counts / counts.sum()
    return float(1 - (p ** 2).sum())


def species_evenness(shannon: float, richness: int) -> float:
    """Pielou's evenness E = H' / ln(S)."""
    if richness <= 1:
        return 0.0
    return float(shannon / np.log(richness))


def biodiversity_summary(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for grp, sub in frame.groupby(group_col, observed=True):
        counts = sub["Scientific_Name"].value_counts()
        h = shannon_index(counts)
        s = len(counts)
        rows.append({
            group_col: grp,
            "Shannon_H": round(h, 3),
            "Simpson_D": round(simpson_index(counts), 3),
            "Richness_S": s,
            "Evenness_E": round(species_evenness(h, s), 3),
            "Observations": int(sub.shape[0]),
        })
    return pd.DataFrame(rows)


def conservation_score(frame: pd.DataFrame) -> float:
    """0-100 composite: rewards diversity, penalizes watchlist-heavy observation share."""
    if frame.empty:
        return 0.0
    counts = frame["Scientific_Name"].value_counts()
    h = shannon_index(counts)
    h_norm = min(h / 4.0, 1.0)  # H' of ~4 treated as a strong ceiling for this dataset
    watch_share = frame["PIF_Watchlist_Status"].mean() if "PIF_Watchlist_Status" in frame else 0
    score = (0.75 * h_norm + 0.25 * (1 - min(watch_share * 2, 1))) * 100
    return round(float(score), 1)


@st.cache_data(show_spinner=False)
def run_statistical_tests(frame: pd.DataFrame) -> dict:
    """Chi-square (habitat vs watchlist), ANOVA (temp across season), correlation."""
    results = {}

    # Chi-square: Habitat vs PIF Watchlist status
    if "PIF_Watchlist_Status" in frame.columns:
        ct = pd.crosstab(frame["Location_Type"], frame["PIF_Watchlist_Status"])
        if ct.shape[0] > 1 and ct.shape[1] > 1:
            chi2, p, dof, _ = stats.chi2_contingency(ct)
            results["chi_square"] = {"chi2": round(chi2, 3), "p": p, "dof": dof}

    # ANOVA: Temperature across Season
    if "Temperature" in frame.columns:
        groups = [g["Temperature"].dropna().values for _, g in frame.groupby("Season", observed=True)
                   if g["Temperature"].dropna().shape[0] > 1]
        if len(groups) >= 2:
            f_stat, p = stats.f_oneway(*groups)
            results["anova_temp_season"] = {"F": round(f_stat, 3), "p": p}

    # Mann-Whitney: Forest vs Grassland temperature
    if "Temperature" in frame.columns:
        f_temp = frame.loc[frame["Location_Type"] == "Forest", "Temperature"].dropna()
        g_temp = frame.loc[frame["Location_Type"] == "Grassland", "Temperature"].dropna()
        if len(f_temp) > 5 and len(g_temp) > 5:
            u_stat, p = stats.mannwhitneyu(f_temp, g_temp, alternative="two-sided")
            results["mannwhitney_temp_habitat"] = {"U": round(u_stat, 1), "p": p}

    # Correlation: Temperature vs daily observation volume
    if "Temperature" in frame.columns and "Date" in frame.columns:
        daily = frame.groupby("Date").agg(
            Observations=("Common_Name", "size"), Temperature=("Temperature", "mean")
        ).dropna()
        if len(daily) > 5:
            r, p = stats.pearsonr(daily["Temperature"], daily["Observations"])
            results["corr_temp_volume"] = {"r": round(r, 3), "p": p}

    return results


def generate_ai_insights(frame: pd.DataFrame, frame_all: pd.DataFrame) -> list:
    """Rule-based auto-generated insight strings from the current filtered slice."""
    insights = []
    if frame.empty:
        return ["No records in the current filter selection to summarize."]

    # Habitat volume comparison
    hab_counts = frame["Location_Type"].value_counts()
    if len(hab_counts) == 2:
        top_hab = hab_counts.idxmax()
        diff_pct = (hab_counts.max() - hab_counts.min()) / hab_counts.min() * 100
        insights.append(
            f"**{top_hab}** habitat recorded **{diff_pct:.0f}% more** observations than "
            f"the other habitat type in the current selection."
        )

    # Most biodiverse park
    if "Admin_Unit_Code" in frame.columns and frame["Admin_Unit_Code"].nunique() > 1:
        bio = biodiversity_summary(frame, "Admin_Unit_Code").sort_values("Shannon_H", ascending=False)
        if not bio.empty:
            top_park = bio.iloc[0]["Admin_Unit_Code"]
            park_name = PARK_NAMES.get(top_park, top_park)
            insights.append(
                f"**{park_name}** ({top_park}) shows the highest biodiversity score "
                f"(Shannon H' = {bio.iloc[0]['Shannon_H']}) among parks in the current filter."
            )

    # Fastest growing species month-over-month (needs Year/Month)
    if {"Year", "Month"}.issubset(frame.columns) and frame["Month"].nunique() > 1:
        by_month = frame.groupby(["Common_Name", "Month"]).size().reset_index(name="n")
        pivot = by_month.pivot(index="Common_Name", columns="Month", values="n").fillna(0)
        if pivot.shape[1] >= 2:
            first_col, last_col = pivot.columns.min(), pivot.columns.max()
            growth = (pivot[last_col] - pivot[first_col])
            growth = growth[pivot[first_col] >= 2]  # avoid divide-by-noise on rare species
            if not growth.empty and growth.max() > 0:
                fastest = growth.idxmax()
                insights.append(
                    f"**{fastest}** sightings grew the most across the observed months "
                    f"in this selection (+{int(growth.max())} observations)."
                )

    # Rarest / single-sighting species
    sp_counts = frame["Scientific_Name"].value_counts()
    singletons = (sp_counts == 1).sum()
    if singletons > 0:
        insights.append(
            f"**{singletons} species** were seen only once in the current selection — "
            f"candidates for targeted follow-up surveys."
        )

    # Weather correlation callout
    if "Temperature" in frame.columns and "Date" in frame.columns:
        daily = frame.groupby("Date").agg(
            Observations=("Common_Name", "size"), Temperature=("Temperature", "mean")
        ).dropna()
        if len(daily) > 5:
            r, p = stats.pearsonr(daily["Temperature"], daily["Observations"])
            strength = "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.6 else "strong"
            direction = "positive" if r > 0 else "negative"
            insights.append(
                f"Temperature shows a **{strength} {direction} correlation** (r = {r:.2f}) "
                f"with daily observation volume."
            )

    # Watchlist share
    if "PIF_Watchlist_Status" in frame.columns:
        share = frame["PIF_Watchlist_Status"].mean() * 100
        insights.append(
            f"**{share:.1f}%** of observations in this selection are PIF Watchlist "
            f"(at-risk) species."
        )

    return insights or ["Not enough data in the current filter to generate insights."]


@st.cache_resource(show_spinner=False)
def train_habitat_model(_frame: pd.DataFrame):
    """Random Forest predicting Location_Type from environmental conditions.
    Trained once on the full (unfiltered) dataset and cached; honestly reports
    accuracy rather than assuming the model is highly predictive."""
    if not SKLEARN_OK:
        return None

    feature_cols = []
    frame = _frame.copy()

    if "Temperature" in frame.columns:
        feature_cols.append("Temperature")
    if HAS_HUMIDITY:
        feature_cols.append("Humidity")
    if "Month" in frame.columns:
        feature_cols.append("Month")

    encoders = {}
    if HAS_SKY:
        le = LabelEncoder()
        frame["Sky_enc"] = le.fit_transform(frame["Sky"].astype(str))
        encoders["Sky"] = le
        feature_cols.append("Sky_enc")

    if len(feature_cols) < 2:
        return None

    frame = frame.dropna(subset=feature_cols + ["Location_Type"])
    if len(frame) < 50 or frame["Location_Type"].nunique() < 2:
        return None

    X = frame[feature_cols]
    y = frame["Location_Type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")

    return {
        "model": model, "feature_cols": feature_cols, "encoders": encoders,
        "accuracy": acc, "f1": f1, "classes": sorted(y.unique()),
        "importances": dict(zip(feature_cols, model.feature_importances_)),
    }


@st.cache_data(show_spinner=False)
def run_kmeans_clusters(_frame: pd.DataFrame, k: int = 3):
    """K-Means clustering on environmental conditions to surface activity regimes."""
    if not SKLEARN_OK:
        return None

    candidate_cols = ["Temperature"]
    if HAS_HUMIDITY:
        candidate_cols.append("Humidity")
    if "Start_Minutes" in _frame.columns:
        candidate_cols.append("Start_Minutes")

    frame = _frame.dropna(subset=candidate_cols).copy()
    if len(frame) < max(30, k * 5) or len(candidate_cols) < 2:
        return None

    X = frame[candidate_cols].values
    X_scaled = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    frame["Cluster"] = km.fit_predict(X_scaled).astype(str)

    return {"frame": frame, "cols": candidate_cols}


# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR — FILTERS
# ──────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Filters")

    if st.button("↺ Reset all filters", width='stretch'):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    habitat_sel = st.multiselect(
        "Habitat", options=sorted(df_raw["Location_Type"].unique()),
        default=sorted(df_raw["Location_Type"].unique()), key="habitat_sel",
    )

    park_sel = st.multiselect(
        "NPS Admin Unit", options=sorted(df_raw["Admin_Unit_Code"].unique()),
        default=sorted(df_raw["Admin_Unit_Code"].unique()), key="park_sel",
    )

    season_sel = st.multiselect(
        "Season", options=[s for s in ["Spring", "Summer", "Fall", "Winter"]
                            if s in df_raw["Season"].unique()],
        default=[s for s in ["Spring", "Summer", "Fall", "Winter"]
                 if s in df_raw["Season"].unique()],
        key="season_sel",
    )

    month_sel = st.multiselect(
        "Month", options=list(df_raw.sort_values("Month")["Month_Name"].unique()),
        default=list(df_raw.sort_values("Month")["Month_Name"].unique()), key="month_sel",
    )

    species_search = st.text_input("Species name contains…", key="species_search",
                                    placeholder="e.g. Warbler, Cardinal")

    observer_sel = st.multiselect(
        "Observer", options=sorted(df_raw["Observer"].dropna().unique()),
        default=sorted(df_raw["Observer"].dropna().unique()), key="observer_sel",
    )

    st.markdown("**Conservation flags**")
    watchlist_only = st.checkbox("PIF Watchlist species only", key="watchlist_only")
    stewardship_only = st.checkbox("Regional Stewardship species only", key="stewardship_only")

    rare_only = st.checkbox(
        "Rare species only (≤3 sightings dataset-wide)", key="rare_only",
        help="Filters to species that appear 3 times or fewer across the entire dataset.",
    )

    st.markdown("---")
    st.caption(
        "Data: NPS bird monitoring surveys, 11 units in the DC/MD/VA region, "
        "2018, Spring–Summer only."
    )

# Apply filters
df = df_raw[
    df_raw["Location_Type"].isin(habitat_sel)
    & df_raw["Admin_Unit_Code"].isin(park_sel)
    & df_raw["Season"].astype(str).isin(season_sel)
    & df_raw["Month_Name"].isin(month_sel)
    & df_raw["Observer"].isin(observer_sel)
].copy()

if species_search:
    df = df[df["Common_Name"].str.contains(species_search, case=False, na=False)]
if watchlist_only:
    df = df[df["PIF_Watchlist_Status"] == True]
if stewardship_only:
    df = df[df["Regional_Stewardship_Status"] == True]
if rare_only:
    rare_species = df_raw["Scientific_Name"].value_counts()
    rare_species = rare_species[rare_species <= 3].index
    df = df[df["Scientific_Name"].isin(rare_species)]

# ──────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ──────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero">
        <h1>🦉 Bird Species Observation Analysis</h1>
        <p>Forest vs Grassland bird diversity across 11 National Park Service administrative units</p>
        <div style="margin-top:10px;">
            <span class="badge">Python · Pandas</span>
            <span class="badge">SQLite ETL</span>
            <span class="badge">Scikit-learn</span>
            <span class="badge">Plotly</span>
            <span class="badge">Streamlit</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No records match the current filter combination. Try widening a filter in the sidebar.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────
# KPI ROW + CONSERVATION GAUGE
# ──────────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Observations", f"{len(df):,}")
k2.metric("Unique Species", f"{df['Scientific_Name'].nunique():,}")
k3.metric("Parks Covered", f"{df['Admin_Unit_Code'].nunique()} / 11")
k4.metric("At-Risk (PIF Watchlist)", f"{int(df['PIF_Watchlist_Status'].sum()):,}")
top_sp = df["Common_Name"].value_counts().idxmax() if not df.empty else "—"
k5.metric("Most Observed Species", top_sp)

gauge_col, insight_col = st.columns([1, 2])
with gauge_col:
    score = conservation_score(df)
    gauge_color = "#C0392B" if score < 40 else "#D9A017" if score < 70 else ACCENT
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": "Conservation / Diversity Score", "font": {"size": 14}},
        number={"suffix": " / 100", "font": {"size": 26}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": gauge_color},
            "steps": [
                {"range": [0, 40], "color": "#FBEAE8"},
                {"range": [40, 70], "color": "#FDF3DA"},
                {"range": [70, 100], "color": "#E6F1E4"},
            ],
        },
    ))
    fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=10))
    st.plotly_chart(fig_gauge, width='stretch')
    st.caption(
        "Composite of Shannon diversity (75%) and inverse watchlist-observation "
        "share (25%) for the current filter selection — not a standardized ecological metric."
    )

with insight_col:
    st.markdown("##### 🤖 Today's AI Insight Panel")
    insights = generate_ai_insights(df, df_raw)
    for line in insights[:4]:
        st.markdown(f'<div class="insight-card">💡 {line}</div>', unsafe_allow_html=True)

st.markdown("")

# ──────────────────────────────────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────────────────────────────────
(tab_overview, tab_temporal, tab_spatial, tab_explorer, tab_behavior,
 tab_env, tab_biodiv, tab_conservation, tab_ml, tab_observers) = st.tabs([
    "📊 Overview", "🕒 Temporal", "🗺️ Spatial", "🔍 Species Explorer", "🐦 Behavior",
    "🌤️ Environment", "🌿 Biodiversity", "🛡️ Conservation", "🤖 ML Insights", "👥 Observers",
])

# ---- OVERVIEW -------------------------------------------------------------
with tab_overview:
    c1, c2 = st.columns(2)

    with c1:
        richness = df.groupby("Location_Type", observed=True)["Scientific_Name"].nunique().reset_index(
            name="Unique_Species"
        )
        fig = px.bar(
            richness, x="Location_Type", y="Unique_Species", color="Location_Type",
            color_discrete_map=COLORS, text="Unique_Species", template=TEMPLATE,
            title="Species Richness: Forest vs Grassland",
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Unique species")
        st.plotly_chart(fig, width='stretch')

    with c2:
        top_species = df["Common_Name"].value_counts().head(15).reset_index()
        top_species.columns = ["Common_Name", "Observations"]
        fig = px.bar(
            top_species.sort_values("Observations"), x="Observations", y="Common_Name",
            orientation="h", template=TEMPLATE, title="Top 15 Most Observed Species",
            color="Observations", color_continuous_scale="Greens",
        )
        fig.update_layout(yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    seasonal = (
        df.groupby(["Season", "Location_Type"], observed=True).size()
        .reset_index(name="Observations")
    )
    fig = px.line(
        seasonal, x="Season", y="Observations", color="Location_Type", markers=True,
        color_discrete_map=COLORS, template=TEMPLATE, title="Seasonal Observation Trends by Habitat",
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown(
        '<div class="caveat-box">Species richness is nearly equal between habitats (~1 species '
        "apart), but forest observation <em>volume</em> grows far faster from spring to summer — "
        "richness and abundance tell different stories here.</div>",
        unsafe_allow_html=True,
    )

# ---- TEMPORAL --------------------------------------------------------------
with tab_temporal:
    c1, c2 = st.columns([1, 1])

    with c1:
        monthly = (
            df.groupby(["Year", "Month_Name", "Month"]).size()
            .reset_index(name="Observations")
            .sort_values("Month")
        )
        pivot = monthly.pivot_table(index="Year", columns="Month_Name", values="Observations")
        month_order = [m for m in ["January", "February", "March", "April", "May", "June",
                                    "July", "August", "September", "October", "November", "December"]
                       if m in pivot.columns]
        pivot = pivot[month_order]
        fig = px.imshow(
            pivot, text_auto=True, color_continuous_scale="YlGnBu", template=TEMPLATE,
            title="Observation Heatmap: Year vs Month", aspect="auto",
        )
        fig.update_layout(yaxis_title="Year", xaxis_title="")
        st.plotly_chart(fig, width='stretch')

    with c2:
        fig = px.histogram(
            df, x="Start_Minutes", color="Location_Type", nbins=40,
            color_discrete_map=COLORS, template=TEMPLATE, barmode="stack",
            title="Observation Start Time Distribution (minutes after midnight)",
        )
        fig.update_layout(yaxis_title="Count")
        st.plotly_chart(fig, width='stretch')

    c3, c4 = st.columns([1, 1])
    with c3:
        visit_div = df.groupby("Visit")["Scientific_Name"].nunique().reset_index(name="Unique_Species")
        fig = px.line(
            visit_div, x="Visit", y="Unique_Species", markers=True, template=TEMPLATE,
            title="Species Diversity Detected by Visit Number",
        )
        st.plotly_chart(fig, width='stretch')

    with c4:
        # Animated seasonal movement: monthly observation volume by habitat, played over time
        anim = (
            df.groupby(["Month", "Month_Name", "Location_Type"], observed=True).size()
            .reset_index(name="Observations").sort_values("Month")
        )
        if anim["Month"].nunique() > 1:
            fig = px.bar(
                anim, x="Location_Type", y="Observations", color="Location_Type",
                animation_frame="Month_Name", color_discrete_map=COLORS, template=TEMPLATE,
                range_y=[0, anim["Observations"].max() * 1.15],
                title="Animated Monthly Observation Volume by Habitat",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("Animated view needs more than one month in the current filter selection.")

# ---- SPATIAL -----------------------------------------------------------
with tab_spatial:
    map_mode = st.radio(
        "Map style", ["Bubble map", "Density heatmap"], horizontal=True, key="map_mode"
    )

    geo = (
        df.groupby("Admin_Unit_Code")
        .agg(Unique_Species=("Scientific_Name", "nunique"), Observations=("Common_Name", "size"))
        .reset_index()
    )
    geo["lat"] = geo["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[0])
    geo["lon"] = geo["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[1])
    geo["Park_Name"] = geo["Admin_Unit_Code"].map(PARK_NAMES)
    geo = geo.dropna(subset=["lat", "lon"])

    if map_mode == "Bubble map":
        fig = px.scatter_map(
            geo, lat="lat", lon="lon", size="Observations", color="Unique_Species",
            hover_name="Park_Name", hover_data={"Admin_Unit_Code": True, "lat": False, "lon": False},
            color_continuous_scale="Viridis", size_max=42, zoom=6.4,
            map_style="carto-positron", title="Bird Diversity Hotspot Map (NPS Units, DC/MD/VA Region)",
        )
    else:
        # Density heatmap needs point-level records, not park aggregates —
        # use each observation's park coordinate (with slight jitter for visibility).
        pts = df[["Admin_Unit_Code"]].copy()
        pts["lat"] = pts["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[0])
        pts["lon"] = pts["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[1])
        pts = pts.dropna(subset=["lat", "lon"])
        rng = np.random.default_rng(42)
        pts["lat"] = pts["lat"] + rng.normal(0, 0.015, size=len(pts))
        pts["lon"] = pts["lon"] + rng.normal(0, 0.015, size=len(pts))
        fig = px.density_map(
            pts, lat="lat", lon="lon", radius=18, zoom=6.4, map_style="carto-positron",
            title="Observation Density Heatmap (NPS Units, DC/MD/VA Region)",
        )
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=480)
    st.plotly_chart(fig, width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        by_unit = (
            df.groupby(["Admin_Unit_Code", "Location_Type"], observed=True)["Scientific_Name"]
            .nunique().reset_index(name="Unique_Species")
        )
        fig = px.bar(
            by_unit, x="Admin_Unit_Code", y="Unique_Species", color="Location_Type",
            barmode="group", color_discrete_map=COLORS, template=TEMPLATE,
            title="Species Diversity by Admin Unit (Park)",
        )
        st.plotly_chart(fig, width='stretch')

    with c2:
        plot_counts = (
            df.groupby("Plot_Name").size().reset_index(name="Observations")
            .sort_values("Observations", ascending=False).head(15)
        )
        fig = px.bar(
            plot_counts.sort_values("Observations"), x="Observations", y="Plot_Name",
            orientation="h", template=TEMPLATE, title="Top 15 Observation Hotspot Plots",
            color="Observations", color_continuous_scale="Blues",
        )
        fig.update_layout(yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with st.expander("⚖️ Compare Two Parks"):
        park_options = sorted(df["Admin_Unit_Code"].unique())
        if len(park_options) >= 2:
            cp1, cp2 = st.columns(2)
            park_a = cp1.selectbox("Park A", park_options, index=0, key="cmp_park_a")
            park_b = cp2.selectbox("Park B", park_options, index=min(1, len(park_options) - 1), key="cmp_park_b")

            def _park_stats(code):
                sub = df[df["Admin_Unit_Code"] == code]
                return {
                    "Park": PARK_NAMES.get(code, code),
                    "Observations": len(sub),
                    "Unique species": sub["Scientific_Name"].nunique(),
                    "Watchlist obs.": int(sub["PIF_Watchlist_Status"].sum()) if "PIF_Watchlist_Status" in sub else 0,
                    "Avg. temperature (°C)": round(sub["Temperature"].mean(), 1) if "Temperature" in sub and sub["Temperature"].notna().any() else "—",
                    "Top species": sub["Common_Name"].value_counts().idxmax() if not sub.empty else "—",
                }

            cmp_df = pd.DataFrame([_park_stats(park_a), _park_stats(park_b)]).set_index("Park").T
            st.dataframe(cmp_df, width='stretch')
        else:
            st.info("Need at least two parks in the current filter selection to compare.")

# ---- SPECIES EXPLORER (NEW) ------------------------------------------------
with tab_explorer:
    st.markdown("Search a species to see its full profile within the current filter selection.")
    species_options = sorted(df["Common_Name"].dropna().unique())
    if not species_options:
        st.info("No species match the current filters.")
    else:
        chosen = st.selectbox("Select a species", species_options, key="explorer_species")
        sp_df = df[df["Common_Name"] == chosen]

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Observations", f"{len(sp_df):,}")
        e2.metric("First Observed", sp_df["Date"].min().strftime("%b %d, %Y") if "Date" in sp_df and sp_df["Date"].notna().any() else "—")
        e3.metric("Last Observed", sp_df["Date"].max().strftime("%b %d, %Y") if "Date" in sp_df and sp_df["Date"].notna().any() else "—")
        e4.metric("Observers", sp_df["Observer"].nunique())

        ec1, ec2 = st.columns(2)
        with ec1:
            hab_pref = sp_df["Location_Type"].value_counts(normalize=True).mul(100).round(1)
            fig = px.pie(
                names=hab_pref.index, values=hab_pref.values, template=TEMPLATE,
                color=hab_pref.index, color_discrete_map=COLORS, hole=0.45,
                title=f"Habitat Preference — {chosen}",
            )
            st.plotly_chart(fig, width='stretch')

        with ec2:
            if "Temperature" in sp_df.columns and sp_df["Temperature"].notna().any():
                fig = px.histogram(
                    sp_df, x="Temperature", nbins=12, template=TEMPLATE,
                    color_discrete_sequence=[ACCENT],
                    title=f"Temperature Range During Sightings — {chosen}",
                )
                st.plotly_chart(fig, width='stretch')
            else:
                flyover_rate = sp_df["Flyover_Observed"].mean() * 100 if "Flyover_Observed" in sp_df else None
                st.metric("Flyover Frequency", f"{flyover_rate:.1f}%" if flyover_rate is not None else "—")

        geo_sp = (
            sp_df.groupby("Admin_Unit_Code").size().reset_index(name="Observations")
        )
        geo_sp["lat"] = geo_sp["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[0])
        geo_sp["lon"] = geo_sp["Admin_Unit_Code"].map(lambda x: PARK_COORDS.get(x, (None, None))[1])
        geo_sp["Park_Name"] = geo_sp["Admin_Unit_Code"].map(PARK_NAMES)
        geo_sp = geo_sp.dropna(subset=["lat", "lon"])
        if not geo_sp.empty:
            fig = px.scatter_map(
                geo_sp, lat="lat", lon="lon", size="Observations", hover_name="Park_Name",
                color_discrete_sequence=[ACCENT], size_max=36, zoom=6.4, map_style="carto-positron",
                title=f"Where {chosen} Was Observed",
            )
            fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=380)
            st.plotly_chart(fig, width='stretch')

# ---- BEHAVIOR ---------------------------------------------------------
with tab_behavior:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(
            df, names="ID_Method", template=TEMPLATE, hole=0.45,
            title="How Birds Were Identified (ID Method)",
        )
        st.plotly_chart(fig, width='stretch')

    with c2:
        top10 = df["Common_Name"].value_counts().head(10).index
        sex_df = (
            df[df["Common_Name"].isin(top10)]
            .groupby(["Common_Name", "Sex"]).size().reset_index(name="Count")
        )
        fig = px.bar(
            sex_df, x="Common_Name", y="Count", color="Sex", barmode="stack",
            template=TEMPLATE, title="Sex Ratio for Top 10 Most Observed Species",
        )
        fig.update_layout(xaxis_title="")
        st.plotly_chart(fig, width='stretch')

    c3, c4 = st.columns(2)
    with c3:
        dist_dist = df.groupby(["Disturbance", "Distance"]).size().reset_index(name="Count")
        fig = px.bar(
            dist_dist, x="Disturbance", y="Count", color="Distance", barmode="stack",
            template=TEMPLATE, title="Disturbance Level vs Observation Distance",
        )
        fig.update_layout(xaxis_title="")
        st.plotly_chart(fig, width='stretch')

    with c4:
        flyover = (
            df.groupby(["Location_Type", "Flyover_Observed"]).size()
            .reset_index(name="Count")
        )
        flyover["Flyover_Observed"] = flyover["Flyover_Observed"].map({True: "True", False: "False"})
        fig = px.bar(
            flyover, x="Location_Type", y="Count", color="Flyover_Observed", barmode="group",
            template=TEMPLATE, title="Flyover Behavior by Habitat",
        )
        st.plotly_chart(fig, width='stretch')

    if HAS_INTERVAL:
        fig = px.violin(
            df.dropna(subset=["Interval_Length"]), x="Location_Type", y="Interval_Length",
            color="Location_Type", color_discrete_map=COLORS, box=True, template=TEMPLATE,
            title="Observation Interval Length Distribution by Habitat",
        )
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig, width='stretch')

# ---- ENVIRONMENT ----------------------------------------------------------
with tab_env:
    c1, c2 = st.columns(2)
    with c1:
        temp_df = df.dropna(subset=["Temperature"]).copy()
        fig = px.histogram(
            temp_df, x="Temperature", nbins=10, template=TEMPLATE, color_discrete_sequence=["#B0342A"],
            title="Observation Count by Temperature Band (°C)",
        )
        fig.update_layout(yaxis_title="Observations")
        st.plotly_chart(fig, width='stretch')

    with c2:
        if HAS_SKY:
            sky_group = df.groupby("Sky").size().reset_index(name="Observations").sort_values(
                "Observations", ascending=False
            )
            fig = px.bar(
                sky_group, x="Sky", y="Observations", template=TEMPLATE, color="Observations",
                color_continuous_scale="Blues", title="Observation Count by Sky Condition",
            )
            fig.update_layout(xaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')
        elif HAS_HUMIDITY:
            fig = px.scatter(
                df.dropna(subset=["Temperature", "Humidity"]), x="Temperature", y="Humidity",
                color="Location_Type", color_discrete_map=COLORS, template=TEMPLATE,
                title="Temperature vs Humidity by Habitat",
            )
            st.plotly_chart(fig, width='stretch')

    # Correlation matrix across available numeric environmental variables
    num_cols = [c for c in ["Temperature", "Humidity", "Start_Minutes", "Interval_Length"]
                if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True).round(2)
        fig = px.imshow(
            corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            template=TEMPLATE, title="Correlation Matrix — Environmental Variables",
        )
        st.plotly_chart(fig, width='stretch')

    st.markdown("##### 📐 Statistical Significance Tests")
    test_results = run_statistical_tests(df)
    if not test_results:
        st.info("Not enough data in the current filter selection to run statistical tests.")
    else:
        tc1, tc2 = st.columns(2)
        with tc1:
            if "chi_square" in test_results:
                r = test_results["chi_square"]
                sig = "statistically significant" if r["p"] < 0.05 else "not statistically significant"
                st.markdown(
                    f'<div class="stat-box"><b>Chi-Square (Habitat × Watchlist Status)</b><br>'
                    f'χ² = {r["chi2"]}, dof = {r["dof"]}, p = {r["p"]:.4f}<br>'
                    f'The association is <b>{sig}</b> at α = 0.05.</div>',
                    unsafe_allow_html=True,
                )
            if "anova_temp_season" in test_results:
                r = test_results["anova_temp_season"]
                sig = "statistically significant" if r["p"] < 0.05 else "not statistically significant"
                st.markdown(
                    f'<div class="stat-box"><b>ANOVA (Temperature across Season)</b><br>'
                    f'F = {r["F"]}, p = {r["p"]:.4f}<br>'
                    f'Temperature differences across seasons are <b>{sig}</b>.</div>',
                    unsafe_allow_html=True,
                )
        with tc2:
            if "mannwhitney_temp_habitat" in test_results:
                r = test_results["mannwhitney_temp_habitat"]
                sig = "statistically significant" if r["p"] < 0.05 else "not statistically significant"
                st.markdown(
                    f'<div class="stat-box"><b>Mann-Whitney U (Forest vs Grassland Temperature)</b><br>'
                    f'U = {r["U"]}, p = {r["p"]:.4f}<br>'
                    f'The temperature distributions differ <b>{sig}</b>ly between habitats.</div>',
                    unsafe_allow_html=True,
                )
            if "corr_temp_volume" in test_results:
                r = test_results["corr_temp_volume"]
                st.markdown(
                    f'<div class="stat-box"><b>Pearson Correlation (Temperature × Daily Observation Volume)</b><br>'
                    f'r = {r["r"]}, p = {r["p"]:.4f}</div>',
                    unsafe_allow_html=True,
                )

# ---- BIODIVERSITY (NEW) ----------------------------------------------------
with tab_biodiv:
    st.markdown(
        "Shannon and Simpson indices summarize how evenly observations are spread across "
        "species — a park with the same species *count* as another can still score lower "
        "diversity if one species dominates the counts."
    )
    bc1, bc2 = st.columns(2)
    with bc1:
        bio_hab = biodiversity_summary(df, "Location_Type")
        fig = px.bar(
            bio_hab, x="Location_Type", y="Shannon_H", color="Location_Type",
            color_discrete_map=COLORS, template=TEMPLATE, text="Shannon_H",
            title="Shannon Diversity Index (H') by Habitat",
        )
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig, width='stretch')

    with bc2:
        bio_park = biodiversity_summary(df, "Admin_Unit_Code").sort_values("Shannon_H", ascending=False)
        fig = px.bar(
            bio_park, x="Admin_Unit_Code", y="Shannon_H", color="Shannon_H",
            color_continuous_scale="Greens", template=TEMPLATE,
            title="Shannon Diversity Index (H') by Park",
        )
        fig.update_layout(xaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    bc3, bc4 = st.columns(2)
    with bc3:
        heat = df.groupby(["Admin_Unit_Code", "Location_Type"], observed=True).apply(
            lambda g: shannon_index(g["Scientific_Name"].value_counts()), include_groups=False
        ).reset_index(name="Shannon_H")
        heat_pivot = heat.pivot(index="Admin_Unit_Code", columns="Location_Type", values="Shannon_H")
        fig = px.imshow(
            heat_pivot, text_auto=".2f", color_continuous_scale="YlGn", template=TEMPLATE,
            title="Shannon Diversity Heatmap: Park × Habitat", aspect="auto",
        )
        st.plotly_chart(fig, width='stretch')

    with bc4:
        radar_cats = ["Shannon_H", "Simpson_D", "Evenness_E"]
        radar_df = bio_hab.set_index("Location_Type")[radar_cats]
        # normalize each metric 0-1 across habitats for a fair radar comparison
        radar_norm = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min()).replace(0, 1)
        fig = go.Figure()
        for hab in radar_norm.index:
            fig.add_trace(go.Scatterpolar(
                r=radar_norm.loc[hab].values.tolist() + [radar_norm.loc[hab].values[0]],
                theta=radar_cats + [radar_cats[0]], fill="toself", name=hab,
                line_color=COLORS.get(hab, "#555"),
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template=TEMPLATE, title="Biodiversity Profile: Forest vs Grassland (normalized)",
        )
        st.plotly_chart(fig, width='stretch')

    st.dataframe(
        biodiversity_summary(df, "Admin_Unit_Code").sort_values("Shannon_H", ascending=False),
        width='stretch', hide_index=True,
    )

# ---- CONSERVATION -----------------------------------------------------------
with tab_conservation:
    c1, c2 = st.columns(2)
    with c1:
        watch = df[df["PIF_Watchlist_Status"] == True]
        if watch.empty:
            st.info("No PIF Watchlist species in the current filter selection.")
        else:
            watch_counts = (
                watch.groupby(["Common_Name", "Location_Type"]).size()
                .reset_index(name="Observations")
            )
            order = watch_counts.groupby("Common_Name")["Observations"].sum().sort_values().index
            fig = px.bar(
                watch_counts, x="Observations", y="Common_Name", color="Location_Type",
                orientation="h", color_discrete_map=COLORS, template=TEMPLATE,
                category_orders={"Common_Name": list(order)},
                title="PIF Watchlist (At-Risk) Species — Most Observed",
            )
            fig.update_layout(yaxis_title="")
            st.plotly_chart(fig, width='stretch')

    with c2:
        stew = df[df["Regional_Stewardship_Status"] == True]
        if stew.empty:
            st.info("No Regional Stewardship species in the current filter selection.")
        else:
            stew_counts = (
                stew.groupby("Admin_Unit_Code").size().reset_index(name="Observations")
                .sort_values("Observations")
            )
            fig = px.bar(
                stew_counts, x="Admin_Unit_Code", y="Observations", template=TEMPLATE,
                color="Observations", color_continuous_scale="Magenta",
                title="Regional Stewardship Species Sightings by Park",
            )
            fig.update_layout(xaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

    st.markdown(
        '<div class="caveat-box">Wood Thrush accounts for the large majority of at-risk '
        "sightings and is Forest-dominant — conservation attention should weight forest habitat "
        "for this species specifically rather than treating all watchlist species uniformly.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("##### 🌳 Rare Species Intelligence")
    sp_counts = df["Scientific_Name"].value_counts().reset_index()
    sp_counts.columns = ["Scientific_Name", "Observations"]
    name_map = df.drop_duplicates("Scientific_Name").set_index("Scientific_Name")["Common_Name"]
    sp_counts["Common_Name"] = sp_counts["Scientific_Name"].map(name_map)
    hab_map = df.groupby("Scientific_Name")["Location_Type"].agg(lambda x: x.mode().iat[0])
    sp_counts["Location_Type"] = sp_counts["Scientific_Name"].map(hab_map)
    rare_view = sp_counts.sort_values("Observations").head(30)

    rc1, rc2 = st.columns([1.4, 1])
    with rc1:
        fig = px.treemap(
            rare_view, path=["Location_Type", "Common_Name"], values="Observations",
            color="Observations", color_continuous_scale="OrRd_r", template=TEMPLATE,
            title="30 Rarest Species by Observation Count (Treemap)",
        )
        st.plotly_chart(fig, width='stretch')
    with rc2:
        once_seen = sp_counts[sp_counts["Observations"] == 1]
        st.metric("Species Seen Only Once", len(once_seen))
        st.dataframe(
            once_seen[["Common_Name", "Location_Type"]].reset_index(drop=True).head(15),
            width='stretch', hide_index=True,
        )

    st.markdown("##### 🕸️ Species Network — Habitat → Species → Observer")
    top_n_sp = st.slider("Top species to include in network", 5, 15, 8, key="sankey_n")
    top_species_list = df["Common_Name"].value_counts().head(top_n_sp).index.tolist()
    net_df = df[df["Common_Name"].isin(top_species_list)]
    top_observers_list = net_df["Observer"].value_counts().head(6).index.tolist()
    net_df = net_df[net_df["Observer"].isin(top_observers_list)]

    if net_df.empty:
        st.info("Not enough overlapping data to build the species network for this filter selection.")
    else:
        habitats = sorted(net_df["Location_Type"].unique())
        species_nodes = top_species_list
        observer_nodes = top_observers_list
        all_nodes = habitats + species_nodes + observer_nodes
        node_idx = {n: i for i, n in enumerate(all_nodes)}

        link1 = net_df.groupby(["Location_Type", "Common_Name"]).size().reset_index(name="v")
        link2 = net_df.groupby(["Common_Name", "Observer"]).size().reset_index(name="v")

        sources = [node_idx[h] for h in link1["Location_Type"]] + [node_idx[s] for s in link2["Common_Name"]]
        targets = [node_idx[s] for s in link1["Common_Name"]] + [node_idx[o] for o in link2["Observer"]]
        values = link1["v"].tolist() + link2["v"].tolist()
        node_colors = (
            [COLORS.get(h, "#888") for h in habitats]
            + ["#4A9B4E"] * len(species_nodes)
            + ["#6C7A89"] * len(observer_nodes)
        )

        fig = go.Figure(go.Sankey(
            node=dict(label=all_nodes, pad=14, thickness=16, color=node_colors),
            link=dict(source=sources, target=targets, value=values),
        ))
        fig.update_layout(template=TEMPLATE, title="Habitat → Species → Observer Flow", height=500)
        st.plotly_chart(fig, width='stretch')

# ---- ML INSIGHTS (NEW) -----------------------------------------------------
with tab_ml:
    if not SKLEARN_OK:
        st.warning(
            "scikit-learn isn't installed in this environment, so the ML tab is disabled. "
            "Add `scikit-learn` to requirements.txt to enable clustering and prediction."
        )
    else:
        st.markdown("##### 🔵 Bird Activity Clustering (K-Means)")
        st.caption(
            "Groups observations by environmental conditions (temperature, humidity, and/or "
            "time of day) to surface distinct activity regimes — not species clusters."
        )
        k_val = st.slider("Number of clusters", 2, 6, 3, key="kmeans_k")
        cluster_result = run_kmeans_clusters(df, k=k_val)

        if cluster_result is None:
            st.info(
                "Not enough numeric environmental data (need at least Temperature + one more "
                "of Humidity/Start time, and 30+ rows) in the current filter to run clustering."
            )
        else:
            cframe, ccols = cluster_result["frame"], cluster_result["cols"]
            x_col, y_col = ccols[0], ccols[1]
            fig = px.scatter(
                cframe, x=x_col, y=y_col, color="Cluster", template=TEMPLATE,
                opacity=0.7, title=f"Activity Clusters — {x_col} vs {y_col}",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig, width='stretch')

            cluster_summary = cframe.groupby("Cluster")[ccols].mean().round(1)
            cluster_summary["Observations"] = cframe.groupby("Cluster").size()
            st.dataframe(cluster_summary, width='stretch')
            st.caption(
                "Read the table above to interpret each cluster — e.g. the row with the lowest "
                "average Temperature and earliest Start_Minutes is your 'cool-weather, early "
                "morning' activity regime."
            )

        st.markdown("---")
        st.markdown("##### 🌲 Habitat Prediction (Random Forest)")
        st.caption(
            "Predicts Forest vs Grassland from environmental conditions. Trained once on the "
            "full dataset (not the current filter) so the model has enough data to learn from."
        )
        ml_result = train_habitat_model(df_raw)

        if ml_result is None:
            st.info(
                "Not enough usable columns (need Temperature + at least one of Humidity/Sky/Month, "
                "plus 50+ complete rows) to train a habitat prediction model on this dataset."
            )
        else:
            st.markdown(
                f'<div class="stat-box">Held-out test accuracy: <b>{ml_result["accuracy"]*100:.1f}%</b> '
                f'&nbsp;|&nbsp; Weighted F1: <b>{ml_result["f1"]:.2f}</b><br>'
                f'Reported honestly on a held-out split — treat this as a directional signal, '
                f'not a production-grade classifier.</div>',
                unsafe_allow_html=True,
            )

            imp_df = pd.DataFrame(
                {"Feature": list(ml_result["importances"].keys()),
                 "Importance": list(ml_result["importances"].values())}
            ).sort_values("Importance", ascending=True)
            fig = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h", template=TEMPLATE,
                title="What Drives the Prediction? (Feature Importance)",
                color="Importance", color_continuous_scale="Greens",
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

            st.markdown("**Try it — set conditions and predict the habitat:**")
            pc1, pc2, pc3 = st.columns(3)
            input_vals = {}
            if "Temperature" in ml_result["feature_cols"]:
                input_vals["Temperature"] = pc1.slider(
                    "Temperature (°C)", float(df_raw["Temperature"].min()),
                    float(df_raw["Temperature"].max()), float(df_raw["Temperature"].median()),
                )
            if "Humidity" in ml_result["feature_cols"]:
                input_vals["Humidity"] = pc2.slider(
                    "Humidity (%)", float(df_raw["Humidity"].min()),
                    float(df_raw["Humidity"].max()), float(df_raw["Humidity"].median()),
                )
            if "Month" in ml_result["feature_cols"]:
                input_vals["Month"] = pc3.selectbox(
                    "Month", sorted(df_raw["Month"].dropna().unique().astype(int)),
                )
            if "Sky_enc" in ml_result["feature_cols"]:
                sky_choice = pc1.selectbox("Sky condition", sorted(df_raw["Sky"].dropna().unique()))
                input_vals["Sky_enc"] = ml_result["encoders"]["Sky"].transform([sky_choice])[0]

            if st.button("🔮 Predict Habitat", key="predict_btn"):
                x_row = pd.DataFrame([[input_vals[c] for c in ml_result["feature_cols"]]],
                                      columns=ml_result["feature_cols"])
                pred = ml_result["model"].predict(x_row)[0]
                proba = dict(zip(ml_result["model"].classes_, ml_result["model"].predict_proba(x_row)[0]))
                st.success(f"Predicted habitat: **{pred}**")
                st.write({k: f"{v*100:.1f}%" for k, v in proba.items()})

                # Show representative species under similar conditions as a bonus
                if "Temperature" in input_vals:
                    near = df_raw[
                        (df_raw["Location_Type"] == pred)
                        & (df_raw["Temperature"].between(input_vals["Temperature"] - 3, input_vals["Temperature"] + 3))
                    ]
                    if not near.empty:
                        top3 = near["Common_Name"].value_counts().head(3).index.tolist()
                        st.caption(f"Commonly observed under similar conditions: {', '.join(top3)}")

# ---- OBSERVERS --------------------------------------------------------------
with tab_observers:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        obs_counts = df["Observer"].value_counts().reset_index()
        obs_counts.columns = ["Observer", "Observations"]
        fig = px.bar(
            obs_counts.sort_values("Observations"), x="Observations", y="Observer", orientation="h",
            template=TEMPLATE, color="Observations", color_continuous_scale="Purples",
            title="Observers by Record Count",
        )
        fig.update_layout(yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with c2:
        st.markdown(
            '<div class="caveat-box">Only a handful of observers contributed the vast majority '
            "of records in this dataset. Patterns tied to timing, location, or method may partly "
            "reflect individual observer habits rather than pure bird behavior.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("##### 🏆 Observer Leaderboard")
    rare_set = set(df_raw["Scientific_Name"].value_counts().pipe(lambda s: s[s <= 3]).index)
    leaderboard = df.groupby("Observer").agg(
        Observations=("Common_Name", "size"),
        Unique_Species=("Scientific_Name", "nunique"),
        Visits=("Visit", "nunique") if "Visit" in df.columns else ("Common_Name", "size"),
    ).reset_index()
    leaderboard["Rare_Species_Found"] = df[df["Scientific_Name"].isin(rare_set)].groupby("Observer")[
        "Scientific_Name"
    ].nunique().reindex(leaderboard["Observer"]).fillna(0).astype(int).values
    leaderboard["Consistency"] = (leaderboard["Observations"] / leaderboard["Visits"].replace(0, 1)).round(1)

    # Composite score: unique species found weighted highest, then rare finds, then volume
    for col in ["Unique_Species", "Rare_Species_Found", "Observations"]:
        rng_ = leaderboard[col].max() - leaderboard[col].min()
        leaderboard[f"{col}_norm"] = (leaderboard[col] - leaderboard[col].min()) / rng_ if rng_ > 0 else 0.0
    leaderboard["Score"] = (
        50 * leaderboard["Unique_Species_norm"]
        + 30 * leaderboard["Rare_Species_Found_norm"]
        + 20 * leaderboard["Observations_norm"]
    ).round(1)
    leaderboard = leaderboard.sort_values("Score", ascending=False).reset_index(drop=True)

    lb_display = leaderboard[["Observer", "Score", "Unique_Species", "Rare_Species_Found",
                               "Observations", "Consistency"]].head(10)
    st.dataframe(lb_display, width='stretch', hide_index=True)

    top5 = leaderboard.head(5)
    if len(top5) >= 3:
        radar_metrics = ["Unique_Species_norm", "Rare_Species_Found_norm", "Observations_norm"]
        fig = go.Figure()
        for _, row in top5.iterrows():
            vals = row[radar_metrics].tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=["Unique species", "Rare species found", "Observation volume", "Unique species"],
                fill="toself", name=row["Observer"],
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template=TEMPLATE, title="Top 5 Observers — Normalized Performance Radar",
        )
        st.plotly_chart(fig, width='stretch')

# ──────────────────────────────────────────────────────────────────────────
# FOOTER — DATA EXPORT & ABOUT
# ──────────────────────────────────────────────────────────────────────────
st.markdown("---")
f1, f2 = st.columns([1, 2])
with f1:
    st.download_button(
        "⬇️ Download filtered data (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="bird_observations_filtered.csv",
        mime="text/csv",
        width='stretch',
    )
with f2:
    st.caption(
        "**About this project** — End-to-end analytics pipeline: raw multi-sheet Excel survey "
        "data → cleaned & consolidated dataset → SQLite storage → exploratory analysis across "
        "temporal, spatial, species, environmental, behavioral, and conservation dimensions → "
        "biodiversity indices, statistical hypothesis testing, and ML-based clustering/prediction "
        "→ this interactive Streamlit dashboard. Built with Python, Pandas, SQLite, Scikit-learn, "
        "SciPy, and Plotly."
    )