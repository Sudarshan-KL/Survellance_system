from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="IDSP Karnataka Surveillance Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


BRAND = {
    "name": "Sentinel IDSP",
    "tagline": "Karnataka Public Health Intelligence",
    "primary": "#0B3C5D",
    "secondary": "#1D7874",
    "accent": "#E0A458",
    "support": "#2E86AB",
    "danger": "#C94747",
    "bg_soft": "#F4F7FB",
    "card": "#FFFFFF",
    "ink": "#102A43",
    "ink_soft": "#486581",
    "grid": "rgba(130,149,167,0.18)",
    "sidebar_a": "#0F2D40",
    "sidebar_b": "#123A50",
    "side_text": "#F0F4F8",
    "stroke_soft": "#E6EBF1",
    "ok": "#2F9E73",
    "warn": "#E0A458",
    "high": "#D67A2E",
    "critical": "#C94747",
}

COLOR_ALERT = {
    "Normal": BRAND["ok"],
    "Yellow": BRAND["warn"],
    "Orange": BRAND["high"],
    "Red": BRAND["critical"],
}
ALERT_ORDER = ["Normal", "Yellow", "Orange", "Red"]
ALERT_SCORE = {"Normal": 0, "Yellow": 1, "Orange": 2, "Red": 3}
ATTACK_RISK_FRAC = {
    "COVID-19": 1.00,
    "Dengue": 0.75,
    "Malaria": 0.70,
    "Diarrhea": 0.85,
    "ARI": 0.80,
    "TB": 0.35,
    "Measles": 0.25,
}
FACILITY_OFFSETS = {
    "PHC1": (-0.04, -0.02),
    "PHC2": (0.04, -0.02),
    "CHC": (-0.03, 0.03),
    "District Hospital": (0.03, 0.03),
}


def inject_global_styles() -> None:
    st.markdown(
        f"""
        <style>
            :root {{
                --brand-primary: {BRAND["primary"]};
                --brand-secondary: {BRAND["secondary"]};
                --brand-accent: {BRAND["accent"]};
                --brand-bg: {BRAND["bg_soft"]};
                --brand-ink: {BRAND["ink"]};
            }}
            .stApp {{
                background:
                    radial-gradient(1200px 400px at 10% -10%, rgba(29,120,116,0.10), transparent 55%),
                    radial-gradient(900px 300px at 100% 0%, rgba(11,60,93,0.08), transparent 50%),
                    {BRAND["bg_soft"]};
            }}
            [data-testid="stAppViewContainer"] {{
                background:
                    radial-gradient(1200px 400px at 10% -10%, rgba(29,120,116,0.10), transparent 55%),
                    radial-gradient(900px 300px at 100% 0%, rgba(11,60,93,0.08), transparent 50%),
                    {BRAND["bg_soft"]} !important;
            }}
            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 1.5rem;
                max-width: 1360px;
            }}
            .brand-wrap {{
                background: linear-gradient(120deg, {BRAND["primary"]} 0%, {BRAND["secondary"]} 70%);
                border-radius: 16px;
                padding: 20px 24px;
                color: #fff;
                box-shadow: 0 10px 24px rgba(11,60,93,0.24);
                margin-bottom: 14px;
            }}
            .brand-title {{
                font-size: 1.52rem;
                font-weight: 750;
                letter-spacing: 0.2px;
                margin: 0;
            }}
            .brand-sub {{
                font-size: 0.95rem;
                opacity: 0.92;
                margin-top: 6px;
            }}
            .brand-chip {{
                display: inline-block;
                margin-right: 8px;
                margin-top: 12px;
                padding: 6px 10px;
                background: rgba(255,255,255,0.16);
                border: 1px solid rgba(255,255,255,0.32);
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 600;
            }}
            .kpi-card {{
                background: {BRAND["card"]};
                border: 1px solid #E6EBF1;
                border-left: 4px solid {BRAND["secondary"]};
                border-radius: 12px;
                padding: 14px 14px 12px 14px;
                box-shadow: 0 6px 14px rgba(16,42,67,0.06);
                min-height: 88px;
            }}
            .kpi-label {{
                color: {BRAND["ink_soft"]};
                font-size: 0.78rem;
                margin-bottom: 8px;
                text-transform: uppercase;
                letter-spacing: 0.35px;
                font-weight: 700;
            }}
            .kpi-value {{
                color: {BRAND["ink"]};
                font-size: 1.45rem;
                font-weight: 780;
                line-height: 1.1;
            }}
            .section-card {{
                background: #fff;
                border: 1px solid {BRAND["stroke_soft"]};
                border-radius: 14px;
                padding: 12px 12px 8px 12px;
                box-shadow: 0 5px 12px rgba(16,42,67,0.05);
            }}
            div[data-testid="stSidebar"] {{
                background: linear-gradient(180deg, {BRAND["sidebar_a"]} 0%, {BRAND["sidebar_b"]} 100%);
            }}
            div[data-testid="stSidebar"] * {{
                color: {BRAND["side_text"]};
            }}
            [data-testid="stSidebarNav"] {{
                background: transparent !important;
            }}
            div[data-testid="stSidebar"] .stSelectbox label,
            div[data-testid="stSidebar"] .stMultiSelect label,
            div[data-testid="stSidebar"] .stSlider label,
            div[data-testid="stSidebar"] .stRadio label {{
                font-weight: 700;
                letter-spacing: 0.25px;
            }}
            /* Inputs */
            div[data-testid="stSidebar"] [data-baseweb="select"] > div,
            div[data-testid="stSidebar"] [data-baseweb="input"] > div {{
                background: rgba(255,255,255,0.10) !important;
                border: 1px solid rgba(255,255,255,0.28) !important;
                border-radius: 10px !important;
            }}
            div[data-testid="stSidebar"] [data-baseweb="select"] span,
            div[data-testid="stSidebar"] [data-baseweb="input"] input {{
                color: {BRAND["side_text"]} !important;
            }}
            /* Multiselect tags/chips */
            div[data-testid="stSidebar"] [data-baseweb="tag"] {{
                background: {BRAND["secondary"]} !important;
                border-color: {BRAND["secondary"]} !important;
                color: #ffffff !important;
            }}
            div[data-testid="stSidebar"] [data-baseweb="tag"] * {{
                color: #ffffff !important;
            }}
            /* Slider rails/handles */
            div[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="slider"] {{
                background: {BRAND["accent"]} !important;
                border-color: {BRAND["accent"]} !important;
            }}
            div[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div:nth-child(1) {{
                background: rgba(255,255,255,0.25) !important;
            }}
            div[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div:nth-child(2) {{
                background: {BRAND["accent"]} !important;
            }}
            .sidebar-brand {{
                background: rgba(255,255,255,0.08);
                border: 1px solid rgba(255,255,255,0.16);
                border-radius: 12px;
                padding: 12px;
                margin-bottom: 12px;
            }}
            .sidebar-brand-title {{
                font-size: 1.03rem;
                font-weight: 800;
                margin-bottom: 4px;
            }}
            .sidebar-brand-sub {{
                font-size: 0.8rem;
                opacity: 0.9;
            }}
            /* Reduce gray overlay dominance when sidebar is open on narrow screens */
            [data-testid="stSidebarOverlay"] {{
                background: rgba(16, 42, 67, 0.18) !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(district_f: pd.DataFrame) -> None:
    total_weeks = district_f["week"].nunique() if not district_f.empty else 0
    total_districts = district_f["district"].nunique() if not district_f.empty else 0
    st.markdown(
        f"""
        <div class="brand-wrap">
          <p class="brand-title">{BRAND["name"]}</p>
          <div class="brand-sub">{BRAND["tagline"]}</div>
          <span class="brand-chip">IDSP-Aligned</span>
          <span class="brand-chip">{total_districts} Districts Active</span>
          <span class="brand-chip">{total_weeks} Epidemiological Weeks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str) -> str:
    return f"""
    <div class="kpi-card">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
    </div>
    """


def apply_plot_style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Source Sans Pro, sans-serif", color=BRAND["ink"]),
        colorway=[BRAND["secondary"], BRAND["primary"], BRAND["accent"], BRAND["support"], BRAND["danger"]],
    )
    fig.update_xaxes(showgrid=True, gridcolor=BRAND["grid"])
    fig.update_yaxes(showgrid=True, gridcolor=BRAND["grid"])
    return fig


def apply_map_style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Source Sans Pro, sans-serif", color=BRAND["ink"]),
    )
    return fig


def normalize_district_name(name: object) -> str:
    if pd.isna(name):
        return ""
    aliases = {
        "bangalore": "bengaluru",
        "bangalore urban": "bengaluru",
        "bangalore rural": "bengaluru rural",
        "bengaluru urban": "bengaluru",
        "bagalkot": "bagalkote",
        "belgaum": "belagavi",
        "bellary": "ballari",
        "gulbarga": "kalaburagi",
        "bijapur": "vijayapura",
        "chikmagalur": "chikkamagaluru",
        "shimoga": "shivamogga",
        "chamarajanagara": "chamarajanagar",
        "mysuru": "mysore",
        "tumakuru": "tumkur",
    }
    value = str(name).strip().lower()
    value = " ".join(value.replace("&", " and ").split())
    value = aliases.get(value, value)
    return value.title()


@st.cache_data(show_spinner=False)
def load_data(base_dir: str = ".") -> Dict[str, pd.DataFrame]:
    root = Path(base_dir)
    geo_path = root / "karnataka_districts_with_population.geojson"
    facility_path = root / "karnataka_surveillance_52w_facility.csv"
    district_path = root / "karnataka_surveillance_52w_district.csv"
    alerts_path = root / "karnataka_surveillance_52w_alerts.csv"

    if not geo_path.exists():
        raise FileNotFoundError(f"Missing file: {geo_path}")
    if not facility_path.exists():
        raise FileNotFoundError(f"Missing file: {facility_path}")
    if not district_path.exists():
        raise FileNotFoundError(f"Missing file: {district_path}")
    if not alerts_path.exists():
        raise FileNotFoundError(f"Missing file: {alerts_path}")

    geo = gpd.read_file(geo_path)
    facility = pd.read_csv(facility_path, parse_dates=["week"])
    district = pd.read_csv(district_path, parse_dates=["week"])
    alerts = pd.read_csv(alerts_path, parse_dates=["week"])

    for df in [geo, facility, district, alerts]:
        if "district" in df.columns:
            df["district"] = df["district"].map(normalize_district_name)

    if geo.crs is None:
        geo = geo.set_crs(epsg=4326)
    else:
        geo = geo.to_crs(epsg=4326)

    for col in ["cases", "deaths"]:
        if col in facility.columns:
            facility[col] = pd.to_numeric(facility[col], errors="coerce").fillna(0).clip(lower=0).astype(int)
        if col in district.columns:
            district[col] = pd.to_numeric(district[col], errors="coerce").fillna(0).clip(lower=0).astype(int)
        if col in alerts.columns:
            alerts[col] = pd.to_numeric(alerts[col], errors="coerce").fillna(0).clip(lower=0).astype(int)

    population = geo[["district", "total_population"]].copy()
    population["total_population"] = pd.to_numeric(population["total_population"], errors="coerce")

    district = district.merge(population, on="district", how="left", validate="many_to_one")
    facility = facility.merge(population, on="district", how="left", validate="many_to_one")

    return {
        "geo": geo,
        "facility": facility,
        "district": district,
        "alerts": alerts,
        "geojson": json.loads(geo.to_json()),
    }


def apply_filters(
    facility: pd.DataFrame,
    district: pd.DataFrame,
    alerts: pd.DataFrame,
    diseases: List[str],
    district_choice: str,
    week_range: Tuple[pd.Timestamp, pd.Timestamp],
    facilities: List[str],
    alert_levels: List[str],
) -> Dict[str, pd.DataFrame]:
    start_week, end_week = week_range

    mask_common = (
        (district["week"] >= start_week) & (district["week"] <= end_week) & (district["disease"].isin(diseases))
    )
    district_f = district[mask_common].copy()
    if district_choice != "All":
        district_f = district_f[district_f["district"] == district_choice].copy()

    facility_f = facility[
        (facility["week"] >= start_week)
        & (facility["week"] <= end_week)
        & (facility["disease"].isin(diseases))
        & (facility["facility"].isin(facilities))
    ].copy()
    if district_choice != "All":
        facility_f = facility_f[facility_f["district"] == district_choice].copy()

    alerts_f = alerts[
        (alerts["week"] >= start_week)
        & (alerts["week"] <= end_week)
        & (alerts["disease"].isin(diseases))
        & (alerts["alert_level"].isin(alert_levels))
    ].copy()
    if district_choice != "All":
        alerts_f = alerts_f[alerts_f["district"] == district_choice].copy()

    return {"facility": facility_f, "district": district_f, "alerts": alerts_f}


def add_epi_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["total_population"] = pd.to_numeric(out["total_population"], errors="coerce").fillna(0)
    out["incidence_rate"] = np.where(
        out["total_population"] > 0, (out["cases"] / out["total_population"]) * 100000.0, 0.0
    )
    out["population_at_risk"] = out["disease"].map(ATTACK_RISK_FRAC).fillna(0.8) * out["total_population"]
    out["attack_rate"] = np.where(
        out["population_at_risk"] > 0, (out["cases"] / out["population_at_risk"]) * 100.0, 0.0
    )
    out["cfr"] = np.where(out["cases"] > 0, (out["deaths"] / out["cases"]) * 100.0, 0.0)
    return out


def render_kpis(district_f: pd.DataFrame, alerts_f: pd.DataFrame) -> None:
    metric_df = add_epi_metrics(district_f)
    total_cases = int(metric_df["cases"].sum())
    total_deaths = int(metric_df["deaths"].sum())
    avg_incidence = float(metric_df["incidence_rate"].mean()) if not metric_df.empty else 0.0
    active_alerts = int((alerts_f["alert_level"] != "Normal").sum())

    if metric_df.empty:
        highest_risk = "N/A"
    else:
        risk = metric_df.groupby("district", as_index=False)["incidence_rate"].mean()
        highest_risk = risk.sort_values("incidence_rate", ascending=False).iloc[0]["district"]

    cols = st.columns(5, gap="small")
    cols[0].markdown(_kpi_card("Total Cases", f"{total_cases:,}"), unsafe_allow_html=True)
    cols[1].markdown(_kpi_card("Total Deaths", f"{total_deaths:,}"), unsafe_allow_html=True)
    cols[2].markdown(_kpi_card("Avg Incidence /100k", f"{avg_incidence:,.2f}"), unsafe_allow_html=True)
    cols[3].markdown(_kpi_card("Active Alerts", f"{active_alerts:,}"), unsafe_allow_html=True)
    cols[4].markdown(_kpi_card("Highest Risk District", highest_risk), unsafe_allow_html=True)


def render_epidemic_curve(district_f: pd.DataFrame, alerts_f: pd.DataFrame, show_control_limits: bool, show_ears: bool) -> None:
    st.subheader("Section 1 - Epidemic Curve")
    if district_f.empty:
        st.info("No data available for the selected filters.")
        return

    series = (
        district_f.groupby("week", as_index=False)[["cases", "deaths"]]
        .sum()
        .sort_values("week")
    )
    series["ma_5"] = series["cases"].rolling(5, min_periods=2).mean()
    rolling_std = series["cases"].rolling(5, min_periods=2).std().fillna(0.0)
    series["ucl"] = series["ma_5"] + 2.0 * rolling_std
    series["ears_mean"] = series["cases"].shift(1).rolling(7, min_periods=3).mean()
    ears_std = series["cases"].shift(1).rolling(7, min_periods=3).std().replace(0, np.nan)
    series["ears_z"] = ((series["cases"] - series["ears_mean"]) / ears_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    red_weeks = (
        alerts_f[alerts_f["alert_level"] == "Red"]["week"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=series["week"],
            y=series["cases"],
            name="Weekly Cases",
            marker_color=BRAND["support"],
            hovertemplate="Week=%{x|%Y-%m-%d}<br>Cases=%{y:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series["week"],
            y=series["ma_5"],
            mode="lines",
            name="Moving Average (5w)",
            line=dict(color=BRAND["secondary"], width=3),
            hovertemplate="MA=%{y:.2f}<extra></extra>",
        )
    )

    if show_control_limits:
        fig.add_trace(
            go.Scatter(
                x=series["week"],
                y=series["ucl"],
                mode="lines",
                name="Upper Control Limit",
                line=dict(color=BRAND["critical"], width=2, dash="dash"),
                hovertemplate="UCL=%{y:.2f}<extra></extra>",
            )
        )

    for wk in red_weeks:
        fig.add_vrect(
            x0=wk - pd.Timedelta(days=3),
            x1=wk + pd.Timedelta(days=3),
            fillcolor="rgba(201, 71, 71, 0.15)",
            line_width=0,
        )

    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.02, x=0.01),
        xaxis_title="Week",
        yaxis_title="Cases",
    )

    fig = apply_plot_style(fig)
    if show_ears:
        fig_ears = px.line(series, x="week", y="ears_z", title="EARS C1 Z-Score")
        fig_ears.add_hline(y=3.0, line_dash="dash", line_color=BRAND["critical"])
        fig_ears.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
        fig_ears = apply_plot_style(fig_ears)
        st.plotly_chart(fig, use_container_width=True)
        st.plotly_chart(fig_ears, use_container_width=True)
    else:
        st.plotly_chart(fig, use_container_width=True)


def render_alert_panel(alerts_f: pd.DataFrame) -> None:
    st.subheader("Section 2 - Alert Panel")
    if alerts_f.empty:
        st.info("No alerts for selected filters.")
        return

    latest_week = alerts_f["week"].max()
    recent_cut = latest_week - pd.Timedelta(weeks=3)
    recent = alerts_f[alerts_f["week"] >= recent_cut].copy()
    recent["severity_rank"] = recent["alert_level"].map(ALERT_SCORE).fillna(0).astype(int)
    recent = recent.sort_values(["severity_rank", "week"], ascending=[False, False])

    display_cols = [c for c in [
        "week", "district", "disease", "cases", "deaths", "alert_level",
        "alert_moving_avg", "alert_ears_c1", "alert_cusum"
    ] if c in recent.columns]

    styled = recent[display_cols].style.apply(
        lambda row: [f"background-color: {COLOR_ALERT.get(row['alert_level'], BRAND['card'])}; color: {BRAND['ink']}"] * len(row),
        axis=1,
    )
    st.dataframe(styled, use_container_width=True, height=320)


def render_choropleth(
    geojson: Dict,
    district_f: pd.DataFrame,
    alerts_f: pd.DataFrame,
    color_by: str = "Incidence Rate",
) -> None:
    st.subheader("Section 3 - Choropleth Map")
    if district_f.empty:
        st.info("No map data for selected filters.")
        return

    severity_map = {"Normal": 0, "Yellow": 1, "Orange": 2, "Red": 3}
    severity_label_map = {0: "Normal", 1: "Yellow", 2: "Orange", 3: "Red"}
    selected_week = alerts_f["week"].max() if not alerts_f.empty else district_f["week"].max()
    selected_diseases = sorted(alerts_f["disease"].dropna().unique().tolist()) if "disease" in alerts_f.columns else []
    if not selected_diseases and "disease" in district_f.columns:
        selected_diseases = sorted(district_f["disease"].dropna().unique().tolist())

    alerts_selected = alerts_f.copy()
    if "week" in alerts_selected.columns:
        alerts_selected = alerts_selected[alerts_selected["week"] == selected_week].copy()
    if selected_diseases and "disease" in alerts_selected.columns:
        alerts_selected = alerts_selected[alerts_selected["disease"].isin(selected_diseases)].copy()

    district_selected = district_f.copy()
    if "week" in district_selected.columns:
        district_selected = district_selected[district_selected["week"] == selected_week].copy()
    if selected_diseases and "disease" in district_selected.columns:
        district_selected = district_selected[district_selected["disease"].isin(selected_diseases)].copy()

    cases_by_district = (
        district_selected.groupby("district", as_index=False)
        .agg(cases=("cases", "sum"))
    )
    incidence_by_district = add_epi_metrics(district_selected)
    incidence_by_district = (
        incidence_by_district.groupby("district", as_index=False)
        .agg(
            cases=("cases", "sum"),
            total_population=("total_population", "max"),
        )
    )
    incidence_by_district["incidence_rate"] = np.where(
        incidence_by_district["total_population"] > 0,
        (incidence_by_district["cases"] / incidence_by_district["total_population"]) * 100000.0,
        0.0,
    )

    if alerts_selected.empty:
        alert_by_district = pd.DataFrame({"district": cases_by_district["district"], "alert_severity": 0})
    else:
        alerts_selected["alert_severity"] = alerts_selected["alert_level"].map(severity_map).fillna(0).astype(int)
        alert_by_district = (
            alerts_selected.groupby("district", as_index=False)["alert_severity"]
            .max()
        )

    alert_by_district["alert_level"] = alert_by_district["alert_severity"].map(severity_label_map).fillna("Normal")

    geo_gdf = gpd.GeoDataFrame.from_features(geojson["features"], crs="EPSG:4326")
    geo_gdf["district"] = geo_gdf["district"].map(normalize_district_name)
    alert_by_district["district"] = alert_by_district["district"].map(normalize_district_name)
    cases_by_district["district"] = cases_by_district["district"].map(normalize_district_name)

    merged = geo_gdf[["district", "geometry"]].merge(
        alert_by_district[["district", "alert_severity", "alert_level"]],
        on="district",
        how="left",
    )
    merged = merged.merge(cases_by_district, on="district", how="left")
    merged = merged.merge(
        incidence_by_district[["district", "incidence_rate", "total_population"]],
        on="district",
        how="left",
    )
    null_alert_count = int(merged["alert_level"].isna().sum())
    merged["alert_severity"] = merged["alert_severity"].fillna(0).astype(int)
    merged["alert_level"] = merged["alert_level"].fillna("Normal")
    merged["cases"] = merged["cases"].fillna(0).astype(int)
    merged["incidence_rate"] = merged["incidence_rate"].fillna(0.0)
    merged["total_population"] = merged["total_population"].fillna(0).astype(int)

    geo_districts = set(geo_gdf["district"].dropna().astype(str).tolist())
    data_districts = set(alert_by_district["district"].dropna().astype(str).tolist())
    missing_in_geo = sorted(data_districts - geo_districts)
    missing_in_data = sorted(geo_districts - data_districts)

    print(f"[choropleth-debug] week={pd.Timestamp(selected_week).date() if pd.notna(selected_week) else 'NA'}")
    print(f"[choropleth-debug] diseases={selected_diseases}")
    print(f"[choropleth-debug] unique_alert_levels={sorted(alerts_selected['alert_level'].dropna().unique().tolist()) if not alerts_selected.empty else ['Normal']}")
    print(f"[choropleth-debug] districts_after_merge={len(merged)}")
    print(f"[choropleth-debug] null_alert_values={null_alert_count}")
    if missing_in_geo:
        print(f"[choropleth-debug] missing_in_geo={missing_in_geo}")
    if missing_in_data:
        print(f"[choropleth-debug] missing_in_alert_data={missing_in_data}")

    discrete_alert_scale = [
        (0.00, "lightgray"), (0.2499, "lightgray"),
        (0.25, "yellow"), (0.4999, "yellow"),
        (0.50, "orange"), (0.7499, "orange"),
        (0.75, "red"), (1.00, "red"),
    ]

    if color_by == "Alert Severity":
        fig = px.choropleth_mapbox(
            merged,
            geojson=geojson,
            locations="district",
            featureidkey="properties.district",
            color="alert_level",
            category_orders={"alert_level": ALERT_ORDER},
            color_discrete_map=COLOR_ALERT,
            mapbox_style="carto-positron",
            zoom=5.7,
            center={"lat": 15.3173, "lon": 75.7139},
            opacity=0.72,
            hover_data={
                "district": True,
                "cases": ":,",
                "incidence_rate": ":.1f",
                "alert_level": True,
            },
        )
        fig.update_traces(
            marker_line_color="#324A5F",
            marker_line_width=0.8,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Cases: %{customdata[1]:,}<br>"
                "Incidence /100k: %{customdata[2]:.1f}<br>"
                "Map color: %{customdata[3]} Alert<extra></extra>"
            ),
        )
        fig.update_layout(
            height=460,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(title="Alert Level", orientation="v", y=0.98, x=0.99, xanchor="right"),
        )
    else:
        fig = px.choropleth_mapbox(
            merged,
            geojson=geojson,
            locations="district",
            featureidkey="properties.district",
            color="incidence_rate",
            color_continuous_scale="YlOrRd",
            mapbox_style="carto-positron",
            zoom=5.7,
            center={"lat": 15.3173, "lon": 75.7139},
            opacity=0.72,
            hover_data={
                "district": True,
                "cases": ":,",
                "incidence_rate": ":.1f",
                "alert_level": True,
            },
        )
        fig.update_traces(
            marker_line_color="#324A5F",
            marker_line_width=0.8,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Cases: %{customdata[1]:,}<br>"
                "Map color: %{customdata[2]:.1f} incidence /100k<br>"
                "Highest alert: %{customdata[3]}<extra></extra>"
            ),
        )
        fig.update_layout(
            height=460,
            margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_colorbar=dict(title="Incidence /100k", len=0.7),
        )
    fig = apply_map_style(fig)
    st.plotly_chart(fig, use_container_width=True)


def render_facility_map(
    geo: gpd.GeoDataFrame,
    facility_f: pd.DataFrame,
    alerts_f: pd.DataFrame,
    show_heatmap: bool,
) -> None:
    st.subheader("Section 4 - Facility Heatmap")
    if facility_f.empty:
        st.info("No facility data for selected filters.")
        return

    fac_detail = (
        facility_f.groupby(["district", "facility"], as_index=False)[["cases", "deaths"]]
        .sum()
    )
    fac_agg = (
        fac_detail.groupby("district", as_index=False)
        .agg(
            cases=("cases", "sum"),
            deaths=("deaths", "sum"),
            reporting_facilities=("facility", "nunique"),
            peak_facility_cases=("cases", "max"),
        )
    )
    peak_idx = fac_detail.groupby("district")["cases"].idxmax()
    peak_fac = fac_detail.loc[peak_idx, ["district", "facility", "cases"]].rename(
        columns={"facility": "peak_facility", "cases": "peak_facility_cases_check"}
    )
    fac_agg = fac_agg.merge(peak_fac, on="district", how="left")
    fac_agg["cases_per_facility"] = np.where(
        fac_agg["reporting_facilities"] > 0,
        fac_agg["cases"] / fac_agg["reporting_facilities"],
        0.0,
    )
    fac_agg["top_facility_share"] = np.where(
        fac_agg["cases"] > 0,
        (fac_agg["peak_facility_cases"] / fac_agg["cases"]) * 100.0,
        0.0,
    )
    fac_agg["peak_facility"] = fac_agg["peak_facility"].fillna("N/A")

    geo_map = geo[["district", "geometry"]].copy().to_crs(epsg=4326)
    geojson = json.loads(geo_map.to_json())
    merged = geo_map.merge(fac_agg, on="district", how="left")
    merged["cases"] = merged["cases"].fillna(0).astype(int)
    merged["deaths"] = merged["deaths"].fillna(0).astype(int)
    merged["reporting_facilities"] = merged["reporting_facilities"].fillna(0).astype(int)
    merged["peak_facility_cases"] = merged["peak_facility_cases"].fillna(0).astype(int)
    merged["cases_per_facility"] = merged["cases_per_facility"].fillna(0.0)
    merged["top_facility_share"] = merged["top_facility_share"].fillna(0.0)
    merged["peak_facility"] = merged["peak_facility"].fillna("N/A")

    color_col = "cases" if show_heatmap else "peak_facility_cases"
    color_label = "Total Facility Cases" if show_heatmap else "Peak Facility Cases"

    fig = px.choropleth_mapbox(
        merged,
        geojson=geojson,
        locations="district",
        featureidkey="properties.district",
        color=color_col,
        color_continuous_scale="YlOrRd",
        mapbox_style="carto-positron",
        zoom=5.6,
        center={"lat": 15.3173, "lon": 75.7139},
        opacity=0.72,
        hover_data={
            "district": True,
            "cases": ":,",
            "deaths": ":,",
            "peak_facility": True,
            "peak_facility_cases": ":,",
            "cases_per_facility": ":.1f",
            "top_facility_share": ":.1f",
        },
    )
    fig.update_traces(
        marker_line_color="#324A5F",
        marker_line_width=0.8,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Cases: %{customdata[1]:,}<br>"
            "Deaths: %{customdata[2]:,}<br>"
            "Peak facility: %{customdata[3]}<br>"
            "Peak facility cases: %{customdata[4]:,}<br>"
            "Avg cases per facility: %{customdata[5]:.1f}<br>"
            "Top facility share: %{customdata[6]:.1f}%<extra></extra>"
        ),
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=460,
        coloraxis_colorbar=dict(title=color_label, len=0.7),
    )
    fig = apply_map_style(fig)
    st.plotly_chart(fig, use_container_width=True)


def render_metrics_export(district_f: pd.DataFrame, alerts_f: pd.DataFrame) -> None:
    st.subheader("Section 5 - Metrics & Export")
    if district_f.empty:
        st.info("No metrics available for selected filters.")
        return

    metrics = add_epi_metrics(district_f)
    sev = (
        alerts_f.groupby(["week", "district", "disease"], as_index=False)["alert_level"]
        .apply(lambda s: sorted(s, key=lambda x: ALERT_SCORE.get(x, 0), reverse=True)[0] if len(s) else "Normal")
    )
    p_form = metrics.merge(sev, on=["week", "district", "disease"], how="left")
    p_form["alert_level"] = p_form["alert_level"].fillna("Normal")

    view = (
        p_form.groupby(["week", "district", "disease"], as_index=False)
        .agg(
            cases=("cases", "sum"),
            deaths=("deaths", "sum"),
            incidence_rate=("incidence_rate", "mean"),
            attack_rate=("attack_rate", "mean"),
            cfr=("cfr", "mean"),
            alert_level=("alert_level", lambda s: sorted(s, key=lambda x: ALERT_SCORE.get(x, 0), reverse=True)[0]),
        )
        .sort_values(["week", "district", "disease"])
    )
    st.dataframe(
        view.style.format({"incidence_rate": "{:.2f}", "attack_rate": "{:.3f}", "cfr": "{:.2f}"}),
        use_container_width=True,
        height=320,
    )

    csv_data = view.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Weekly IDSP P-form CSV",
        data=csv_data,
        file_name="idsp_weekly_p_form_export.csv",
        mime="text/csv",
    )


def main() -> None:
    inject_global_styles()

    try:
        data = load_data(".")
    except Exception as exc:
        st.error(f"Failed to load data: {exc}")
        st.stop()

    geo = data["geo"]
    facility = data["facility"]
    district = data["district"]
    alerts = data["alerts"]
    geojson = data["geojson"]

    all_diseases = sorted(district["disease"].dropna().unique().tolist())
    all_districts = sorted(district["district"].dropna().unique().tolist())
    all_facilities = sorted(facility["facility"].dropna().unique().tolist())
    all_alert_levels = ALERT_ORDER
    all_weeks = sorted(district["week"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="sidebar-brand-title">{BRAND["name"]}</div>
              <div class="sidebar-brand-sub">{BRAND["tagline"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.header("Control Tower")
        diseases = st.multiselect("Disease", options=all_diseases, default=all_diseases)
        district_choice = st.selectbox("District", options=["All"] + all_districts, index=0)
        week_range = st.select_slider(
            "Week Range",
            options=all_weeks,
            value=(all_weeks[0], all_weeks[-1]),
            format_func=lambda x: pd.Timestamp(x).strftime("%Y-%m-%d"),
        )
        facilities_sel = st.multiselect("Facility", options=all_facilities, default=all_facilities)
        alert_levels_sel = st.multiselect("Alert Level", options=all_alert_levels, default=all_alert_levels)
        show_control_limits = st.toggle("Show control limits", value=True)
        show_ears = st.toggle("Show EARS z-score", value=False)
        map_color_by = st.radio("Choropleth Color", options=["Incidence Rate", "Alert Severity"], index=0)
        show_heatmap = st.toggle("Facility heatmap overlay", value=False)

    if not diseases:
        st.warning("Select at least one disease.")
        st.stop()
    if not facilities_sel:
        st.warning("Select at least one facility.")
        st.stop()
    if not alert_levels_sel:
        st.warning("Select at least one alert level.")
        st.stop()

    filtered = apply_filters(
        facility=facility,
        district=district,
        alerts=alerts,
        diseases=diseases,
        district_choice=district_choice,
        week_range=(pd.Timestamp(week_range[0]), pd.Timestamp(week_range[1])),
        facilities=facilities_sel,
        alert_levels=alert_levels_sel,
    )

    render_brand_header(filtered["district"])
    render_kpis(filtered["district"], filtered["alerts"])

    tab1, tab2, tab3 = st.tabs(["Surveillance Signals", "Geospatial Intelligence", "Metrics & Export"])
    with tab1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        col_left, col_right = st.columns([1.65, 1.0], gap="large")
        with col_left:
            render_epidemic_curve(filtered["district"], filtered["alerts"], show_control_limits, show_ears)
        with col_right:
            render_alert_panel(filtered["alerts"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        col_map1, col_map2 = st.columns(2, gap="large")
        with col_map1:
            render_choropleth(geojson, filtered["district"], filtered["alerts"], map_color_by)
        with col_map2:
            render_facility_map(geo, filtered["facility"], filtered["alerts"], show_heatmap)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        render_metrics_export(filtered["district"], filtered["alerts"])
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
