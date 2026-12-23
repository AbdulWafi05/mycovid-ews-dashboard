import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, accuracy_score, precision_recall_fscore_support

# ==============================================================================
# PAGE CONFIGURATION & THEME-ADAPTIVE STYLING (DARK & LIGHT MODE SAFE)
# ==============================================================================
st.set_page_config(
    page_title="MyCOVID-EWS | Regional Outbreak & ICU Surge Surveillance",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f2942 0%, #1b4965 60%, #2c7da0 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff !important;
        margin-bottom: 1.4rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.18);
        color: #ffffff !important;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff !important;
        margin: 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #e2f1fc !important;
        margin-top: 0.45rem;
    }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-left: 5px solid #2c7da0;
        padding: 1rem 1.15rem;
        border-radius: 10px;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 0.2rem;
    }
    .section-caption {
        font-size: 0.84rem;
        color: var(--text-color);
        opacity: 0.75;
        margin-bottom: 0.8rem;
    }
    .alert-card-critical {
        background-color: rgba(229, 62, 62, 0.15);
        border: 1px solid rgba(229, 62, 62, 0.45);
        border-left: 6px solid #e53e3e;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        color: var(--text-color);
    }
    .alert-card-warning {
        background-color: rgba(221, 107, 32, 0.15);
        border: 1px solid rgba(221, 107, 32, 0.45);
        border-left: 6px solid #dd6b20;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        color: var(--text-color);
    }
    .alert-card-normal {
        background-color: rgba(47, 133, 90, 0.15);
        border: 1px solid rgba(47, 133, 90, 0.45);
        border-left: 6px solid #38a169;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        color: var(--text-color);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HERO HEADER BANNER
# ==============================================================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">UN SDG 3: GOOD HEALTH & WELL-BEING • BIT34503 DATA SCIENCE</div>
    <h1 class="hero-title">🏥 Malaysia Regional COVID-19 Outbreak & ICU Surge Surveillance</h1>
    <div class="hero-sub">
        4-Tier Analytical Early Warning & Prescriptive Bed Allocation System &nbsp;|&nbsp; Section 2 &nbsp;|&nbsp; Group 15 &nbsp;|&nbsp;
        <strong>Abdul Wafi bin Mohd Fazeli (DI250118), Pavan Vikram A/L Vikraman (DI250115), Jugenraa A/L Moorthy (DI250158), Yugees A/L R Gunalan (DI250154), Muhammad Haziq Hakim Bin Azreen (DI250042)</strong>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# LOAD DATA & TRAIN VERSION-SAFE CHAMPION ML PIPELINE
# ==============================================================================
@st.cache_data
def load_datasets():
    test_df = pd.read_csv("ml_predictions_output.csv")
    test_df["week_start_date"] = pd.to_datetime(test_df["week_start_date"])

    full_df = pd.read_csv("master_covid_icu_modeling_ready.csv")
    full_df["week_start_date"] = pd.to_datetime(full_df["week_start_date"])
    full_df = full_df.sort_values(["week_start_date", "state"]).reset_index(drop=True)
    return test_df, full_df

@st.cache_resource
def train_and_evaluate_model(full_df):
    feature_cols = [
        "weekly_total_cases_lag1", "weekly_total_cases_lag2",
        "weekly_cases_elderly_lag1", "weekly_cases_elderly_lag2",
        "avg_elderly_share_lag1", "avg_elderly_share_lag2",
        "max_icu_covid_patients_lag1", "max_icu_covid_patients_lag2",
        "mean_icu_util_pct_lag1", "mean_icu_util_pct_lag2"
    ]

    X = pd.get_dummies(full_df[["state"] + feature_cols], columns=["state"], drop_first=True)
    y = full_df["outbreak_surge_target"]

    split_idx = int(len(full_df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42))
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "cm": confusion_matrix(y_test, y_pred),
        "fpr_tpr": roc_curve(y_test, y_prob),
        "precision": precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[0],
        "recall": precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[1],
        "f1": precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[2],
        "feature_names": X.columns.tolist()
    }
    return pipe, metrics

df, full_df = load_datasets()
model, eval_metrics = train_and_evaluate_model(full_df)

# ==============================================================================
# SIDEBAR DYNAMIC CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎛️ Surveillance Controls")
    st.caption("Configure regional filters and alert sensitivity thresholds.")

    dataset_scope = st.radio(
        "📂 Historical Scope",
        ["Forecast Evaluation Window (2024–2025)", "Full Pandemic Timeline (2020–2025)"],
        index=0
    )
    active_source = df if dataset_scope.startswith("Forecast") else full_df.copy()
    if "predicted_surge_prob" not in active_source.columns:
        feat_cols = [
            "weekly_total_cases_lag1", "weekly_total_cases_lag2",
            "weekly_cases_elderly_lag1", "weekly_cases_elderly_lag2",
            "avg_elderly_share_lag1", "avg_elderly_share_lag2",
            "max_icu_covid_patients_lag1", "max_icu_covid_patients_lag2",
            "mean_icu_util_pct_lag1", "mean_icu_util_pct_lag2"
        ]
        X_all = pd.get_dummies(active_source[["state"] + feat_cols], columns=["state"], drop_first=True)
        for c in model.feature_names_in_:
            if c not in X_all.columns:
                X_all[c] = 0
        X_all = X_all[model.feature_names_in_]
        active_source["predicted_surge_prob"] = model.predict_proba(X_all)[:, 1]

    states = ["All States (Malaysia)"] + sorted(active_source["state"].unique().tolist())
    selected_state = st.selectbox("📍 Active Region / State", states)

    unique_dates = sorted(active_source["week_start_date"].dt.date.unique().tolist())
    start_date, end_date = st.select_slider(
        "📅 Surveillance Time Horizon",
        options=unique_dates,
        value=(unique_dates[0], unique_dates[-1])
    )

    critical_thresh = st.slider(
        "🚨 Critical Alert Threshold (%)",
        min_value=50,
        max_value=95,
        value=75,
        step=5
    )
    moderate_thresh = max(30, critical_thresh - 30)

    st.divider()
    st.markdown("**Risk Tier Legend**")
    st.markdown(f"🟢 **Normal:** `< {moderate_thresh}%`")
    st.markdown(f"🟠 **Moderate:** `{moderate_thresh}% – {critical_thresh - 1}%`")
    st.markdown(f"🔴 **Critical:** `≥ {critical_thresh}%` (or ICU ≥ 70%)")

# Apply filters
filtered_df = active_source[
    (active_source["week_start_date"].dt.date >= start_date) &
    (active_source["week_start_date"].dt.date <= end_date)
].copy()

if selected_state != "All States (Malaysia)":
    filtered_df = filtered_df[filtered_df["state"] == selected_state]

def classify_risk(row):
    prob_pct = row["predicted_surge_prob"] * 100
    if prob_pct >= critical_thresh or row["mean_icu_util_pct"] >= 70.0:
        return "🔴 CRITICAL: Reserve ICU Beds"
    elif prob_pct >= moderate_thresh:
        return "🟠 MODERATE: Monitor Elderly Wards"
    else:
        return "🟢 NORMAL: Standard Surveillance"

filtered_df["Prescriptive_Action"] = filtered_df.apply(classify_risk, axis=1)

# ==============================================================================
# COMPONENT 1: EXECUTIVE KPI SUMMARY CARDS
# ==============================================================================
latest_week_df = filtered_df[filtered_df["week_start_date"] == filtered_df["week_start_date"].max()]
current_case_vol = int(latest_week_df["weekly_total_cases"].sum()) if len(latest_week_df) > 0 else 0
historical_baseline = filtered_df.groupby("week_start_date")["weekly_total_cases"].sum().mean() if len(filtered_df) > 0 else 0.0
latest_risk_pct = (latest_week_df["predicted_surge_prob"].mean() * 100) if len(latest_week_df) > 0 else 0.0
delta_vs_baseline = ((current_case_vol - historical_baseline) / historical_baseline * 100) if historical_baseline > 0 else 0.0

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("📍 Active Region", selected_state.replace(" (Malaysia)", ""))
kpi2.metric(
    "🦠 Current Weekly Cases",
    f"{current_case_vol:,}",
    delta=f"{delta_vs_baseline:+.1f}% vs. Baseline",
    delta_color="inverse"
)
kpi3.metric("📊 Historical Baseline", f"{historical_baseline:,.0f} / wk")
kpi4.metric(
    "⚠️ Real-Time Surge Risk",
    f"{latest_risk_pct:.1f}%",
    delta=f"Limit: {critical_thresh}%",
    delta_color="off"
)

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# 4-TIER ANALYTICS NAVIGATION TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 1. Surveillance & Early Warning",
    "🔬 2. Diagnostic Analytics (OLS & Demographics)",
    "🤖 3. Predictive ML Validation",
    "🧪 4. Prescriptive 'What-If' Simulator"
])

# ------------------------------------------------------------------------------
# TAB 1: DESCRIPTIVE FEVER CHART + RISK GAUGE + PRESCRIPTIVE ACTION PANEL
# ------------------------------------------------------------------------------
with tab1:
    col_fever, col_gauge = st.columns([1.85, 1], gap="large")

    with col_fever:
        with st.container(border=True):
            st.markdown('<div class="section-header">📈 Longitudinal Fever Chart vs. Epidemic Warning Threshold</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Observed weekly cases & elderly (60+) sub-trend tracked against the 85th-percentile warning limit.</div>', unsafe_allow_html=True)

            fever_df = filtered_df.groupby("week_start_date", as_index=False)[
                ["weekly_total_cases", "weekly_cases_elderly"]
            ].sum()
            warning_limit = float(fever_df["weekly_total_cases"].quantile(0.85)) if len(fever_df) > 0 else 0.0

            fig_fever = go.Figure()
            fig_fever.add_trace(go.Scatter(
                x=fever_df["week_start_date"],
                y=fever_df["weekly_total_cases"],
                mode="lines+markers",
                name="Total Weekly Cases",
                line=dict(color="#38bdf8", width=2.8),
                marker=dict(size=4),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.14)"
            ))
            fig_fever.add_trace(go.Scatter(
                x=fever_df["week_start_date"],
                y=fever_df["weekly_cases_elderly"],
                mode="lines",
                name="Elderly (60+) Cases",
                line=dict(color="#fb923c", width=2.2, dash="dot")
            ))
            fig_fever.add_hline(
                y=warning_limit,
                line_dash="dash",
                line_color="#f87171",
                line_width=2,
                annotation_text=f"Warning Limit: {warning_limit:,.0f} cases/wk",
                annotation_position="top left",
                annotation_font=dict(color="#f87171", size=11)
            )
            fig_fever.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Surveillance Week",
                yaxis_title="Confirmed Cases",
                height=360,
                margin=dict(l=10, r=15, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified"
            )
            st.plotly_chart(fig_fever, width="stretch")

    with col_gauge:
        with st.container(border=True):
            st.markdown('<div class="section-header">🧭 Early Warning Risk Gauge</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">ML surge probability vs. active critical threshold.</div>', unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=latest_risk_pct,
                number={"suffix": "%", "font": {"size": 38}},
                delta={
                    "reference": critical_thresh,
                    "increasing": {"color": "#f87171"},
                    "decreasing": {"color": "#4ade80"}
                },
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#38bdf8", "thickness": 0.28},
                    "bgcolor": "rgba(128,128,128,0.12)",
                    "borderwidth": 1,
                    "bordercolor": "rgba(128,128,128,0.3)",
                    "steps": [
                        {"range": [0, moderate_thresh], "color": "rgba(34, 197, 94, 0.35)"},
                        {"range": [moderate_thresh, critical_thresh], "color": "rgba(245, 158, 11, 0.35)"},
                        {"range": [critical_thresh, 100], "color": "rgba(239, 68, 68, 0.40)"}
                    ],
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 4},
                        "thickness": 0.85,
                        "value": critical_thresh
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                height=360,
                margin=dict(l=20, r=20, t=30, b=10)
            )
            st.plotly_chart(fig_gauge, width="stretch")

    # Prescriptive Panel + Regional Hotspot Comparison
    col_hotspot, col_presc = st.columns([1.15, 1], gap="large")

    with col_hotspot:
        with st.container(border=True):
            st.markdown('<div class="section-header">🗺️ Regional Hotspot Ranking (Mean Surge Risk by State)</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Identifies highest-risk Malaysian states requiring prioritized ICU bed reserves.</div>', unsafe_allow_html=True)

            state_rank = (
                active_source[
                    (active_source["week_start_date"].dt.date >= start_date) &
                    (active_source["week_start_date"].dt.date <= end_date)
                ]
                .groupby("state", as_index=False)
                .agg(mean_risk=("predicted_surge_prob", "mean"), total_cases=("weekly_total_cases", "sum"))
                .sort_values("mean_risk", ascending=True)
            )
            state_rank["mean_risk_pct"] = state_rank["mean_risk"] * 100

            fig_state = px.bar(
                state_rank,
                x="mean_risk_pct",
                y="state",
                orientation="h",
                color="mean_risk_pct",
                color_continuous_scale="YlOrRd",
                labels={"mean_risk_pct": "Avg Surge Probability (%)", "state": ""}
            )
            fig_state.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=380,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_state, width="stretch")

    with col_presc:
        with st.container(border=True):
            st.markdown('<div class="section-header">🚨 Automated Prescriptive Decision Engine</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Actionable clinical & public health protocols triggered by model risk tiers.</div>', unsafe_allow_html=True)

            if latest_risk_pct >= critical_thresh:
                st.markdown(f"""
                <div class="alert-card-critical">
                    <strong>🔴 CRITICAL SURGE PROTOCOL ({latest_risk_pct:.1f}% ≥ {critical_thresh}% Threshold)</strong><br><br>
                    <strong>1. ICU Capacity Surge:</strong> Convert 20% general acute beds into standby COVID-19 ICU wards in <b>{selected_state}</b>.<br>
                    <strong>2. Geriatric Shielding:</strong> Activate targeted screening & booster outreach for Age 60+ cohorts.<br>
                    <strong>3. Containment Notice:</strong> Issue municipal indoor mask & ventilation advisory.
                </div>
                """, unsafe_allow_html=True)
            elif latest_risk_pct >= moderate_thresh:
                st.markdown(f"""
                <div class="alert-card-warning">
                    <strong>🟠 MODERATE ELEVATED WARNING ({latest_risk_pct:.1f}% Risk)</strong><br><br>
                    <strong>1. Clinical Readiness Audit:</strong> Verify oxygen reserves, ventilators, and on-call ICU rosters in <b>{selected_state}</b>.<br>
                    <strong>2. Daily Lag Tracking:</strong> Monitor 1-week lagged elderly case acceleration every 24 hours.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-card-normal">
                    <strong>🟢 NORMAL SURVEILLANCE STATUS ({latest_risk_pct:.1f}% Risk)</strong><br><br>
                    <strong>1. Routine Monitoring:</strong> Maintain standard weekly epidemiological reporting in <b>{selected_state}</b>.<br>
                    <strong>2. Resource Status:</strong> No emergency ICU bed reallocation required.
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>**📋 High-Priority State-Week Action Log**", unsafe_allow_html=True)
            log_df = filtered_df[[
                "state", "year_week", "weekly_cases_elderly",
                "mean_icu_util_pct", "predicted_surge_prob", "Prescriptive_Action"
            ]].sort_values(["predicted_surge_prob", "mean_icu_util_pct"], ascending=False).head(8).copy()
            log_df.columns = ["State", "Week", "Elderly Cases", "ICU Util %", "Surge Prob", "Recommended Action"]

            st.dataframe(
                log_df.style.format({"ICU Util %": "{:.1f}%", "Surge Prob": "{:.1%}"}),
                width="stretch",
                hide_index=True,
                height=190
            )
            st.download_button(
                label="⬇️ Download Prescriptive Action Report (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="prescriptive_surveillance_report.csv",
                mime="text/csv"
            )

# ------------------------------------------------------------------------------
# TAB 2: DIAGNOSTIC ANALYTICS (OLS REGRESSION, CORRELATION & AGE STRATIFICATION)
# ------------------------------------------------------------------------------
with tab2:
    d_col1, d_col2 = st.columns(2, gap="large")

    with d_col1:
        with st.container(border=True):
            st.markdown('<div class="section-header">🔬 Diagnostic Causal Correlation Heatmap</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Pearson correlation matrix linking 1–2 week lagged elderly & total cases to ICU bed occupancy.</div>', unsafe_allow_html=True)

            diag_cols = [
                "weekly_total_cases", "weekly_cases_elderly",
                "weekly_cases_elderly_lag1", "weekly_cases_elderly_lag2",
                "max_icu_covid_patients", "mean_icu_util_pct"
            ]
            clean_labels = [
                "Total Cases", "Elderly Cases",
                "Elderly (Lag 1W)", "Elderly (Lag 2W)",
                "Peak ICU Beds", "ICU Util %"
            ]
            corr_mat = filtered_df[diag_cols].corr().round(2)
            corr_mat.index = clean_labels
            corr_mat.columns = clean_labels

            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto"
            )
            fig_corr.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=390,
                margin=dict(l=10, r=10, t=15, b=10)
            )
            st.plotly_chart(fig_corr, width="stretch")

    with d_col2:
        with st.container(border=True):
            st.markdown('<div class="section-header">📐 Causal Lag Scatter & OLS Regression Trendline</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Proves delayed clinical progression: 1-week lagged elderly infections directly drive ICU patient load.</div>', unsafe_allow_html=True)

            fig_ols = px.scatter(
                filtered_df,
                x="weekly_cases_elderly_lag1",
                y="max_icu_covid_patients",
                color="Prescriptive_Action",
                trendline="ols",
                trendline_scope="overall",
                trendline_color_override="#f87171",
                opacity=0.65,
                color_discrete_map={
                    "🟢 NORMAL: Standard Surveillance": "#38a169",
                    "🟠 MODERATE: Monitor Elderly Wards": "#dd6b20",
                    "🔴 CRITICAL: Reserve ICU Beds": "#e53e3e"
                },
                labels={
                    "weekly_cases_elderly_lag1": "1-Week Lagged Elderly Cases (Age 60+)",
                    "max_icu_covid_patients": "Peak Weekly COVID-19 ICU Patients",
                    "Prescriptive_Action": "Alert Tier"
                }
            )
            fig_ols.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=390,
                margin=dict(l=10, r=10, t=15, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_ols, width="stretch")

    # Age-Group Demographic Composition Chart
    with st.container(border=True):
        st.markdown('<div class="section-header">👥 Age-Stratified Epidemiological Composition Over Time</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Longitudinal breakdown of cases across Child (0–11), Adolescent (12–17), Adult (18–59), and Elderly (60+) cohorts.</div>', unsafe_allow_html=True)

        age_trend = filtered_df.groupby("week_start_date", as_index=False)[
            ["weekly_cases_child", "weekly_cases_adolescent", "weekly_cases_adult", "weekly_cases_elderly"]
        ].sum()
        age_melted = age_trend.melt(
            id_vars="week_start_date",
            value_vars=["weekly_cases_child", "weekly_cases_adolescent", "weekly_cases_adult", "weekly_cases_elderly"],
            var_name="Age Cohort",
            value_name="Weekly Cases"
        )
        cohort_map = {
            "weekly_cases_child": "Child (0–11)",
            "weekly_cases_adolescent": "Adolescent (12–17)",
            "weekly_cases_adult": "Adult (18–59)",
            "weekly_cases_elderly": "Elderly (60+)"
        }
        age_melted["Age Cohort"] = age_melted["Age Cohort"].map(cohort_map)

        fig_age = px.area(
            age_melted,
            x="week_start_date",
            y="Weekly Cases",
            color="Age Cohort",
            color_discrete_sequence=["#38bdf8", "#818cf8", "#34d399", "#fb923c"]
        )
        fig_age.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Surveillance Week",
            yaxis_title="Weekly Confirmed Cases",
            height=330,
            margin=dict(l=10, r=10, t=15, b=10),
            hovermode="x unified"
        )
        st.plotly_chart(fig_age, width="stretch")

# ------------------------------------------------------------------------------
# TAB 3: PREDICTIVE ML VALIDATION (CONFUSION MATRIX, ROC-AUC & FEATURE IMPORTANCE)
# ------------------------------------------------------------------------------
with tab3:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Champion Algorithm", "Gradient Boosting")
    m2.metric("Test ROC-AUC Score", f"{eval_metrics['roc_auc']:.3f}")
    m3.metric("Test Accuracy", f"{eval_metrics['accuracy']*100:.1f}%")
    m4.metric("Surge Recall / F1", f"{eval_metrics['recall']*100:.1f}% / {eval_metrics['f1']:.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    v_col1, v_col2, v_col3 = st.columns(3, gap="medium")

    with v_col1:
        with st.container(border=True):
            st.markdown('<div class="section-header">🎯 Chronological Test Confusion Matrix</div>', unsafe_allow_html=True)
            cm = eval_metrics["cm"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Normal", "Predicted Surge"],
                y=["Actual Normal", "Actual Surge"],
                color_continuous_scale="Blues"
            )
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_cm, width="stretch")

    with v_col2:
        with st.container(border=True):
            st.markdown('<div class="section-header">📉 ROC-AUC Discrimination Curve</div>', unsafe_allow_html=True)
            fpr, tpr, _ = eval_metrics["fpr_tpr"]
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"Gradient Boosting (AUC = {eval_metrics['roc_auc']:.3f})",
                line=dict(color="#38bdf8", width=3)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Random Baseline (0.500)",
                line=dict(color="gray", dash="dash")
            ))
            fig_roc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_roc, width="stretch")

    with v_col3:
        with st.container(border=True):
            st.markdown('<div class="section-header">🏆 Top 8 Predictive Lag Features</div>', unsafe_allow_html=True)
            gb_clf = model.named_steps["clf"]
            imp_series = (
                pd.Series(gb_clf.feature_importances_, index=eval_metrics["feature_names"])
                .sort_values(ascending=True)
                .tail(8)
            )
            fig_imp = px.bar(
                x=imp_series.values,
                y=imp_series.index,
                orientation="h",
                labels={"x": "Feature Importance", "y": ""}
            )
            fig_imp.update_traces(marker_color="#fb923c")
            fig_imp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig_imp, width="stretch")

# ------------------------------------------------------------------------------
# TAB 4: LIVE "WHAT-IF" ML SURGE SIMULATOR
# ------------------------------------------------------------------------------
with tab4:
    with st.container(border=True):
        st.markdown('<div class="section-header">🧪 Live "What-If" Outbreak & ICU Surge Simulator</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Adjust lagged epidemiological indicators (1 week ago & 2 weeks ago) to run real-time inference on the trained Gradient Boosting pipeline.</div>', unsafe_allow_html=True)

        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            sim_state = st.selectbox("📍 Target Malaysian State", sorted(df["state"].unique().tolist()), key="sim_state")
            cases_lag1 = st.number_input("Weekly Cases (1 Week Ago)", 0, 100000, 2800, 100)
            cases_lag2 = st.number_input("Weekly Cases (2 Weeks Ago)", 0, 100000, 1500, 100)
        with s2:
            elderly_lag1 = st.number_input("Elderly 60+ Cases (1 Week Ago)", 0, 20000, 520, 25)
            elderly_lag2 = st.number_input("Elderly 60+ Cases (2 Weeks Ago)", 0, 20000, 290, 25)
            icu_pat_lag1 = st.number_input("Peak ICU Patients (1 Week Ago)", 0, 500, 68, 5)
        with s3:
            icu_pat_lag2 = st.number_input("Peak ICU Patients (2 Weeks Ago)", 0, 500, 42, 5)
            icu_util_lag1 = st.slider("Mean ICU Utilization % (1 Week Ago)", 0.0, 100.0, 76.0, 1.0)
            icu_util_lag2 = st.slider("Mean ICU Utilization % (2 Weeks Ago)", 0.0, 100.0, 58.0, 1.0)

        sim_row = pd.DataFrame({
            "weekly_total_cases_lag1": [cases_lag1],
            "weekly_total_cases_lag2": [cases_lag2],
            "weekly_cases_elderly_lag1": [elderly_lag1],
            "weekly_cases_elderly_lag2": [elderly_lag2],
            "avg_elderly_share_lag1": [(elderly_lag1 / cases_lag1) if cases_lag1 > 0 else 0.0],
            "avg_elderly_share_lag2": [(elderly_lag2 / cases_lag2) if cases_lag2 > 0 else 0.0],
            "max_icu_covid_patients_lag1": [icu_pat_lag1],
            "max_icu_covid_patients_lag2": [icu_pat_lag2],
            "mean_icu_util_pct_lag1": [icu_util_lag1],
            "mean_icu_util_pct_lag2": [icu_util_lag2],
        })
        for col in model.feature_names_in_:
            if col not in sim_row.columns:
                sim_row[col] = 1 if col == f"state_{sim_state}" else 0
        sim_row = sim_row[model.feature_names_in_]

        sim_prob = float(model.predict_proba(sim_row)[0, 1]) * 100

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric(
                f"Forecasted Surge Risk ({sim_state})",
                f"{sim_prob:.1f}%",
                delta=f"Threshold: {critical_thresh}%",
                delta_color="off"
            )
        with res_col2:
            if sim_prob >= critical_thresh or icu_util_lag1 >= 70.0:
                st.error(f"🚨 **CRITICAL ALERT:** Immediately reserve standby ICU beds and deploy geriatric containment protocols in **{sim_state}**.")
            elif sim_prob >= moderate_thresh:
                st.warning(f"⚠️ **MODERATE WARNING:** Increase ICU readiness and daily oxygen/ventilator audits in **{sim_state}**.")
            else:
                st.success(f"✅ **NORMAL STATUS:** Continue routine weekly surveillance in **{sim_state}**.")
