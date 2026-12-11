from __future__ import annotations

import io
import urllib.request
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_fscore_support, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(
    page_title="Palays & Corns | Inventory Analytics",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
REQUIRED = ["Sector", "Year"] + MONTHS

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --green:#1f6b45; --deep:#123b2b; --gold:#d6a642; --cream:#f5f7ef; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#f7f9f3 0%,#f2f6ef 100%); }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#173d2d; }
[data-testid="stSidebar"] { background:#123b2b; }
[data-testid="stSidebar"] * { color:#f5f7ef !important; }
[data-testid="stMetric"] { background:white; border:1px solid #e5ebdf; padding:18px 20px; border-radius:16px; box-shadow:0 5px 18px rgba(18,59,43,.05); }
[data-testid="stMetricLabel"] { color:#66766a !important; }
[data-testid="stMetricValue"] { color:#1f6b45 !important; font-weight:800; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; border:0; background:#1f6b45; color:white; font-weight:700; }
.stButton>button:hover, .stDownloadButton>button:hover { background:#174d34; color:white; }
.hero { background:linear-gradient(115deg,#123b2b,#24754c); padding:30px 34px; border-radius:22px; color:white; margin-bottom:22px; }
.hero h1 { color:white !important; margin:0; font-size:2.25rem; }
.hero p { color:#e1eee4; margin:.55rem 0 0 0; font-size:1rem; }
.eyebrow { color:#d8b65f; font-size:.75rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; }
.section-note { color:#65766b; font-size:.92rem; }
.small-card { background:white; border:1px solid #e5ebdf; border-radius:15px; padding:17px; height:100%; }
.small-card h3 { margin:0 0 6px 0; font-size:1.05rem; }
.small-card p { margin:0; color:#65766b; font-size:.88rem; }
hr { border-color:#e1e9dd; }
</style>
""", unsafe_allow_html=True)


def load_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read the source CSV, including the title row used in the project dataset."""
    last_error = None
    for skip in (1, 0):
        try:
            frame = pd.read_csv(io.BytesIO(raw), skiprows=skip)
            frame.columns = [str(c).strip() for c in frame.columns]
            if {"Sector", "Year"}.issubset(set(frame.columns)):
                return frame
        except Exception as exc:
            last_error = exc
    raise ValueError(
        "The CSV columns could not be identified. Expected Sector, Year, and month columns."
    ) from last_error


def normalize_data(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Handle a title row before the actual column header.
    if not {"Sector", "Year"}.issubset(df.columns):
        raise ValueError("Missing required columns: Sector and Year.")
    missing = [m for m in MONTHS if m not in df.columns]
    if missing:
        raise ValueError("Missing month columns: " + ", ".join(missing))
    df = df[REQUIRED].copy()
    df["Sector"] = df["Sector"].astype(str).str.strip()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    for month in MONTHS:
        df[month] = pd.to_numeric(
            df[month].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        )
    df = df.dropna(subset=["Sector", "Year"])
    df = df[df["Sector"].ne("") & df["Sector"].ne("nan")]
    df["Year"] = df["Year"].astype(int)
    df["Average_Stock"] = df[MONTHS].mean(axis=1)
    df["Annual_Total"] = df[MONTHS].sum(axis=1, min_count=1)
    df["Grain"] = np.where(df["Sector"].str.contains("corn", case=False, na=False), "Corn",
                   np.where(df["Sector"].str.contains("rice", case=False, na=False), "Rice", "Other"))
    return df.sort_values(["Year", "Sector"]).reset_index(drop=True)


def get_data() -> Optional[pd.DataFrame]:
    uploaded = st.sidebar.file_uploader("Upload inventory CSV", type=["csv"])
    if uploaded is not None:
        try:
            return normalize_data(load_csv_bytes(uploaded.getvalue()))
        except Exception as exc:
            st.sidebar.error(f"Could not read uploaded CSV: {exc}")

    with st.sidebar.expander("Dataset source", expanded=False):
        st.caption("If your repository is public, enter the direct raw CSV URL. Otherwise upload the CSV above.")
        url = st.text_input(
            "Raw CSV URL",
            value="",
            placeholder="https://raw.githubusercontent.com/username/repository/main/data.csv",
        )
        if st.button("Load from URL", use_container_width=True):
            if not url.strip().startswith("https://"):
                st.error("Please enter a valid HTTPS raw-file URL.")
            else:
                try:
                    with urllib.request.urlopen(url.strip(), timeout=15) as response:
                        payload = response.read()
                    st.session_state["remote_csv_bytes"] = payload
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to load the URL: {exc}")

    if "remote_csv_bytes" in st.session_state:
        try:
            return normalize_data(load_csv_bytes(st.session_state["remote_csv_bytes"]))
        except Exception as exc:
            st.sidebar.error(f"Remote CSV format error: {exc}")
    return None


def money_like(value) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.0f}"


def build_preprocessor():
    categorical = ["Sector"]
    numeric = ["Year"]
    return ColumnTransformer(
        transformers=[
            ("sector", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("year", StandardScaler(), numeric),
        ],
        remainder="drop",
    )


def train_regression(df: pd.DataFrame):
    data = df.dropna(subset=["Average_Stock", "Year", "Sector"]).copy()
    if len(data) < 10:
        raise ValueError("At least 10 usable records are needed for model training.")
    X = data[["Year", "Sector"]]
    y = data["Average_Stock"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=8),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    results, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred),
        })
        fitted[name] = pipe
    return pd.DataFrame(results).sort_values("R²", ascending=False), fitted, data


def train_classification(df: pd.DataFrame):
    data = df.dropna(subset=["Average_Stock", "Year", "Sector"]).copy()
    if len(data) < 15:
        raise ValueError("At least 15 usable records are needed for classification.")
    median = float(data["Average_Stock"].median())
    y = (data["Average_Stock"] > median).astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("The dataset needs enough records in both High and Low classes.")
    X = data[["Year", "Sector"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
    }
    results, fitted, details = [], {}, {}
    for name, model in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("to_dense", FunctionTransformer(
                lambda x: x.toarray() if hasattr(x, "toarray") else x,
                accept_sparse=True,
            )),
            ("model", model),
        ])
        # GaussianNB requires dense input; the conversion also works for the other classifiers.
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="binary", zero_division=0
        )
        try:
            auc_value = roc_auc_score(y_test, prob)
        except ValueError:
            auc_value = np.nan
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": auc_value,
        })
        fitted[name] = pipe
        details[name] = confusion_matrix(y_test, pred, labels=[0, 1])
    return pd.DataFrame(results).sort_values("F1-Score", ascending=False), fitted, details, median


# ---------- Sidebar ----------
st.sidebar.markdown("## 🌾 Palays & Corns")
st.sidebar.caption("Rice and Corn Inventory Analytics")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Data Exploration", "Descriptive Analytics",
     "Stock Prediction", "Model Evaluation", "About the Project"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Project dataset: Monthly Total Stocks Inventory by Sector")
df = get_data()

if df is None or df.empty:
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Agricultural data intelligence</div>
      <h1>Palays & Corns</h1>
      <p>Understand inventory patterns. Explore historical stocks. Support data-informed decisions.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info("Upload your project CSV in the sidebar to open the dashboard.")
    st.markdown("### Expected CSV structure")
    st.code("Sector,Year,January,February,March,April,May,June,July,August,September,October,November,December")
    st.markdown("""
    **Important:** The GitHub page could not be read automatically in this session. The app therefore supports CSV upload and a direct raw-CSV URL. This avoids showing invented or sample inventory figures.
    """)
    st.stop()

# Sidebar filters apply to descriptive pages.
st.sidebar.markdown("### FILTERS")
year_min, year_max = int(df["Year"].min()), int(df["Year"].max())
year_range = st.sidebar.slider("Year range", year_min, year_max, (year_min, year_max))
sector_options = sorted(df["Sector"].dropna().unique().tolist())
selected_sectors = st.sidebar.multiselect("Sector", sector_options, default=sector_options)
filtered = df[
    df["Year"].between(year_range[0], year_range[1])
    & df["Sector"].isin(selected_sectors)
].copy()

# ---------- Page: Dashboard ----------
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Agricultural data intelligence</div>
      <h1>Palays & Corns</h1>
      <p>Rice and corn monthly total stocks inventory — explore the data and discover meaningful patterns.</p>
    </div>
    """, unsafe_allow_html=True)

    rice_rows = df[df["Grain"] == "Rice"]
    corn_rows = df[df["Grain"] == "Corn"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Inventory records", f"{len(df):,}")
    c2.metric("Years covered", f"{year_min}–{year_max}")
    c3.metric("Rice records", f"{len(rice_rows):,}")
    c4.metric("Corn records", f"{len(corn_rows):,}")

    st.markdown("### Inventory at a glance")
    left, right = st.columns([1.35, 1])
    with left:
        yearly = df.groupby(["Year", "Grain"], as_index=False)["Average_Stock"].mean()
        fig = px.line(
            yearly, x="Year", y="Average_Stock", color="Grain", markers=True,
            title="Average Monthly Stock by Year",
            color_discrete_map={"Rice": "#23784e", "Corn": "#d5a33c", "Other": "#87958a"},
        )
        fig.update_layout(legend_title_text="", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        sector_totals = df.groupby("Sector", as_index=False)["Average_Stock"].mean()
        sector_totals = sector_totals.sort_values("Average_Stock", ascending=True).tail(10)
        fig = px.bar(
            sector_totals, x="Average_Stock", y="Sector", orientation="h",
            title="Top 10 Sectors by Average Stock",
            color_discrete_sequence=["#28764f"],
        )
        fig.update_layout(yaxis_title="", xaxis_title="Average stock")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Latest available records")
    st.dataframe(df.sort_values(["Year", "Sector"], ascending=[False, True]).head(12),
                 use_container_width=True, hide_index=True)
    st.caption("Dashboard values are calculated from the CSV currently loaded into the app.")

# ---------- Page: Data Exploration ----------
elif page == "Data Exploration":
    st.title("Data Exploration")
    st.write("Search, filter, inspect, and download the inventory records.")
    search = st.text_input("Search sector name")
    view = filtered.copy()
    if search.strip():
        view = view[view["Sector"].str.contains(search.strip(), case=False, na=False)]
    a, b, c = st.columns(3)
    a.metric("Displayed records", f"{len(view):,}")
    b.metric("Unique sectors", f"{view['Sector'].nunique():,}")
    c.metric("Years displayed", f"{view['Year'].nunique():,}")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇ Download filtered data as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="palays_and_corns_filtered_data.csv",
        mime="text/csv",
    )
    st.markdown("### Data completeness")
    completeness = (view[REQUIRED].notna().mean() * 100).rename("Completeness (%)").reset_index()
    completeness.columns = ["Column", "Completeness (%)"]
    fig = px.bar(completeness, x="Column", y="Completeness (%)",
                 color_discrete_sequence=["#28764f"], range_y=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

# ---------- Page: Descriptive Analytics ----------
elif page == "Descriptive Analytics":
    st.title("Descriptive Analytics")
    st.write("Explore inventory levels across years, sectors, and months.")
    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        tab1, tab2, tab3, tab4 = st.tabs(
            ["Yearly comparison", "Sector distribution", "Monthly pattern", "Seasonality"]
        )
        with tab1:
            yearly = filtered.groupby(["Year", "Sector"], as_index=False)["Average_Stock"].mean()
            fig = px.bar(yearly, x="Year", y="Average_Stock", color="Sector",
                         barmode="group", title="Average Monthly Stocks Inventory by Year and Sector")
            st.plotly_chart(fig, use_container_width=True)
            scatter = px.scatter(filtered, x="Year", y="Average_Stock", color="Sector",
                                 hover_data=["Grain"], title="Inventory Trends Over Time")
            st.plotly_chart(scatter, use_container_width=True)
        with tab2:
            # Exclude total-stock rows to reduce double counting, as in the notebook.
            sub = filtered[filtered["Sector"].str.contains(
                "Household|Commercial|NFA", case=False, na=False
            )]
            if sub.empty:
                st.info("No Household, Commercial, or NFA sector rows match these filters.")
            else:
                shares = sub.groupby("Sector", as_index=False)["Average_Stock"].sum()
                fig = px.pie(shares, names="Sector", values="Average_Stock",
                             title="Distribution of Average Grain Stocks by Sector", hole=.42)
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Total Stock rows are excluded here to avoid double counting.")
        with tab3:
            monthly = filtered[MONTHS].mean().rename_axis("Month").reset_index(name="Average Stock")
            fig = px.bar(monthly, x="Month", y="Average Stock", title="Average Inventory by Month",
                         color="Average Stock", color_continuous_scale=["#dcebdc", "#1f6b45"])
            fig.update_xaxes(categoryorder="array", categoryarray=MONTHS)
            st.plotly_chart(fig, use_container_width=True)
        with tab4:
            sub = filtered[filtered["Sector"].str.contains(
                "Household|Commercial|NFA", case=False, na=False
            )]
            if sub.empty:
                st.info("No matching sub-sector records are available for the selected filters.")
            else:
                fig = px.scatter(
                    sub, x="January", y="July", color="Sector", size="Year",
                    hover_data=["Year"], title="Seasonality Analysis: January vs. July Stock Levels",
                    size_max=24,
                )
                st.plotly_chart(fig, use_container_width=True)

# ---------- Page: Stock Prediction ----------
elif page == "Stock Prediction":
    st.title("Stock Prediction")
    st.write("Train a regression model using Year and Sector to estimate average monthly stock.")
    with st.spinner("Training regression models..."):
        try:
            reg_results, reg_models, training_data = train_regression(df)
            best_name = reg_results.iloc[0]["Model"]
            best_model = reg_models[best_name]
            st.success(f"Models trained. Best R² on this test split: {best_name}")
            left, right = st.columns([1.1, 1])
            with left:
                st.markdown("### Predict an average stock level")
                sector = st.selectbox("Select sector", sorted(df["Sector"].unique()))
                year = st.number_input("Enter year", min_value=1900, max_value=2200,
                                       value=int(df["Year"].max()) + 1, step=1)
                if st.button("Predict stock level", use_container_width=True):
                    prediction = float(best_model.predict(pd.DataFrame(
                        [{"Year": int(year), "Sector": sector}]
                    ))[0])
                    st.metric("Estimated average monthly stock", money_like(prediction))
                    st.caption("This is a model estimate, not an official inventory forecast.")
            with right:
                st.markdown("### Regression model comparison")
                st.dataframe(reg_results.round(4), use_container_width=True, hide_index=True)
                fig = px.bar(reg_results, x="Model", y="R²", title="R² Score (higher is better)",
                             color="R²", color_continuous_scale=["#dcebdc", "#1f6b45"])
                st.plotly_chart(fig, use_container_width=True)
            st.info("The notebook's regression setup uses Year and Sector as input features and Average_Stock as the target.")
        except Exception as exc:
            st.error(f"Could not train regression models: {exc}")

# ---------- Page: Model Evaluation ----------
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.write("Compare classification models for the notebook's High Stock vs. Low Stock task.")
    st.caption("High Stock = Average_Stock above the dataset median. Low Stock = at or below the median.")
    with st.spinner("Training classification models..."):
        try:
            cls_results, cls_models, matrices, median = train_classification(df)
            st.metric("Median threshold used", money_like(median))
            st.dataframe(cls_results.round(4), use_container_width=True, hide_index=True)
            fig = px.bar(cls_results, x="Model", y="F1-Score",
                         title="Classification Model Comparison — F1-Score",
                         color="F1-Score", color_continuous_scale=["#dcebdc", "#1f6b45"])
            st.plotly_chart(fig, use_container_width=True)
            chosen = st.selectbox("View confusion matrix", list(cls_models.keys()))
            cm = matrices[chosen]
            cm_fig = px.imshow(
                cm, text_auto=True, x=["Predicted Low", "Predicted High"],
                y=["Actual Low", "Actual High"], color_continuous_scale="Greens",
                title=f"{chosen} — Confusion Matrix",
            )
            st.plotly_chart(cm_fig, use_container_width=True)
            st.caption("Metrics are recalculated from the loaded dataset and a reproducible 80/20 train-test split.")
        except Exception as exc:
            st.error(f"Could not train classification models: {exc}")

# ---------- Page: About ----------
elif page == "About the Project":
    st.title("About the Project")
    st.markdown("""
    ### Palays and Corns: Rice and Corn Monthly Total Stocks Inventory by Sector

    This web application presents an interactive way to explore historical monthly
    inventory records for rice and corn. It follows the analysis workflow in the
    supplied project notebook.

    **Main objectives**
    - Organize and explore monthly stock records by sector and year.
    - Summarize historical inventory patterns through descriptive analytics.
    - Estimate average stock levels using regression models.
    - Classify records into High Stock and Low Stock groups.
    - Compare machine-learning models using evaluation metrics.

    **Data fields**
    - `Sector` — inventory sector/category.
    - `Year` — year of the record.
    - `January` through `December` — monthly stock values.
    - `Average_Stock` — calculated mean of the available monthly values.
    - `Annual_Total` — calculated sum of the available monthly values.

    **Important limitations**
    - Results depend on the CSV loaded by the user.
    - Predictions are educational model estimates, not official government forecasts.
    - Model scores depend on data quality, sample size, and the train-test split.
    """)
    st.markdown("---")
    st.caption("Palays & Corns | Inventory Analytics System")
