import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from xgboost import XGBClassifier
import shap

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Obesity Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Obesity Risk Predictor with XAI")
st.markdown(
    "Enter your lifestyle details below. The model will predict your obesity risk "
    "and explain **why** it made that decision using SHAP."
)
st.divider()

# ── Load & prepare data (cached so it only runs once) ─────────────────────────
@st.cache_data
def load_and_prepare():
    data_df = pd.read_csv("obesity_dataset.csv")

    # Remove severe obesity rows & binarise target
    data_df = data_df[data_df["ObesityRisk"] != "Obesity_Severe"]
    data_df["ObesityRisk"] = data_df["ObesityRisk"].replace(["Obesity", "Overweight"], 1)
    data_df["ObesityRisk"] = data_df["ObesityRisk"].replace(["Normal_Weight", "Underweight"], 0)

    # Rename columns
    data_df.rename(columns={
        "FAVC": "highcal_intake",
        "FCVC": "veg_intake",
        "NCP":  "meals_daily",
        "CAEC": "snacking",
        "CH2O": "water_intake_daily",
        "SCC":  "track_cal_intake",
        "FAF":  "physical_weekly",
        "TUE":  "tech_usage_daily",
        "CALC": "alcohol_intake",
        "MTRANS": "transport_mode"
    }, inplace=True)

    return data_df


@st.cache_resource
def train_model(data_df):
    numerical_cols   = ["Age"]
    ordinal_cols     = ["veg_intake", "meals_daily", "snacking",
                        "water_intake_daily", "physical_weekly",
                        "tech_usage_daily", "alcohol_intake"]
    binary_cols      = ["Gender", "family_history_with_overweight",
                        "highcal_intake", "SMOKE", "track_cal_intake"]
    categorical_cols = ["transport_mode"]
    onehot_cols      = binary_cols + categorical_cols

    ordinal = OrdinalEncoder(
        categories=[
            ["Never", "Sometimes", "Always"],
            ["1-2 meals", "3 meals", "more than 3 meals"],
            ["no", "Sometimes", "Frequently", "Always"],
            ["less than 1 litre", "1-2 litres", "more than 2 litres"],
            ["0 days", "1-2 days", "2-4 days", "more than 4 days"],
            ["0-2 hours", "3-5 hours", "more than 5 hours"],
            ["no", "Sometimes", "Frequently"],
        ],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    onehot = OneHotEncoder(
        categories=[
            ["Female", "Male"],
            ["no", "yes"],
            ["no", "yes"],
            ["no", "yes"],
            ["no", "yes"],
            ["Walking", "Public_Transportation", "Automobile", "Motorbike", "Bike"],
        ],
        handle_unknown="ignore",
    )

    encoder = ColumnTransformer([
        ("numerical", "passthrough", numerical_cols),
        ("ordinal",   ordinal,       ordinal_cols),
        ("onehot",    onehot,        onehot_cols),
    ])

    X = data_df.drop(columns=["id", "ObesityRisk", "Height", "Weight", "BMI"])
    y = data_df["ObesityRisk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )

    xgb = XGBClassifier(
        booster="gbtree", learning_rate=0.1, max_depth=7,
        subsample=0.6, reg_lambda=1, reg_alpha=0.5, random_state=7
    )

    pipe = Pipeline([("encoder", encoder), ("xgb", xgb)])
    pipe.fit(X_train, y_train)

    return pipe, X_train, X_test, y_train, y_test


# ── Load everything ───────────────────────────────────────────────────────────
with st.spinner("Loading data and training model..."):
    data_df = load_and_prepare()
    pipe, X_train, X_test, y_train, y_test = train_model(data_df)

feature_names = pipe.named_steps["encoder"].get_feature_names_out()

# ── Sidebar — user inputs ─────────────────────────────────────────────────────
st.sidebar.header("Your details")

age    = st.sidebar.slider("Age", 10, 80, 25)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])

family_history = st.sidebar.selectbox(
    "Family history of overweight?", ["no", "yes"]
)
highcal = st.sidebar.selectbox(
    "Do you eat high-calorie food frequently?", ["no", "yes"]
)
smoke = st.sidebar.selectbox("Do you smoke?", ["no", "yes"])
track_cal = st.sidebar.selectbox(
    "Do you track calorie intake?", ["no", "yes"]
)

st.sidebar.divider()

veg_intake = st.sidebar.selectbox(
    "How often do you eat vegetables?",
    ["Never", "Sometimes", "Always"]
)
meals_daily = st.sidebar.selectbox(
    "How many meals per day?",
    ["1-2 meals", "3 meals", "more than 3 meals"]
)
snacking = st.sidebar.selectbox(
    "Do you eat between meals (snacking)?",
    ["no", "Sometimes", "Frequently", "Always"]
)
water = st.sidebar.selectbox(
    "Daily water intake",
    ["less than 1 litre", "1-2 litres", "more than 2 litres"]
)
physical = st.sidebar.selectbox(
    "How many days per week do you exercise?",
    ["0 days", "1-2 days", "2-4 days", "more than 4 days"]
)
tech_usage = st.sidebar.selectbox(
    "Daily screen/tech usage",
    ["0-2 hours", "3-5 hours", "more than 5 hours"]
)
alcohol = st.sidebar.selectbox(
    "Alcohol consumption frequency",
    ["no", "Sometimes", "Frequently"]
)
transport = st.sidebar.selectbox(
    "Main mode of transport",
    ["Walking", "Public_Transportation", "Automobile", "Motorbike", "Bike"]
)

# ── Build input DataFrame ─────────────────────────────────────────────────────
input_data = pd.DataFrame([{
    "Age":                           age,
    "Gender":                        gender,
    "family_history_with_overweight": family_history,
    "highcal_intake":                highcal,
    "SMOKE":                         smoke,
    "track_cal_intake":              track_cal,
    "veg_intake":                    veg_intake,
    "meals_daily":                   meals_daily,
    "snacking":                      snacking,
    "water_intake_daily":            water,
    "physical_weekly":               physical,
    "tech_usage_daily":              tech_usage,
    "alcohol_intake":                alcohol,
    "transport_mode":                transport,
}])

# ── Predict ───────────────────────────────────────────────────────────────────
prediction    = pipe.predict(input_data)[0]
probabilities = pipe.predict_proba(input_data)[0]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Prediction")
    if prediction == 1:
        st.error("⚠️ At Risk of Obesity")
        st.metric("Probability of being obese", f"{probabilities[1]*100:.1f}%")
    else:
        st.success("✅ Not at Risk of Obesity")
        st.metric("Probability of not being obese", f"{probabilities[0]*100:.1f}%")

with col2:
    st.subheader("Confidence")
    fig_prob, ax = plt.subplots(figsize=(4, 2.5))
    bars = ax.barh(
        ["Not Obese", "Obese"],
        [probabilities[0], probabilities[1]],
        color=["#2ecc71", "#e74c3c"],
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    for bar, val in zip(bars, [probabilities[0], probabilities[1]]):
        ax.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val*100:.1f}%", va="center", fontsize=10
        )
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig_prob)
    plt.close()

st.divider()

# ── SHAP explanation ──────────────────────────────────────────────────────────
st.subheader("Why did the model predict this? (SHAP explanation)")
st.caption(
    "Each bar shows how much a feature pushed the prediction towards "
    "Obese (positive) or Not Obese (negative)."
)

with st.spinner("Calculating SHAP values..."):
    explainer_shap = shap.TreeExplainer(pipe.named_steps["xgb"])
    input_encoded  = pipe.named_steps["encoder"].transform(input_data)
    shap_vals      = explainer_shap.shap_values(input_encoded)

    # Build a clean bar chart of SHAP values
    shap_series = pd.Series(shap_vals[0], index=feature_names).sort_values()
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in shap_series]

    fig_shap, ax2 = plt.subplots(figsize=(8, max(4, len(shap_series) * 0.35)))
    ax2.barh(shap_series.index, shap_series.values, color=colors)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("SHAP value (impact on prediction)")
    ax2.set_title("Feature contributions for your prediction")
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_shap)
    plt.close()

st.divider()

# ── Model performance section ─────────────────────────────────────────────────
with st.expander("📊 Overall model performance on test data"):
    y_pred = pipe.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=["Not Obese", "Obese"], output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df)

    fig_cm, ax3 = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Obese", "Obese"])
    disp.plot(ax=ax3, cmap="Blues", colorbar=False)
    ax3.set_title("Confusion matrix")
    st.pyplot(fig_cm)
    plt.close()

# ── Global SHAP summary ───────────────────────────────────────────────────────
with st.expander("🌍 Global feature importance (SHAP summary on test data)"):
    st.caption("Which features matter most across all predictions?")
    with st.spinner("Calculating global SHAP values..."):
        X_test_enc  = pipe.named_steps["encoder"].transform(X_test)
        shap_global = explainer_shap.shap_values(X_test_enc)

        fig_global, ax4 = plt.subplots(figsize=(8, 5))
        mean_abs = np.abs(shap_global).mean(axis=0)
        importance = pd.Series(mean_abs, index=feature_names).sort_values(ascending=True)
        ax4.barh(importance.index, importance.values, color="#3498db")
        ax4.set_xlabel("Mean |SHAP value|")
        ax4.set_title("Global feature importance")
        ax4.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_global)
        plt.close()

st.caption("Built with Streamlit · XGBoost · SHAP")
