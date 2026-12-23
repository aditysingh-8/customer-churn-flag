import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📞")


def clean(df):
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"], errors="ignore")
    return df.dropna(subset=["Churn"])


@st.cache_data
def load_data(source):
    return clean(pd.read_csv(source))


@st.cache_resource
def train_model(df):
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "cm": confusion_matrix(y_test, pred),
    }
    return model, X, numeric, metrics


st.title("📞 Customer Churn Prediction")
st.caption("Group 16 · Logistic Regression")

try:
    df = load_data(DATA_URL)
except Exception:
    st.warning("Dataset URL load nahi hua. Telco Churn CSV upload karein.")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is None:
        st.stop()
    df = load_data(uploaded)

model, X, numeric, metrics = train_model(df)

col1, col2 = st.columns(2)
col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
col2.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

with st.expander("Confusion matrix"):
    st.table(pd.DataFrame(
        metrics["cm"],
        index=["Actual: No Churn", "Actual: Churn"],
        columns=["Predicted: No Churn", "Predicted: Churn"],
    ))

st.subheader("Customer details")
with st.form("customer"):
    values = {}
    cols = st.columns(2)
    for i, name in enumerate(X.columns):
        with cols[i % 2]:
            if name == "SeniorCitizen":
                values[name] = st.selectbox(name, [0, 1])
            elif name in numeric:
                values[name] = st.number_input(
                    name, min_value=0.0, value=float(X[name].median())
                )
            else:
                values[name] = st.selectbox(name, sorted(X[name].dropna().unique()))
    submitted = st.form_submit_button("Predict")

if submitted:
    customer = pd.DataFrame([values])
    probability = model.predict_proba(customer)[0, 1]
    if model.predict(customer)[0] == 1:
        st.error("Churn: YES. Customer may leave.")
    else:
        st.success("Churn: NO. Customer likely to stay.")
    st.metric("Churn probability", f"{probability:.2%}")
