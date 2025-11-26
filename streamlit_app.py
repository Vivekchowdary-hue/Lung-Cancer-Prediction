"""Streamlit app for lung cancer prediction with SHAP and LIME explanations.

Usage (from repo root):
    pip install -r requirements.txt
    python -m streamlit run streamlit_app.py

The app expects a trained pipeline at `models/model.pkl`. If missing, the app shows
an option to run `train_model.py` (it will create `models/` artifacts).
"""
import os
import sys
import joblib
import subprocess
import pandas as pd
import numpy as np
import streamlit as st
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt

MODEL_PATH = os.path.join("models", "model.pkl")
TRAIN_X_PATH = os.path.join("models", "train_X.pkl")
META_PATH = os.path.join("models", "meta.json")


st.set_page_config(page_title="Lung Cancer Prediction", layout="wide")


def run_training():
    st.info("Training a model. This will run train_model.py in the background; watch the terminal for progress.")
    try:
        # call training script
        subprocess.run([sys.executable, "train_model.py"], check=True)
        st.success("Training finished. Model saved to models/model.pkl")
    except subprocess.CalledProcessError as e:
        st.error(f"Training failed: {e}")


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    train_X = None
    meta = None
    if os.path.exists(TRAIN_X_PATH):
        train_X = joblib.load(TRAIN_X_PATH)
    if os.path.exists(META_PATH):
        import json

        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return model, train_X, meta


def build_input_form(train_X, meta):
    st.sidebar.header("Input patient data")
    input_data = {}
    if train_X is None:
        st.sidebar.info("No training data available to auto-build inputs. Consider running training first.")
        return None

    for col in train_X.columns:
        series = train_X[col]
        if pd.api.types.is_numeric_dtype(series):
            val = float(series.median()) if not np.isnan(series.median()) else 0.0
            input_data[col] = st.sidebar.number_input(label=col, value=val, step=1.0)
        else:
            options = series.dropna().unique().tolist()
            if len(options) == 0:
                input_data[col] = st.sidebar.text_input(col, value="")
            else:
                input_data[col] = st.sidebar.selectbox(col, options)
    return pd.DataFrame([input_data])


def main():
    st.title("Lung Cancer Prediction with explanations (SHAP & LIME)")

    st.markdown("This app predicts the target using a saved pipeline and explains predictions with SHAP and LIME.")

    model, train_X, meta = load_artifacts()

    if model is None:
        st.warning("No trained model found at `models/model.pkl`.")
        if st.button("Train model now (runs train_model.py)"):
            run_training()
        st.stop()

    st.success("Loaded model pipeline from models/model.pkl")

    if train_X is None:
        st.warning("No training features found at models/train_X.pkl. Explanations may be limited.")

    input_df = build_input_form(train_X, meta)
    if input_df is None:
        st.stop()

    st.markdown("### Input preview")
    st.dataframe(input_df)

    if st.button("Predict"):
        try:
            pred = model.predict(input_df)[0]
            proba = None
            if hasattr(model, "predict_proba") or (hasattr(model, "named_steps") and hasattr(model.named_steps.get("clf"), "predict_proba")):
                proba = model.predict_proba(input_df)[0]

            st.metric("Prediction", str(pred))
            if proba is not None:
                st.write("Probabilities:", proba)

            # SHAP explanation (KernelExplainer fallback)
            st.markdown("---")
            st.header("SHAP explanation")
            try:
                # Build predict function for raw inputs
                def predict_fn(x):
                    # x is 2D numpy array; map to DataFrame using train_X columns
                    df = pd.DataFrame(x, columns=train_X.columns)
                    return model.predict_proba(df)

                background = train_X.sample(n=min(50, len(train_X)), random_state=42).values
                explainer = shap.KernelExplainer(lambda x: predict_fn(x)[:, 1], background)
                shap_vals = explainer.shap_values(input_df.values, nsamples=100)

                # Plot bar for contribution
                fig, ax = plt.subplots(figsize=(8, 4))
                shap.summary_plot([shap_vals], features=input_df.values, feature_names=train_X.columns, show=False)
                st.pyplot(fig)
            except Exception as e:
                st.error(f"SHAP explanation failed: {e}")

            # LIME explanation
            st.markdown("---")
            st.header("LIME explanation")
            try:
                # LIME expects numeric arrays. Our pipeline has a preprocessor + classifier.
                # Use the pipeline's preprocessor to transform training data and the instance
                # so LIME works on numeric arrays and does not attempt arithmetic on strings.
                if hasattr(model, "named_steps") and "preproc" in model.named_steps and "clf" in model.named_steps:
                    preproc = model.named_steps["preproc"]
                    clf = model.named_steps["clf"]

                    # transform training data
                    preproc_train = preproc.transform(train_X)
                    # convert sparse -> dense if needed
                    try:
                        preproc_train = preproc_train.toarray()
                    except Exception:
                        preproc_train = np.asarray(preproc_train)

                    # transform the single instance
                    preproc_inst = preproc.transform(input_df)
                    try:
                        preproc_inst = preproc_inst.toarray()
                    except Exception:
                        preproc_inst = np.asarray(preproc_inst)

                    # try to build feature names for preprocessed features (handles one-hot)
                    preproc_feature_names = []
                    try:
                        # preproc.transformers_ contains tuples (name, transformer, columns)
                        for name, trans, cols in preproc.transformers_:
                            if name == "num":
                                preproc_feature_names.extend(cols)
                            elif name == "cat":
                                ohe = trans.named_steps.get("onehot") if hasattr(trans, "named_steps") else None
                                if ohe is not None:
                                    try:
                                        names = ohe.get_feature_names_out(cols)
                                    except Exception:
                                        # fallback generic names
                                        names = [f"{c}_{i}" for c in cols for i in range(getattr(ohe, "categories_", [ [] ])[0].__len__())]
                                    preproc_feature_names.extend(list(names))
                    except Exception:
                        preproc_feature_names = [f"f{i}" for i in range(preproc_train.shape[1])]

                    explainer = LimeTabularExplainer(
                        training_data=preproc_train,
                        feature_names=preproc_feature_names if len(preproc_feature_names) == preproc_train.shape[1] else None,
                        mode="classification",
                        discretize_continuous=False,
                    )

                    exp = explainer.explain_instance(preproc_inst[0], clf.predict_proba, num_features=min(10, preproc_train.shape[1]))
                    st.write(exp.as_list())
                else:
                    # If model is not a pipeline with preproc+clf, fall back to raw approach but warn user
                    st.error("Model pipeline missing 'preproc' and 'clf' steps; LIME needs numeric training data. Consider retraining with the provided script.")
            except Exception as e:
                st.error(f"LIME explanation failed: {e}")

        except Exception as e:
            st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()
