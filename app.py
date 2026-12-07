import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

st.set_page_config(
    page_title="Environmental Risk Classifier — Kelompok 6",
    page_icon="🌍",
    layout="wide",
)

def train_fallback_artifact():
    df = pd.read_csv("environmental_impact_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    risk_components = ["Air_Quality_Index", "Water_Pollution_Index", "CO2_Emissions_Tons", "Deforestation_Area_Ha"]
    minmax_bounds = {}
    for c in risk_components:
        c_min, c_max = float(df[c].min()), float(df[c].max())
        minmax_bounds[c] = (c_min, c_max)
        df[f"S_{c}"] = (df[c] - c_min) / (c_max - c_min)
    df["Risk_Score"] = sum(0.25 * df[f"S_{c}"] for c in risk_components) * 100
    df["Risk_Level"] = pd.qcut(df["Risk_Score"], q=3, labels=["Low", "Medium", "High"])
    df["AQI_Unhealthy"] = (df["Air_Quality_Index"] > 150).astype(int)

    cat_feats = ["Country", "Region"]
    other_num = [
        "Plastic_Waste_Tons", "Plastic_Recycled_Tons", "Burned_Waste_Tons",
        "Illegal_Dumping_Cases", "Trees_Cut", "Forest_Fires_Reported",
        "Population_Affected", "Government_Interventions", "Reforestation_Projects",
        "Waste_Collected_Tons", "Plastic_Bans_Enforced", "Awareness_Campaigns",
        "Monitoring_Stations", "Month",
    ]
    feats_A = risk_components + other_num
    feats_B = other_num
    feats_C = [c for c in feats_A if c != "Air_Quality_Index"]
    y = df["Risk_Level"].astype(str)
    idx_train, idx_test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)

    def make_pre(num_cols, scale=False):
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
            ("num", StandardScaler() if scale else "passthrough", num_cols),
        ])

    dt_A = Pipeline([("pre", make_pre(feats_A, False)), ("m", DecisionTreeClassifier(max_depth=7, random_state=42))]).fit(df.loc[idx_train, cat_feats + feats_A], y.loc[idx_train])
    dt_B = Pipeline([("pre", make_pre(feats_B, False)), ("m", DecisionTreeClassifier(max_depth=13, random_state=42))]).fit(df.loc[idx_train, cat_feats + feats_B], y.loc[idx_train])
    svm_A = Pipeline([("pre", make_pre(feats_A, True)), ("m", SVC(kernel="linear", C=10, probability=True, random_state=42))]).fit(df.loc[idx_train, cat_feats + feats_A], y.loc[idx_train])
    svm_B = Pipeline([("pre", make_pre(feats_B, True)), ("m", SVC(kernel="linear", C=1, probability=True, random_state=42))]).fit(df.loc[idx_train, cat_feats + feats_B], y.loc[idx_train])

    yc = df["AQI_Unhealthy"]
    tr_c, te_c = train_test_split(df.index, test_size=0.2, stratify=yc, random_state=42)
    dt_C = Pipeline([("pre", make_pre(feats_C, False)), ("m", DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42))]).fit(df.loc[tr_c, cat_feats + feats_C], yc.loc[tr_c])

    def eval_row(name, m, Xtr, ytr, Xte, yte):
        ptr, pte = m.predict(Xtr), m.predict(Xte)
        return {
            "Model": name,
            "Train Accuracy": accuracy_score(ytr, ptr),
            "Test Accuracy": accuracy_score(yte, pte),
            "Gap (Train-Test)": accuracy_score(ytr, ptr) - accuracy_score(yte, pte),
            "Test Macro-F1": f1_score(yte, pte, average="macro"),
            "Test Macro-Precision": precision_score(yte, pte, average="macro", zero_division=0),
            "Test Macro-Recall": recall_score(yte, pte, average="macro"),
        }

    eval_summary = [
        eval_row("Decision Tree Skenario A (depth=7, leakage)", dt_A, df.loc[idx_train, cat_feats + feats_A], y.loc[idx_train], df.loc[idx_test, cat_feats + feats_A], y.loc[idx_test]),
        eval_row("SVM Linear Skenario A (C=10, leakage)", svm_A, df.loc[idx_train, cat_feats + feats_A], y.loc[idx_train], df.loc[idx_test, cat_feats + feats_A], y.loc[idx_test]),
        eval_row("Decision Tree Skenario B (depth=13, bebas leakage)", dt_B, df.loc[idx_train, cat_feats + feats_B], y.loc[idx_train], df.loc[idx_test, cat_feats + feats_B], y.loc[idx_test]),
        eval_row("SVM Linear Skenario B (C=1, bebas leakage)", svm_B, df.loc[idx_train, cat_feats + feats_B], y.loc[idx_train], df.loc[idx_test, cat_feats + feats_B], y.loc[idx_test]),
        eval_row("Decision Tree Skenario C (AQ7, depth=4)", dt_C, df.loc[tr_c, cat_feats + feats_C], yc.loc[tr_c], df.loc[te_c, cat_feats + feats_C], yc.loc[te_c]),
    ]

    return {
        "model_dt_A": dt_A, "model_dt_B": dt_B, "model_dt_C": dt_C,
        "model_svm_A": svm_A, "model_svm_B": svm_B,
        "cat_feats": cat_feats, "feats_A": feats_A, "feats_B": feats_B, "feats_C": feats_C,
        "risk_components": risk_components, "minmax_bounds": minmax_bounds,
        "countries": sorted(df["Country"].unique().tolist()),
        "regions": sorted(df["Region"].unique().tolist()),
        "defaults": {c: float(df[c].median()) for c in feats_A},
        "ranges": {c: (float(df[c].min()), float(df[c].max())) for c in feats_A},
        "eval_summary": eval_summary,
        "depth_curve": [],
        "best_params": {"dt_A_depth": 7, "dt_B_depth": 13, "dt_C_depth": 4},
    }

@st.cache_resource
def load_artifact():
    if os.path.exists("model.pkl"):
        try:
            with open("model.pkl", "rb") as f:
                return pickle.load(f), "model.pkl"
        except Exception:
            pass
    return train_fallback_artifact(), "retrained_live"

art, source_mode = load_artifact()

st.title("🌍 Environmental Risk & AQI Classification App")
st.caption("Kelompok 6 — Environmental Indicators Analysis | Decision Tree & SVM Classifier (Week 13 Evaluation & Deployment)")

tab_pred, tab_eval = st.tabs(["🔮 Prediksi Interaktif", "📊 Evaluasi & Model Fit"])

with tab_pred:
    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        scenario = st.selectbox(
            "Pilih Skenario Pemodelan",
            [
                "Skenario B — Risk Level (Bebas Leakage, Independen)",
                "Skenario A — Risk Level (Semua Fitur / Rekonstruksi Skor)",
                "Skenario C — Prediksi AQI Unhealthy (>150, AQ7)",
            ],
        )
    with col_cfg2:
        if "Skenario C" in scenario:
            algo = st.selectbox("Algoritma", ["Decision Tree (Gini, depth=4)"])
        else:
            algo = st.selectbox("Algoritma", ["Decision Tree (Gini)", "SVM (Linear)"])

    st.subheader("Input Parameter Wilayah")
    d = art["defaults"]

    c1, c2, c3 = st.columns(3)
    with c1:
        country = st.selectbox("Country", art["countries"], index=art["countries"].index("Indonesia"))
        region = st.selectbox("Region", art["regions"], index=art["regions"].index("Urban"))
        month = st.slider("Month (Bulan)", 1, 12, 6)
        plastic_waste = st.number_input("Plastic Waste (Tons)", 0.0, 20000.0, float(round(d["Plastic_Waste_Tons"], 2)))
        plastic_recycled = st.number_input("Plastic Recycled (Tons)", 0.0, 10000.0, float(round(d["Plastic_Recycled_Tons"], 2)))
        burned_waste = st.number_input("Burned Waste (Tons)", 0.0, 10000.0, float(round(d["Burned_Waste_Tons"], 2)))
    with c2:
        waste_collected = st.number_input("Waste Collected (Tons)", 0.0, 15000.0, float(round(d["Waste_Collected_Tons"], 2)))
        illegal_dumping = st.number_input("Illegal Dumping Cases", 0, 20, int(round(d["Illegal_Dumping_Cases"])))
        trees_cut = st.number_input("Trees Cut", 0, 2000, int(round(d["Trees_Cut"])))
        forest_fires = st.number_input("Forest Fires Reported", 0, 15, int(round(d["Forest_Fires_Reported"])))
        pop_affected = st.number_input("Population Affected", 0, 150000, int(round(d["Population_Affected"])))
        gov_interventions = st.slider("Government Interventions", 0, 15, int(round(d["Government_Interventions"])))
    with c3:
        reforestation = st.slider("Reforestation Projects", 0, 10, int(round(d["Reforestation_Projects"])))
        plastic_ban = st.selectbox("Plastic Bans Enforced", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
        awareness = st.slider("Awareness Campaigns", 0, 20, int(round(d["Awareness_Campaigns"])))
        monitoring = st.slider("Monitoring Stations", 1, 60, int(round(d["Monitoring_Stations"])))

        if "Skenario A" in scenario or "Skenario C" in scenario:
            st.markdown("**Indikator Kualitas Lingkungan**")
            if "Skenario A" in scenario:
                aqi = st.slider("Air Quality Index (AQI)", 50.0, 200.0, float(round(d["Air_Quality_Index"], 1)))
            else:
                aqi = float(d["Air_Quality_Index"])
            wpi = st.slider("Water Pollution Index (WPI)", 30.0, 90.0, float(round(d["Water_Pollution_Index"], 1)))
            co2 = st.number_input("CO2 Emissions (Tons)", 1000.0, 10000.0, float(round(d["CO2_Emissions_Tons"], 1)))
            deforest = st.slider("Deforestation Area (Ha)", 0.5, 20.0, float(round(d["Deforestation_Area_Ha"], 1)))
        else:
            aqi, wpi, co2, deforest = (
                float(d["Air_Quality_Index"]),
                float(d["Water_Pollution_Index"]),
                float(d["CO2_Emissions_Tons"]),
                float(d["Deforestation_Area_Ha"]),
            )

    row_dict = {
        "Country": country, "Region": region,
        "Air_Quality_Index": aqi, "Water_Pollution_Index": wpi,
        "CO2_Emissions_Tons": co2, "Deforestation_Area_Ha": deforest,
        "Plastic_Waste_Tons": plastic_waste, "Plastic_Recycled_Tons": plastic_recycled,
        "Burned_Waste_Tons": burned_waste, "Illegal_Dumping_Cases": illegal_dumping,
        "Trees_Cut": trees_cut, "Forest_Fires_Reported": forest_fires,
        "Population_Affected": pop_affected, "Government_Interventions": gov_interventions,
        "Reforestation_Projects": reforestation, "Waste_Collected_Tons": waste_collected,
        "Plastic_Bans_Enforced": plastic_ban, "Awareness_Campaigns": awareness,
        "Monitoring_Stations": monitoring, "Month": month,
    }

    if st.button("Jalankan Prediksi", type="primary"):
        if "Skenario A" in scenario:
            feats = art["cat_feats"] + art["feats_A"]
            model = art["model_dt_A"] if "Decision Tree" in algo else art["model_svm_A"]
            X_in = pd.DataFrame([row_dict])[feats]
            pred = model.predict(X_in)[0]
            proba = model.predict_proba(X_in)[0]
            classes = list(model.classes_)

            # Hitung rumus aktual Environmental Risk Score sebagai referensi
            bounds = art["minmax_bounds"]
            exact_score = sum(
                0.25 * (row_dict[c] - bounds[c][0]) / (bounds[c][1] - bounds[c][0])
                for c in art["risk_components"]
            ) * 100

            st.success(f"Hasil Prediksi Risk Level ({algo} — Skenario A): **{pred}**")
            st.metric("Environmental Risk Score Terhitung (0–100)", f"{exact_score:.2f}")
            st.bar_chart(pd.Series(proba, index=classes))
            st.info("Catatan: Skenario A memasukkan 4 komponen pembentuk skor (target leakage), sehingga hanya merekonstruksi rumus Risk Score.")

        elif "Skenario B" in scenario:
            feats = art["cat_feats"] + art["feats_B"]
            model = art["model_dt_B"] if "Decision Tree" in algo else art["model_svm_B"]
            X_in = pd.DataFrame([row_dict])[feats]
            pred = model.predict(X_in)[0]
            proba = model.predict_proba(X_in)[0]
            classes = list(model.classes_)

            st.success(f"Hasil Prediksi Risk Level ({algo} — Skenario B): **{pred}**")
            st.bar_chart(pd.Series(proba, index=classes))
            st.warning(
                "Catatan Evaluasi: Pada Skenario B (bebas leakage), akurasi uji berada di kisaran 32,3%–35,3% "
                "(setara tebakan acak 33,33%) karena korelasi antarvariabel di dataset hampir nol. "
                "Prediksi hanya bersifat demonstratif."
            )

        else:
            feats = art["cat_feats"] + art["feats_C"]
            model = art["model_dt_C"]
            X_in = pd.DataFrame([row_dict])[feats]
            pred = int(model.predict(X_in)[0])
            proba = model.predict_proba(X_in)[0]
            label_txt = "Unhealthy (AQI > 150)" if pred == 1 else "Not Unhealthy (AQI ≤ 150)"
            st.success(f"Hasil Prediksi Skenario C (AQ7): **{label_txt}**")
            st.write(f"Probabilitas AQI ≤ 150: **{proba[0]:.1%}** | Probabilitas AQI > 150: **{proba[1]:.1%}**")
            st.warning(
                "Catatan Evaluasi: Akurasi uji Decision Tree Skenario C (55,50%) masih di bawah baseline mayoritas "
                "(66,17%), sehingga belum layak dijadikan sistem peringatan dini prediktif."
            )

with tab_eval:
    st.subheader("Ringkasan Evaluasi Model (Train vs Test)")
    eval_df = pd.DataFrame(art["eval_summary"])
    st.dataframe(eval_df.style.format({
        "Train Accuracy": "{:.4f}", "Test Accuracy": "{:.4f}",
        "Gap (Train-Test)": "{:.4f}", "Test Macro-F1": "{:.4f}",
        "Test Macro-Precision": "{:.4f}", "Test Macro-Recall": "{:.4f}",
    }), use_container_width=True)

    if art.get("depth_curve"):
        st.subheader("Kurva Underfitting vs Overfitting (Decision Tree per max_depth)")
        dc = pd.DataFrame(art["depth_curve"]).set_index("max_depth")
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Skenario A (Semua Fitur)**")
            st.line_chart(dc[["Train_A", "Val_A"]])
        with c_r:
            st.markdown("**Skenario B (Bebas Leakage)**")
            st.line_chart(dc[["Train_B", "Val_B"]])

    st.markdown("""
    ### Interpretasi Model Fit (Underfit / Overfit / Good Fit)
    - **Skenario A (Decision Tree `max_depth=7`):** Pada `max_depth` 1–3 terjadi **underfitting** (train & validasi sama-sama rendah). Pada `max_depth > 7`, akurasi latih mendekati 1,00 sementara validasi turun (**overfitting**). Titik `max_depth=7` memberi keseimbangan terbaik (*reasonable fit* untuk rekonstruksi aturan skor, Test Accuracy = 79,33%; SVM Linear mencapai 98,83% karena rumus skor bersifat linear).
    - **Skenario B (Bebas Leakage, `max_depth=13`):** Terjadi **overfitting berat terhadap noise** (Train Accuracy jauh lebih tinggi dari Test Accuracy 35,33% yang setara tebakan acak 33,33%). Penyebab utamanya adalah sifat data yang hampir independen (`|r| <= 0,048`).
    - **Skenario C (AQ7, `max_depth=4`):** Test Accuracy 55,50% (di bawah baseline mayoritas 66,17%) dan Macro-F1 0,4677 — menunjukkan **underfitting/ketiadaan sinyal prediktif** dari fitur non-AQI.
    """)
