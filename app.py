import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import ml_project as ml

APP_NAME = "DataLab: Supervised & Unsupervised Learning"
MEMBERS = [("Faya Syifa Nuraini", "24031030010", "Tugas"), ("Santang Sayidina Iqbar", "24031030012", "Home, Upload Data, Preprocessing, Penyusunan Kode"), ("Rizky Indra Setiawan", "24031030013", "Tugas"), ("Jovita Ananda Nariswari", "24031030020", "README, Repository GitHub, Penyusunan Kode"), ("Yuyun Andini Susilowati", "24031030022", "Tugas")]

st.set_page_config(page_title=APP_NAME, layout="wide")
state = st.session_state
page = st.sidebar.radio("Menu", ["Home", "Upload Data", "Supervised", "Unsupervised", "Results"])


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_metrics(metrics):
    st.dataframe(pd.DataFrame({"Metrik": list(metrics), "Nilai": [round(float(v), 4) for v in metrics.values()]}),
                 hide_index=True)


def need_data():
    if "df" not in state:
        st.info("Unggah dataset dulu di menu Upload Data.")
        st.stop()
    return state.df


if page == "Home":
    st.title(APP_NAME)
    st.write("Aplikasi untuk analisis supervised dan unsupervised learning dari file CSV, tanpa menulis kode.")
    st.subheader("Anggota kelompok")
    st.table(pd.DataFrame(MEMBERS, columns=["Nama", "NIM", "Tugas"]))
    st.write("Pilih modul lewat menu di samping. Mulai dari Upload Data.")

elif page == "Upload Data":
    st.header("Upload data")
    file = st.file_uploader("File CSV (maks. 5 MB, 5.000 baris)", type="csv")
    if file and file.file_id != state.get("file_id"):
        try:
            if file.size > ml.MAX_MB * 1024 * 1024:
                raise ValueError("Ukuran file maksimal 5 MB.")
            df = pd.read_csv(file)
            if len(df) > ml.MAX_ROWS or df.empty:
                raise ValueError("Jumlah baris harus 1 sampai 5.000.")
            if df.shape[1] > 30:
                raise ValueError("Jumlah variabel maksimal 30.")
            for c in df.select_dtypes(include="bool"):
                df[c] = df[c].astype(str)
            for key in ("sup", "clu"):
                state.pop(key, None)
            state.df, state.file_id = df, file.file_id
        except Exception as e:
            st.error(f"File tidak bisa dipakai: {e}")
    if "df" in state:
        df = state.df
        a, b, c = st.columns(3)
        a.metric("Observasi", len(df))
        b.metric("Variabel", df.shape[1])
        c.metric("Missing values", int(df.isna().sum().sum()))
        st.dataframe(df.head(20))
        st.dataframe(pd.DataFrame({"Tipe": df.dtypes.astype(str), "Missing": df.isna().sum()}))

elif page == "Supervised":
    st.header("Supervised learning")
    df = need_data()
    task_label = st.selectbox("Jenis kasus", ["Klasifikasi", "Regresi"])
    task = "classification" if task_label == "Klasifikasi" else "regression"
    target = st.selectbox("Target", df.columns)
    features = st.multiselect("Fitur (maks. 30)", [c for c in df.columns if c != target], max_selections=30)
    linear = "Logistic Regression" if task == "classification" else "Ridge Regression"
    name = st.selectbox("Algoritma", [linear, "Random Forest"])
    params = {}
    if name == "Random Forest":
        algo = "random_forest"
        params["n_estimators"] = st.slider("Jumlah pohon", 10, 300, 100, 10)
        params["max_depth"] = st.slider("Kedalaman maksimum", 1, 30, 10)
    else:
        algo = "linear"
        if task == "classification":
            params["C"] = st.number_input("C (kebalikan regularisasi)", 0.01, 100.0, 1.0)
    test = st.slider("Proporsi testing (%)", 10, 50, 20, 5)
    st.caption(f"Training {100 - test}%, testing {test}%")
    if st.button("Jalankan analisis", type="primary"):
        state.pop("sup", None)
        try:
            _, metrics, result = ml.run_supervised(df, target, features, task, algo, test / 100, **params)
            state.sup = (f"{name}, target {target}", task, metrics, result)
            st.success("Selesai. Lihat menu Results.")
            show_metrics(metrics)
        except Exception as e:
            st.error(f"Analisis gagal: {e}")

elif page == "Unsupervised":
    st.header("Unsupervised learning")
    df = need_data()
    features = st.multiselect("Fitur clustering (maks. 30)", df.columns, max_selections=30)
    name = st.selectbox("Algoritma", ["K-Means", "Gaussian Mixture (Advanced)", "DBSCAN"])
    if name == "K-Means":
        algo, params = "kmeans", {"n_clusters": st.slider("Jumlah cluster", 2, 10, 3)}
    elif name == "DBSCAN":
        algo = "dbscan"
        params = {"eps": st.number_input("eps", 0.05, 20.0, 0.5, 0.05),
                  "min_samples": st.slider("min_samples", 2, 30, 5)}
    else:
        algo = "gmm"
        params = {"n_components": st.slider("Jumlah komponen", 2, 10, 3),
                  "covariance_type": st.selectbox("Tipe kovarians", ["full", "tied", "diag", "spherical"])}
    if st.button("Jalankan clustering", type="primary"):
        state.pop("clu", None)
        try:
            metrics, result, X = ml.run_clustering(df, features, algo, **params)
            state.clu = (name, metrics, result, X)
            st.success("Selesai. Lihat menu Results.")
            show_metrics(metrics)
        except Exception as e:
            st.error(f"Clustering gagal: {e}")

else:
    st.header("Results")
    if "sup" not in state and "clu" not in state:
        st.info("Belum ada hasil. Jalankan analisis dulu.")
    if "sup" in state:
        title, task, metrics, result = state.sup
        st.subheader(title)
        show_metrics(metrics)
        st.dataframe(result)
        show_plot(ml.plot_supervised(result, task))
        st.download_button("Unduh hasil prediksi (CSV)", result.to_csv(index=False), "prediksi.csv", "text/csv")
    if "clu" in state:
        title, metrics, result, X = state.clu
        st.subheader(title)
        show_metrics(metrics)
        st.caption("Label -1 berarti noise (DBSCAN).")
        st.dataframe(result)
        show_plot(ml.plot_clusters(X, result["cluster"]))
        st.download_button("Unduh hasil clustering (CSV)", result.to_csv(index=False), "clustering.csv", "text/csv")
