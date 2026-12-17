import html as _html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import ml_project as ml

APP_NAME = "DataLab: Supervised & Unsupervised Learning"
MAX_FEATURES = 30
MAX_ROWS_TEXT = f"{ml.MAX_ROWS:,}".replace(",", ".")
MEMBERS = [
    ("Faya Syifa Nuraini", "24031030010", "Penyusunan Kode, Revisi README, Penambahan Upload Data, Penambahan Desain"),
    ("Santang Sayidina Iqbar", "24031030012", "Home, Upload Data, Preprocessing, Penyusunan Kode, Deployment"),
    ("Rizky Indra Setiawan", "24031030013", "Testing, Debugging"),
    ("Jovita Ananda Nariswari", "24031030020", "README, Repository GitHub, Penyusunan Kode"),
    ("Yuyun Andini Susilowati", "24031030022", "Desain UI/UX, Home, dan Penyajian Hasil"),
]
PAGES = ["Home", "Upload Data", "Supervised", "Unsupervised", "Results"]

st.set_page_config(page_title=APP_NAME, page_icon="✦", layout="wide")
state = st.session_state

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root{--deep:#5A1B18;--cream:#F7EDE6;--coral:#FF8A6B;--card:rgba(255,255,255,.09);--line:rgba(255,255,255,.2)}
html,body,[class*="css"],.stApp,button,input,textarea,select{font-family:'Poppins','Segoe UI',sans-serif !important}
.stApp{background:radial-gradient(1200px 600px at 85% -10%,#A63A30 0%,transparent 60%),linear-gradient(160deg,#8A2E27 0%,#5A1B18 100%) !important;background-attachment:fixed !important}
[data-testid="stHeader"]{background:transparent !important}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:4rem}
h1,h2,h3,h4{font-family:'Poppins','Segoe UI',sans-serif !important;font-weight:700 !important;letter-spacing:-.02em;color:#fff}
h3{font-size:1.5rem !important;margin-top:1.2rem !important}
p,label,li{color:#FFF4EE}

/* sidebar */
[data-testid="stSidebar"]{background:rgba(40,10,9,.55) !important;backdrop-filter:blur(8px);border-right:1px solid var(--line)}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.35rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.6rem 1rem;border-radius:999px;border:1px solid transparent;transition:background .15s;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.1)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:var(--cream);border-color:var(--cream)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) *{color:var(--deep) !important;font-weight:600}
[data-testid="stRadioOption"]>div>div:first-child{display:none !important}
.brand{display:flex;align-items:center;gap:.6rem;font-size:1.35rem;font-weight:700;color:#fff;margin:.2rem 0 1.2rem}
.brand b{display:inline-grid;place-items:center;width:2.1rem;height:2.1rem;border-radius:.7rem;background:var(--cream);color:var(--deep);font-size:1.1rem}
.chip{margin-top:1.4rem;padding:.8rem 1rem;border-radius:18px;background:var(--card);border:1px solid var(--line);font-size:.85rem;line-height:1.45;word-break:break-all}
.chip small{opacity:.8}

/* hero */
.hero{position:relative;isolation:isolate;margin:.5rem 0 2rem;padding-bottom:.5rem}
.hero::after{content:"";position:absolute;z-index:-1;right:-20px;top:-30px;width:260px;height:260px;border-radius:50%;background:radial-gradient(circle at 30% 28%,#FFB9A3,#D8553F 55%,#7A241D);opacity:.5}
.hero::before{content:"";position:absolute;z-index:-1;right:130px;top:90px;width:110px;height:190px;border-radius:60px;background:linear-gradient(160deg,#F7EDE6,#C7604B);opacity:.35;transform:rotate(28deg)}
.hero h1{padding:0 !important;font-size:clamp(1.7rem,3.4vw,2.7rem);line-height:1.15;font-weight:700;margin:0;color:#fff;max-width:40rem}
.hero h1.lead{font-size:clamp(1.6rem,3.6vw,2.7rem);font-weight:600;margin-top:.6rem;max-width:32rem;line-height:1.2}
.hero p{max-width:34rem;font-size:1.06rem;line-height:1.6;opacity:.92;margin:1.1rem 0 0}
.pills{display:inline-flex;gap:.5rem;background:var(--cream);padding:.45rem .6rem;border-radius:999px;margin-top:1.3rem;flex-wrap:wrap}
.pills span{padding:.3rem .85rem;border-radius:999px;background:#fff;color:var(--deep) !important;font-size:.85rem;font-weight:600}
@media(max-width:900px){.hero::before,.hero::after{display:none}}

/* cards */
.card{background:var(--card);border:1px solid var(--line);border-radius:26px;padding:1.4rem 1.5rem;min-height:195px}
.card.empty,.card.tip{min-height:0}
.stButton{margin-top:.9rem}
.card h3{margin:0 0 .4rem !important;font-size:1.3rem !important}
.card p{margin:0;opacity:.88;line-height:1.55;font-size:.95rem}
.card.empty{text-align:center;padding:2.2rem 1.5rem;margin:1rem 0}
.card.tip{padding:1.1rem 1.3rem}
.card.tip h3{font-size:1.05rem !important;margin-bottom:.5rem !important}
.card.tip p{font-size:.88rem;margin-bottom:.5rem}
.member{display:flex;align-items:center;gap:.9rem;background:var(--card);border:1px solid var(--line);border-radius:22px;padding:.9rem 1.1rem;margin-bottom:.7rem}
.member .av{flex:none;display:grid;place-items:center;width:2.8rem;height:2.8rem;border-radius:50%;background:var(--cream);color:var(--deep);font-weight:700}
.member .nm{font-weight:600;font-size:1.02rem;color:#fff}
.member .meta{font-size:.85rem;opacity:.85;line-height:1.4}
.pagehead{margin-bottom:1.4rem}
.pagehead h2{margin:0 !important;font-size:clamp(2rem,4.5vw,3.3rem) !important;line-height:1.1}
.pagehead p{margin:.5rem 0 0;opacity:.88;max-width:36rem}

/* KPI */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1rem;margin:.6rem 0 1.2rem}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:24px;padding:1.05rem 1.3rem}
.kpi .k{font-size:.85rem;opacity:.85}
.kpi .v{font-size:2rem;font-weight:700;line-height:1.2;color:#fff;margin-top:.2rem}

/* tables */
.tbl-wrap{overflow:auto;max-height:440px;border-radius:22px;border:1px solid var(--line);background:rgba(30,6,5,.35);margin:.4rem 0 .8rem}
.dl-table{width:100%;border-collapse:separate;border-spacing:0;font-size:.88rem}
.dl-table th{position:sticky;top:0;z-index:1;background:var(--cream);color:var(--deep) !important;padding:.75rem 1.1rem;text-align:left;font-weight:700;white-space:nowrap}
.dl-table td{padding:.6rem 1.1rem;border-top:1px solid rgba(255,255,255,.1);white-space:nowrap;color:#FFF4EE}
.dl-table tbody tr:nth-child(even) td{background:rgba(255,255,255,.04)}
.dl-table tbody tr:hover td{background:rgba(255,255,255,.13)}

/* buttons */
.stButton>button,.stDownloadButton>button{border-radius:999px;padding:.65rem 1.7rem;font-weight:600;border:none;background:var(--cream);color:var(--deep) !important;transition:transform .12s,box-shadow .12s}
.stButton>button *,.stDownloadButton>button *{color:var(--deep) !important}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(0,0,0,.28);background:#fff}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#FFA58A,#FF6B4A);box-shadow:0 6px 18px rgba(255,107,74,.35)}
.stButton>button[kind="primary"] *,button[data-testid="stBaseButton-primary"] *{color:#3A0F0C !important}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{outline:3px solid #fff;outline-offset:2px}
.stDownloadButton>button{background:transparent;border:2px solid var(--cream)}
.stDownloadButton>button *{color:var(--cream) !important}
.stDownloadButton>button:hover{background:var(--cream)}
.stDownloadButton>button:hover *{color:var(--deep) !important}

/* inputs */
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="base-input"]{border-radius:18px !important;background:rgba(30,6,5,.35) !important;border:1px solid var(--line) !important}
[data-baseweb="tag"]{background:var(--cream) !important;border-radius:999px !important}
[data-baseweb="tag"] *{color:var(--deep) !important;font-weight:600}
[data-testid="stFileUploaderDropzone"]{border:2px dashed rgba(255,255,255,.5);border-radius:26px;background:var(--card);padding:1.8rem}
[data-testid="stFileUploaderDropzone"] button{background:var(--cream);color:var(--deep) !important;border-radius:999px;border:none}
[data-testid="stFileUploaderDropzone"] button *{color:var(--deep) !important}
[data-testid="stAlert"]{border-radius:20px;background:rgba(255,255,255,.12) !important;border:1px solid var(--line)}
[data-testid="stImage"] img{border-radius:22px}
[data-testid="stCaptionContainer"] *{opacity:.85}
button[role="tab"]{border-radius:999px;padding:.45rem 1.2rem;background:rgba(255,255,255,.08);margin-right:.5rem}
button[role="tab"][aria-selected="true"]{background:var(--cream)}
button[role="tab"][aria-selected="true"] *{color:var(--deep) !important;font-weight:600}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none}
hr{border-color:var(--line)}

/* komponen Streamlit versi baru */
[data-tag]{background:var(--cream) !important;border-radius:999px !important}
[data-tag] *{color:var(--deep) !important;font-weight:600}
[data-testid="stTab"]{border-radius:999px;padding:.5rem 1.3rem;background:rgba(255,255,255,.08);margin-right:.5rem;border:none}
[data-testid="stTab"][data-selected="true"],[data-testid="stTab"][aria-selected="true"]{background:var(--cream)}
[data-testid="stTab"][aria-selected="true"] *{color:var(--deep) !important;font-weight:600}
.react-aria-SelectionIndicator{display:none !important}
[role="tablist"]{border-bottom:none !important;gap:.2rem}
[data-testid="stAlertContainer"]{background:rgba(255,255,255,.14) !important;border:1px solid var(--line);border-radius:20px}
[data-testid="stAlertContainer"] *{color:#FFF4EE !important}
[data-testid="stMarkdownContainer"] *,[data-testid="stWidgetLabel"] *,[data-testid="stCaptionContainer"] *,button p{font-family:'Poppins','Segoe UI',sans-serif !important}
[data-testid="stCaptionContainer"] *{opacity:1;color:#F3D9CF !important}

/* buka-tutup sidebar */
[data-testid="stSidebarCollapseButton"] button{opacity:1 !important;visibility:visible !important;width:2.4rem;height:2.4rem;border-radius:50%;background:rgba(247,237,230,.16);transition:background .15s}
[data-testid="stSidebarCollapseButton"] button:hover{background:rgba(247,237,230,.32)}
[data-testid="stSidebarCollapseButton"] button *{color:var(--cream) !important}
button[data-testid="stExpandSidebarButton"]{width:2.7rem;height:2.7rem;border-radius:.95rem;background:var(--cream) !important;box-shadow:0 6px 16px rgba(0,0,0,.3);display:grid;place-items:center;margin:.3rem 0 0 .4rem;transition:transform .12s}
button[data-testid="stExpandSidebarButton"]:hover{transform:scale(1.07)}
button[data-testid="stExpandSidebarButton"] span{display:none}
button[data-testid="stExpandSidebarButton"]::after{content:"✦";color:var(--deep);font-size:1.25rem;font-weight:700;line-height:1}
[data-testid="stToolbar"] *{color:var(--cream) !important}
.member .meta{color:#F3D9CF;opacity:1}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(s):
    """Tulis HTML satu baris (baris berspasi di awal dianggap kode oleh markdown)."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def go(p):
    state.page = p


def head(title):
    H(f'<div class="pagehead"><h2>{title}</h2></div>')


def fmt(v):
    return str(int(v)) if isinstance(v, (int, np.integer)) else f"{float(v):.4f}"


def kpis(metrics):
    cells = "".join(f'<div class="kpi"><div class="k">{_html.escape(str(k))}</div><div class="v">{fmt(v)}</div></div>'
                    for k, v in metrics.items())
    H(f'<div class="kpis">{cells}</div>')


def table(df, max_rows=200, index=False):
    t = df.head(max_rows).to_html(index=index, classes="dl-table", border=0, na_rep="–",
                                  float_format=lambda v: f"{v:.4f}".rstrip("0").rstrip("."))
    H(f'<div class="tbl-wrap">{t}</div>')
    if len(df) > max_rows:
        st.caption(f"Menampilkan {max_rows} dari {len(df):,} baris.")


def show_plot(fig):
    fig.patch.set_facecolor("#F7EDE6")
    for ax in fig.axes:
        ax.set_facecolor("#FFF9F6")
        for im in ax.images:  # confusion matrix: palet merah, angka tetap terbaca
            im.set_cmap("Reds")
            for t in ax.texts:
                try:
                    t.set_color("white" if im.norm(float(t.get_text())) > 0.5 else "#5A1B18")
                except ValueError:
                    pass
    st.pyplot(fig)
    plt.close(fig)


def need_data():
    if "df" not in state:
        st.info("Unggah dataset dulu di menu Upload Data.")
        st.stop()
    return state.df


with st.sidebar:
    H('<div class="brand"><b>✦</b>DataLab</div>')
    page = st.radio("Menu", PAGES, key="page", label_visibility="collapsed")


if page == "Home":
    H('<div class="hero"><h1>DataLab: Supervised &amp; Unsupervised Learning</h1>'
      '<p>Aplikasi untuk analisis supervised dan unsupervised learning dari file CSV, tanpa menulis kode.</p></div>')
    st.subheader("Anggota kelompok")
    for name, nim, task in MEMBERS:
        ini = "".join(w[0] for w in name.split()[:2]).upper()
        H(f'<div class="member"><div class="av">{_html.escape(ini)}</div><div>'
          f'<div class="nm">{_html.escape(name)}</div>'
          f'<div class="meta">{_html.escape(nim)} · {_html.escape(task)}</div></div></div>')
    st.write("Pilih modul lewat menu di bawah atau samping. Mulai dari Upload Data.")
    for col, t in zip(st.columns(3, gap="medium"), ["Upload Data", "Supervised", "Unsupervised"]):
        with col:
            st.button(t, key=f"go_{t}", on_click=go, args=(t,))

elif page == "Upload Data":
    head("Upload data")
    file = st.file_uploader(f"File CSV (maks. {ml.MAX_MB} MB, {MAX_ROWS_TEXT} baris)", type="csv", max_upload_size=ml.MAX_MB)
    if file and file.file_id != state.get("file_id"):
        try:
            if file.size > ml.MAX_MB * 1024 * 1024:
                raise ValueError(f"Ukuran file maksimal {ml.MAX_MB} MB.")
            df = pd.read_csv(file)
            if len(df) > ml.MAX_ROWS or df.empty:
                raise ValueError(f"Jumlah baris harus 1 sampai {MAX_ROWS_TEXT}.")
            if df.shape[1] < 2:
                raise ValueError("Hanya 1 kolom yang terbaca. Pastikan pemisah kolom CSV adalah koma.")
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
                st.caption("Dataset sebelumnya masih dipakai.")
    if "df" in state:
        df = state.df
        kpis({"Observasi": len(df), "Variabel": df.shape[1], "Missing values": int(df.isna().sum().sum())})
        table(df.head(20))
        table(pd.DataFrame({"Variabel": df.columns, "Tipe": df.dtypes.astype(str).values,
                            "Missing": df.isna().sum().values}), max_rows=60)

elif page == "Supervised":
    head("Supervised learning")
    df = need_data()
    c1, c2 = st.columns(2)
    with c1:
        task_label = st.selectbox("Jenis kasus", ["Klasifikasi", "Regresi"])
    task = "classification" if task_label == "Klasifikasi" else "regression"
    with c2:
        target = st.selectbox("Target", df.columns)
    features = st.multiselect(f"Fitur (maks. {MAX_FEATURES})", [c for c in df.columns if c != target],
                              max_selections=MAX_FEATURES)
    if task == "classification":
        options = ["Logistic Regression", "Random Forest"]
    else:
        options = ["Random Forest"]
    c1, c2 = st.columns(2)
    with c1:
        name = st.selectbox("Algoritma", options)
    with c2:
        test = st.slider("Proporsi testing (%)", 10, 50, 20, 5)
    if task == "regression":
        st.caption("Untuk regresi, algoritma yang tersedia hanya Random Forest.")
    st.caption(f"Training {100 - test}%, testing {test}%")
    params = {}
    p1, p2 = st.columns(2)
    if name == "Random Forest":
        algo = "random_forest"
        with p1:
            params["n_estimators"] = st.slider("Jumlah pohon", 10, 300, 100, 10)
        with p2:
            params["max_depth"] = st.slider("Kedalaman maksimum", 1, 30, 10)
    else:
        algo = "linear"
        with p1:
            params["C"] = st.number_input("C (kebalikan regularisasi)", 0.01, 100.0, 1.0)
    if st.button("Jalankan analisis", type="primary"):
        if not features:
            st.warning("Pilih minimal satu fitur.")
        else:
            state.pop("sup", None)
            try:
                _, metrics, result = ml.run_supervised(df, target, features, task, algo, test / 100, **params)
                state.sup = (f"{name}, target {target}", task, metrics, result)
                st.success("Selesai. Lihat menu Results.")
                kpis(metrics)
            except Exception as e:
                st.error(f"Analisis gagal: {e}")

elif page == "Unsupervised":
    head("Unsupervised learning")
    df = need_data()
    features = st.multiselect(f"Fitur clustering (maks. {MAX_FEATURES})", df.columns, max_selections=MAX_FEATURES)
    name = st.selectbox("Algoritma", ["K-Means", "Gaussian Mixture Model (GMM)", "DBSCAN"])
    p1, p2 = st.columns(2)
    if name == "K-Means":
        with p1:
            algo, params = "kmeans", {"n_clusters": st.slider("Jumlah cluster", 2, 10, 3)}
    elif name == "DBSCAN":
        algo = "dbscan"
        with p1:
            eps = st.number_input("eps", 0.05, 20.0, 0.5, 0.05)
        with p2:
            ms = st.slider("min_samples", 2, 30, 5)
        params = {"eps": eps, "min_samples": ms}
    else:
        algo = "gmm"
        with p1:
            nc = st.slider("Jumlah komponen", 2, 10, 3)
        with p2:
            cov = st.selectbox("Tipe kovarians", ["full", "tied", "diag", "spherical"])
        params = {"n_components": nc, "covariance_type": cov}
    if st.button("Jalankan clustering", type="primary"):
        if not features:
            st.warning("Pilih minimal satu fitur.")
        else:
            state.pop("clu", None)
            try:
                metrics, result, X = ml.run_clustering(df, features, algo, **params)
                state.clu = (name, metrics, result, X)
                st.success("Selesai. Lihat menu Results.")
                kpis(metrics)
            except Exception as e:
                st.error(f"Clustering gagal: {e}")

else:
    head("Results")

    def sup_view():
        title, task, metrics, result = state.sup
        st.subheader(title)
        kpis(metrics)
        table(result)
        a, _ = st.columns([3, 2])
        with a:
            show_plot(ml.plot_supervised(result, task))
        st.download_button("Unduh hasil prediksi (CSV)", result.to_csv(index=False), "prediksi.csv", "text/csv")

    def clu_view():
        title, metrics, result, X = state.clu
        st.subheader(title)
        kpis(metrics)
        st.caption("Label -1 berarti noise (DBSCAN).")
        table(result)
        a, _ = st.columns([3, 2])
        with a:
            show_plot(ml.plot_clusters(X, result["cluster"]))
        st.download_button("Unduh hasil clustering (CSV)", result.to_csv(index=False), "clustering.csv", "text/csv")

    if "sup" not in state and "clu" not in state:
        st.info("Belum ada hasil. Jalankan analisis dulu.")
    elif "sup" in state and "clu" in state:
        t1, t2 = st.tabs(["Supervised", "Unsupervised"])
        with t1:
            sup_view()
        with t2:
            clu_view()
    elif "sup" in state:
        sup_view()
    else:
        clu_view()