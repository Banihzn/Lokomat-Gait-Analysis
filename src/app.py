"""Lokomat – terapist karar destek paneli (Streamlit).
Çalıştırma:  streamlit run app.py
Beklenen yapı: aynı klasörde lokomat_core.py, models/*.joblib, seans_olcutleri.csv
Veri kökü: LOKOMAT_ROOT ortam değişkeni ya da patients.csv'nin bulunduğu klasör."""
import os, glob, joblib
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import lokomat_core as lc

st.set_page_config(page_title="Lokomat karar destek", layout="wide")
ROOT = os.environ.get("LOKOMAT_ROOT") or lc.find_root()
MODEL_DIR = os.environ.get("LOKOMAT_MODELS", "models")
LABEL = {"hip_r_deg": "Sağ kalça", "hip_l_deg": "Sol kalça", "knee_r_deg": "Sağ diz", "knee_l_deg": "Sol diz"}

@st.cache_data
def load_tables():
    pat = pd.read_csv(os.path.join(ROOT, "patients.csv")); ses = pd.read_csv(os.path.join(ROOT, "sessions.csv"))
    met = pd.read_csv("seans_olcutleri.csv") if os.path.exists("seans_olcutleri.csv") else None
    return pat, ses, met

@st.cache_resource
def load_models():
    out = {}
    for p in sorted(glob.glob(os.path.join(MODEL_DIR, "*.joblib"))):
        out[os.path.basename(p)[:-7]] = joblib.load(p)      # modeller yeniden eğitilmez
    return out

@st.cache_data
def load_session(session_id):
    pat, ses, _ = load_tables()
    row = ses[ses.session_id == session_id].iloc[0]
    g, off, fl, cau, res = lc.session_windows(ROOT, row, max_windows=2000)
    return g, off, fl, res

pat, ses, met = load_tables(); models = load_models()
st.title("Lokomat · terapist karar destek paneli")
st.caption("Veri sentetiktir (RehabSynth v1.0). Sonuçlar klinik doğrulama anlamına gelmez.")
if not models:
    st.error(f"'{MODEL_DIR}' klasöründe kayıtlı model (.joblib) yok. Önce notebook'u çalıştırın."); st.stop()

# ---- kenar çubuğu: hasta, seans, model ----
with st.sidebar:
    grp = st.radio("Bölüm", ["val", "train"], format_func=lambda s: "Doğrulama hastaları" if s == "val" else "Eğitim hastaları")
    pids = pat[pat.split == grp].patient_id.tolist()
    pid = st.selectbox("Hasta", pids)
    prow = pat[pat.patient_id == pid].iloc[0]
    sess_ids = ses[ses.patient_id == pid].sort_values("session_no").session_id.tolist()
    sid = st.selectbox("Seans", sess_ids, format_func=lambda s: "S" + s.split("_S")[1])
    mname = st.radio("Model", list(models.keys()))
    side = {"R": "sağ", "L": "sol", "-": "yok (referans)"}[prow.affected_side]
    st.markdown(f"**Profil:** P{prow.profile} · {prow.profile_name}  \n**Etkilenen taraf:** {side}  \n"
                f"**Yaş/cinsiyet:** {int(prow.age_y)} / {prow.sex}")
    srow = ses[ses.session_id == sid].iloc[0]
    st.markdown(f"**Ayarlar:** hız {srow.speed_kmh} km/h · BWS %{srow.bws_pct:.0f} · GF %{srow.gf_pct:.0f}")

g, off, fl, res = load_session(sid)
X, y_delta, last, y_abs, tidx = res
model = models[mname]
pred = lc.predict_abs(model, X, last)
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Hareket analizi", "Performans ölçütleri", "Tahmin", "Açıklanabilirlik", "Gelişim takibi"])

# ---- 1) ham ve temiz hareket ----
with tab1:
    ch = st.selectbox("Kanal", lc.ANG, format_func=LABEL.get)
    t0 = st.slider("Başlangıç (s)", 30, 550, 120); sl = slice(int(t0 * lc.FS), int((t0 + 20) * lc.FS))
    f = go.Figure()
    f.add_scatter(x=g.time_s[sl], y=g[ch][sl], name="Ham", mode="lines", line=dict(width=1, color="#d65f45"))
    f.add_scatter(x=off.time_s[sl], y=off[ch][sl], name="Temiz (enterpolasyon + 6 Hz filtre)", line=dict(width=2.5, color="#142a4a"))
    bad = fl[ch + "_spike"] | fl[ch + "_freeze"]
    ix = np.flatnonzero(bad.to_numpy()[sl]) + sl.start
    if len(ix): f.add_scatter(x=g.time_s.iloc[ix], y=g[ch].iloc[ix], mode="markers", name="Tepe/donma", marker=dict(color="red", size=8))
    f.update_layout(height=380, xaxis_title="Zaman (s)", yaxis_title="Açı (°)", margin=dict(t=20))
    st.plotly_chart(f, use_container_width=True)
    c = st.columns(4)
    for k, col in enumerate(lc.ANG):
        c[k].metric(LABEL[col], f"{int(fl[col + '_nan'].sum())} NaN",
                    f"{int(fl[col + '_spike'].sum())} tepe · {int(fl[col + '_freeze'].sum())} donma", delta_color="off")

# ---- 2) kinematik ölçütler (profil ortalamasıyla) ----
with tab2:
    if met is None:
        st.warning("seans_olcutleri.csv bulunamadı (notebook Bölüm 3 üretir).")
    else:
        mine = met[met.session_id == sid].iloc[0]
        prof_mean = met[met.profile == prow.profile].mean(numeric_only=True)
        rows = [("Kalça ROM sağ (°)", "hip_ROM_R"), ("Kalça ROM sol (°)", "hip_ROM_L"), ("Diz ROM sağ (°)", "knee_ROM_R"),
                ("Diz ROM sol (°)", "knee_ROM_L"), ("Döngü süresi sağ (s)", "cycle_s_R"), ("Döngü süresi CV sağ", "cycle_CV_R"),
                ("Kalça simetri R/L", "hip_sym_R_L"), ("Diz simetri R/L", "knee_sym_R_L"),
                ("Diz sağ açısal hız RMS (°/s)", "knee_r_vel_rms")]
        st.dataframe(pd.DataFrame({"Ölçüt": [r[0] for r in rows], "Bu seans": [round(mine[r[1]], 3) for r in rows],
                                   f"P{prow.profile} ortalaması": [round(prof_mean[r[1]], 3) for r in rows]}), hide_index=True)

# ---- 3) tahmin ----
with tab3:
    a = st.selectbox("Eklem", range(4), format_func=lambda k: LABEL[lc.ANG[k]])
    s0 = st.slider("Pencere başlangıcı (s)", 30, 550, 100, key="p0")
    m = (tidx >= s0 * lc.FS) & (tidx < (s0 + 15) * lc.FS)
    f = go.Figure()
    f.add_scatter(x=tidx[m] / lc.FS, y=y_abs[m, a], name="Gerçek (temiz)", line=dict(color="#142a4a", width=3))
    f.add_scatter(x=tidx[m] / lc.FS, y=last[m, a], name="Kalıcılık (referans)", line=dict(dash="dot", color="grey"))
    f.add_scatter(x=tidx[m] / lc.FS, y=pred[m, a], name=mname, line=dict(dash="dash", color="#2a9d8f"))
    f.update_layout(height=360, xaxis_title="Hedef zaman (s)", yaxis_title="Açı (°)", margin=dict(t=20))
    st.plotly_chart(f, use_container_width=True)
    mae_m = np.abs(pred - y_abs).mean(); mae_p = np.abs(last - y_abs).mean()
    c = st.columns(3)
    c[0].metric(f"Seans MAE · {mname}", f"{mae_m:.3f}°"); c[1].metric("Seans MAE · kalıcılık", f"{mae_p:.3f}°")
    c[2].metric("Beceri skoru", f"{1 - mae_m / mae_p:.3f}")
    st.caption(f"Tabloda tüm modeller (bu seans, {len(tidx)} pencere):")
    st.dataframe(pd.DataFrame([{"model": k, "MAE": np.abs(lc.predict_abs(v, X, last) - y_abs).mean()} for k, v in models.items()]
                              + [{"model": "Kalıcılık", "MAE": mae_p}]).round(3), hide_index=True)

# ---- 4) açıklanabilirlik ----
with tab4:
    a2 = st.selectbox("Açıklanacak çıktı", range(4), format_func=lambda k: LABEL[lc.ANG[k]], key="a2")
    sec = st.slider("Zaman (s)", 30, 570, 120, key="x1"); i = int(np.argmin(np.abs(tidx - sec * lc.FS)))
    nf = X.shape[1]
    try:
        c = model.contrib(X[[i]], a2)                      # LightGBM yerel TreeSHAP (shap kütüphanesi gerekmez)
        gc = lc.group_contributions(c[:, :-1], nf).iloc[0]; base_v = c[0, -1]; note = "TreeSHAP (hedef: delta, derece)"
    except Exception:
        bg = np.load("arka_plan.npy") if os.path.exists("arka_plan.npy") else X.mean(axis=0)
        gc = lc.occlusion_contrib(lambda Z: model.predict(Z), X[[i]], a2, bg, nf).iloc[0]; base_v = np.nan
        note = "Grup oklüzyonu (ağaç olmayan model; yaklaşık)"
    top = gc.reindex(gc.abs().sort_values(ascending=False).index).head(10)[::-1]
    f = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=["#2a9d8f" if v < 0 else "#d65f45" for v in top.values]))
    f.update_layout(height=420, xaxis_title="Katkı (°) · kalıcılığa göre düzeltme", margin=dict(t=20))
    st.plotly_chart(f, use_container_width=True); st.caption(note)
    st.write(f"Son gözlem: {last[i, a2]:.2f}° · model delta: {model.predict(X[[i]])[0, a2]:+.2f}° · gerçek delta: {y_delta[i, a2]:+.2f}°")

# ---- 5) gelişim takibi ----
with tab5:
    rows = []
    for s_id in sess_ids:
        gg, oo, ff, rr = load_session(s_id)
        Xs, yd, ls, ya, ti = rr; ps = lc.predict_abs(model, Xs, ls)
        mm = {} if met is None else met[met.session_id == s_id].iloc[0].to_dict()
        rows.append(dict(seans=int(s_id.split("_S")[1]), MAE_model=np.abs(ps - ya).mean(), MAE_kalicilik=np.abs(ls - ya).mean(),
                         hip_ROM_R=mm.get("hip_ROM_R", np.nan), knee_ROM_R=mm.get("knee_ROM_R", np.nan),
                         hip_sym=mm.get("hip_sym_R_L", np.nan), knee_sym=mm.get("knee_sym_R_L", np.nan)))
    dd = pd.DataFrame(rows)
    f = make_subplots(rows=1, cols=2, subplot_titles=("Tahmin hatası (MAE °)", "ROM ve simetri"))
    f.add_scatter(x=dd.seans, y=dd.MAE_model, name=mname, row=1, col=1); f.add_scatter(x=dd.seans, y=dd.MAE_kalicilik, name="Kalıcılık", row=1, col=1)
    for c_, n_ in [("hip_ROM_R", "Kalça ROM sağ"), ("knee_ROM_R", "Diz ROM sağ")]:
        f.add_scatter(x=dd.seans, y=dd[c_], name=n_, row=1, col=2)
    f.add_scatter(x=dd.seans, y=dd.knee_sym * 50, name="Diz simetri ×50", row=1, col=2, line=dict(dash="dot"))
    f.update_layout(height=380); st.plotly_chart(f, use_container_width=True)
    st.dataframe(dd.round(3), hide_index=True)
    st.dataframe(ses[ses.patient_id == pid][["session_no", "day", "speed_kmh", "bws_pct", "gf_pct"]], hide_index=True)