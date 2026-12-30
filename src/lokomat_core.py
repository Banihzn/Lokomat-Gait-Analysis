"""Lokomat Ödev 2 – ortak çekirdek (temizleme, özellik, pencere, metrik).
Notebook ve Streamlit uygulaması aynı fonksiyonları kullanır."""
import os, glob
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, sosfilt, find_peaks

FS = 20; N = 12000; DT = 1.0 / FS
ANG = ["hip_r_deg", "hip_l_deg", "knee_r_deg", "knee_l_deg"]
WINDOW = 40            # 2 s geçmiş
CONTEXT = ["speed_now", "bws_pct", "gf_pct", "hip_rom_scale", "knee_rom_scale", "hip_offset_deg"]
SPIKE_T = {"hip": 5.0, "knee": 6.5}      # tek örnekli tepe eşiği (derece)
FREEZE_MIN = 8                           # >= 8 ardışık eşit örnek (0,4 s)
MAX_FILL = 24                            # 1,2 s
SOS = butter(4, 6, fs=FS, btype="low", output="sos")

# ---------- yol bulma ----------
def find_root():
    for pat in ["/kaggle/input/**/patients.csv", "./patients.csv", "../patients.csv", "./**/patients.csv"]:
        h = glob.glob(pat, recursive=True)
        if h:
            return os.path.dirname(h[0])
    raise FileNotFoundError("patients.csv bulunamadı")

def raw_path(root, session_id):
    pid = session_id.split("_S")[0]
    for p in [os.path.join(root, "data", pid, f"{session_id}.csv"), os.path.join(root, f"{session_id}.csv")]:
        if os.path.exists(p):
            return p
    hits = glob.glob(os.path.join(root, "**", f"{session_id}.csv"), recursive=True)
    return hits[0] if hits else None

# ---------- 1) ızgara ----------
def to_grid(df):
    x = df[["time_s"] + ANG].copy()
    x["sample_idx"] = (x.time_s * FS).round().astype(int)
    x["nv"] = x[ANG].notna().sum(axis=1)
    x = x.sort_values(["sample_idx", "nv"], ascending=[True, False]).drop_duplicates("sample_idx")
    x = x[(x.sample_idx >= 0) & (x.sample_idx < N)].set_index("sample_idx").reindex(np.arange(N))
    x.index.name = "sample_idx"; x["time_s"] = x.index / FS
    return x[["time_s"] + ANG]

# ---------- 2) kusur bayrakları ----------
def spike_mask(x, thr):
    """İzole tepe: komşulara göre zıt yönde iki büyük sıçrama (tek veya iki örnek)."""
    d1 = x - x.shift(1); d2 = x.shift(-1) - x
    single = (d1 * d2 < 0) & (np.minimum(d1.abs(), d2.abs()) > thr)
    a = x - x.shift(1); b = x.shift(-2) - x.shift(-1); mid = (x.shift(-1) - x).abs()
    pair_start = (a * b < 0) & (np.minimum(a.abs(), b.abs()) > 2 * thr) & (mid < thr / 2)
    pair = pair_start | pair_start.shift(1, fill_value=False)
    return (single | pair).fillna(False)

def freeze_mask(x, n=FREEZE_MIN):
    run = x.ne(x.shift()).cumsum()
    return (x.groupby(run).transform("size") >= n) & x.notna()

def flag_defects(grid):
    fl = pd.DataFrame(index=grid.index)
    for c in ANG:
        x = grid[c]; k = "hip" if c.startswith("hip") else "knee"
        fl[c + "_nan"] = x.isna()
        fl[c + "_spike"] = spike_mask(x, SPIKE_T[k])
        fl[c + "_freeze"] = freeze_mask(x)
        fl[c + "_range"] = (x < -3) if k == "knee" else False
    return fl

# ---------- 3) çevrimdışı temizleme (analiz, hedef) ----------
def clean_offline(grid, filt=True):
    fl = flag_defects(grid); out = grid.copy()
    for c in ANG:
        bad = fl[c + "_spike"] | fl[c + "_freeze"] | fl[c + "_range"]
        x = out[c].mask(bad).interpolate(method="linear", limit=MAX_FILL, limit_area="inside")
        if filt:
            a = x.to_numpy(); v = np.flatnonzero(np.isfinite(a))
            y = np.full(len(a), np.nan)
            for ix in np.split(v, np.where(np.diff(v) > 1)[0] + 1):
                if len(ix) > 30: y[ix] = sosfiltfilt(SOS, a[ix])
                elif len(ix): y[ix] = a[ix]
            x = pd.Series(y, index=out.index)
        out[c] = x
    return out, fl

# ---------- 4) nedensel temizleme (model girdisi, gelecek bilgisi yok) ----------
def clean_causal(grid):
    """Yalnızca geçmişe bakar. Önceki iki geçerli değerden doğrusal ekstrapolasyonla
    çok sapan örnek (tepe) reddedilir; NaN/donma/tepe yerine son geçerli değer <=1,2 s tutulur."""
    out = grid.copy(); lim = {"hip": 12.0, "knee": 24.0}
    for c in ANG:
        k = "hip" if c.startswith("hip") else "knee"; arr = grid[c].to_numpy(); res = np.full(len(arr), np.nan)
        g1 = g2 = np.nan; last_i = -10**9
        for i, v in enumerate(arr):
            ok = np.isfinite(v) and not (k == "knee" and v < -3)
            if ok and np.isfinite(g1) and np.isfinite(g2) and (i - last_i) <= 2:
                if abs(v - (2 * g1 - g2)) > lim[k]: ok = False
            if ok:
                g2, g1, last_i = g1, v, i; res[i] = v
            elif np.isfinite(g1) and (i - last_i) <= MAX_FILL:
                res[i] = g1
        out[c] = res
    return out

# ---------- 5) özellikler ----------
def speed_series(sess_row):
    t = np.arange(N) / FS
    s = np.full(N, float(sess_row["speed_kmh"]))
    ch = sess_row.get("speed_change_time_s", np.nan)
    if pd.notna(ch): s[t >= ch] = float(sess_row["speed_kmh_after_change"])
    return s

def feature_names(context=True):
    names = []
    for lag in range(1, WINDOW + 1):
        for c in ANG:
            names.append(f"{c[:-4]}_t-{lag}")
    return names + (CONTEXT if context else [])

def make_windows(inp, tgt, sess_row, max_windows=300, context=True, t_lo=30.0, t_hi=570.0, seed=42):
    """inp: nedensel temiz (N,4); tgt: çevrimdışı temiz hedef (N,4).
    X sütunları: [lag1 4 kanal, lag2 4 kanal, ...] + bağlam; y = hedef - son gözlem (delta)."""
    A = np.asarray(inp, dtype=np.float32); T = np.asarray(tgt, dtype=np.float32)
    idx = np.arange(WINDOW, N)
    okt = (idx >= t_lo * FS) & (idx <= t_hi * FS) & np.isfinite(T[idx]).all(axis=1)
    win = np.lib.stride_tricks.sliding_window_view(A, (WINDOW, 4))[:, 0]      # (N-39, 40, 4), pencere i -> A[i:i+40]
    win = win[: N - WINDOW]                                                   # hedef idx = i+40
    fin = np.isfinite(win).all(axis=(1, 2))
    keep = np.flatnonzero(okt & fin[: len(idx)])
    if len(keep) == 0: return None
    if len(keep) > max_windows:
        keep = keep[np.unique(np.rint(np.linspace(0, len(keep) - 1, max_windows)).astype(int))]
    W = win[keep][:, ::-1, :]                                                 # lag1 = en yeni
    last = W[:, 0, :]
    X = W.reshape(len(keep), WINDOW * 4)
    tidx = idx[keep]
    if context:
        sp = speed_series(sess_row)[tidx - 1]
        ctx = np.column_stack([sp] + [np.full(len(keep), float(sess_row[k])) for k in CONTEXT[1:]])
        X = np.hstack([X, ctx.astype(np.float32)])
    y_abs = T[tidx]
    return X.astype(np.float32), (y_abs - last).astype(np.float32), last.astype(np.float32), y_abs.astype(np.float32), tidx

def build_dataset(root, patients, sessions, split, max_windows=300, context=True, progress=True):
    Xs, Ys, Ls, Ya, M = [], [], [], [], []
    ses = sessions[sessions.patient_id.isin(patients.loc[patients.split == split, "patient_id"])]
    pm = patients.set_index("patient_id")
    for k, r in enumerate(ses.itertuples(index=False)):
        p = raw_path(root, r.session_id)
        if p is None: continue
        g = to_grid(pd.read_csv(p))
        off, _ = clean_offline(g); cau = clean_causal(g)
        res = make_windows(cau[ANG].to_numpy(), off[ANG].to_numpy(), pd.Series(r._asdict()), max_windows, context)
        if res is None: continue
        X, y, last, ya, tidx = res
        Xs.append(X); Ys.append(y); Ls.append(last); Ya.append(ya)
        M.append(pd.DataFrame({"session_id": r.session_id, "patient_id": r.patient_id,
                               "profile": int(pm.loc[r.patient_id, "profile"]),
                               "session_no": r.session_no, "sample_idx": tidx}))
        if progress and k % 100 == 0: print(f"  {split}: {k}/{len(ses)} seans")
    return (np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ls), np.concatenate(Ya),
            pd.concat(M, ignore_index=True))

# ---------- 6) metrikler ----------
def metrics(y, p, base):
    y = y.reshape(-1); p = p.reshape(-1); b = base.reshape(-1)
    mae = np.mean(np.abs(y - p)); rmse = np.sqrt(np.mean((y - p) ** 2))
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    bmae = np.mean(np.abs(y - b))
    return dict(MAE=mae, RMSE=rmse, R2=r2, skill=1 - mae / bmae if bmae > 0 else np.nan)

def metric_table(models_pred, y_abs, base, meta):
    rows = []
    for name, p in models_pred.items():
        rows.append(dict(model=name, scope="Genel", **metrics(y_abs, p, base)))
        for pr in sorted(meta.profile.unique()):
            m = (meta.profile == pr).to_numpy()
            rows.append(dict(model=name, scope=f"P{pr}", **metrics(y_abs[m], p[m], base[m])))
    return pd.DataFrame(rows)

# ---------- 7) kinematik ölçütler (Adım 1 / uygulama) ----------
def detect_cycles(h):
    x = np.asarray(h, float)
    if len(x) < 40 or not np.isfinite(x).all(): return np.array([], int)
    return find_peaks(x, distance=int(0.65 * FS), prominence=max(1.0, 0.2 * np.nanstd(x)))[0]

def session_metrics(clean_df):
    s = clean_df[(clean_df.time_s >= 30) & (clean_df.time_s <= 570)]
    out = {}; per = {}
    for side, hc, kc in [("R", "hip_r_deg", "knee_r_deg"), ("L", "hip_l_deg", "knee_l_deg")]:
        h = s[hc].to_numpy(); k = s[kc].to_numpy(); ev = detect_cycles(np.nan_to_num(h, nan=np.nanmean(h)))
        hr, kr, dur = [], [], []
        for a, b in zip(ev[:-1], ev[1:]):
            hs, ks = h[a:b + 1], k[a:b + 1]
            if np.isfinite(hs).all() and np.isfinite(ks).all():
                hr.append(np.ptp(hs)); kr.append(np.ptp(ks)); dur.append((b - a) / FS)
        per[side] = (np.mean(hr) if hr else np.nan, np.mean(kr) if kr else np.nan,
                     np.mean(dur) if dur else np.nan,
                     (np.std(dur, ddof=1) / np.mean(dur)) if len(dur) > 2 else np.nan)
    out["hip_ROM_R"], out["knee_ROM_R"], out["cycle_s_R"], out["cycle_CV_R"] = per["R"]
    out["hip_ROM_L"], out["knee_ROM_L"], out["cycle_s_L"], out["cycle_CV_L"] = per["L"]
    out["hip_sym_R_L"] = out["hip_ROM_R"] / out["hip_ROM_L"] if out["hip_ROM_L"] else np.nan
    out["knee_sym_R_L"] = out["knee_ROM_R"] / out["knee_ROM_L"] if out["knee_ROM_L"] else np.nan
    for c in ANG:
        v = np.gradient(s[c].to_numpy(), DT)
        out[c[:-4] + "_vel_rms"] = float(np.sqrt(np.nanmean(v ** 2)))
    return out


# ================= modeller ve açıklama yardımcıları =================
LAG_BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40)]
LAG_BIN_NAMES = [f"t-{a}..{b}" if a != b else f"t-{a}" for a, b in LAG_BINS]
JOINTS = ["hip_r", "hip_l", "knee_r", "knee_l"]

def feature_groups(n_features):
    """Her özellik için (eklem, gecikme_dilimi) ya da ('ayar', ad) döndürür."""
    out = []
    for i in range(n_features):
        if i < WINDOW * 4:
            lag = i // 4 + 1; ch = JOINTS[i % 4]
            b = next(k for k, (a, z) in enumerate(LAG_BINS) if a <= lag <= z)
            out.append((ch, LAG_BIN_NAMES[b]))
        else:
            out.append(("ayar", CONTEXT[i - WINDOW * 4]))
    return out

def group_contributions(contrib, n_features):
    """contrib: (n, n_features) -> DataFrame (n, gruplar) toplamları."""
    g = feature_groups(n_features); keys = []
    for k in g:
        if k not in keys: keys.append(k)
    cols = {f"{a} | {b}": contrib[:, [i for i, k in enumerate(g) if k == (a, b)]].sum(axis=1) for a, b in keys}
    return pd.DataFrame(cols)

class MultiTree:
    """4 hedef için ayrı gradyan artırmalı ağaç. LightGBM varsa o, yoksa sklearn HGB."""
    def __init__(self, **params):
        self.params = params; self.models = []; self.kind = None
    def fit(self, X, Y):
        try:
            import lightgbm as lgb
            self.kind = "lightgbm"
            p = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     random_state=42, n_jobs=-1, verbose=-1); p.update(self.params)
            self.models = [lgb.LGBMRegressor(**p).fit(X, Y[:, j]) for j in range(Y.shape[1])]
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.kind = "hgb"
            p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)
            p.update({k: v for k, v in self.params.items() if k in p})
            self.models = [HistGradientBoostingRegressor(**p).fit(X, Y[:, j]) for j in range(Y.shape[1])]
        return self
    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])
    def contrib(self, X, j):
        """j. hedef için SHAP değerleri (LightGBM yerel TreeSHAP). Son sütun = taban değer."""
        if self.kind != "lightgbm": raise RuntimeError("pred_contrib yalnızca LightGBM ile")
        return self.models[j].predict(X, pred_contrib=True)

def occlusion_contrib(predict_fn, X, j, background, n_features):
    """Ağaç olmayan modeller için basit grup-oklüzyon: her grubu eğitim ortalamasıyla değiştirip
    j. çıktının değişimi (tahmin - maskeli tahmin). Toplamsal olması garanti değildir."""
    g = feature_groups(n_features); keys = []
    for k in g:
        if k not in keys: keys.append(k)
    base = predict_fn(X)[:, j]; res = {}
    for a, b in keys:
        idx = [i for i, k in enumerate(g) if k == (a, b)]
        Xm = X.copy(); Xm[:, idx] = background[idx]
        res[f"{a} | {b}"] = base - predict_fn(Xm)[:, j]
    return pd.DataFrame(res)

def session_windows(root, sess_row, max_windows=600, context=True):
    p = raw_path(root, sess_row["session_id"])
    g = to_grid(pd.read_csv(p)); off, fl = clean_offline(g); cau = clean_causal(g)
    res = make_windows(cau[ANG].to_numpy(), off[ANG].to_numpy(), sess_row, max_windows, context)
    return g, off, fl, cau, res

def predict_abs(model, X, last):
    return last + model.predict(X)