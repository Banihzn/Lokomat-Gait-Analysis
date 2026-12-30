"""Lokomat bir-adım-ilerisi eklem açısı kestirimi.
Kullanım:  python proje.py --veri lokomat_ogrenci_v1.0 --cikti sonuc
Aşamalar: ızgara+temizleme (nedensel) -> özellik -> baz çizgisi + Ridge + HistGB -> MAE/RMSE (genel, profil)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from joblib import Parallel, delayed

FS, N = 20, 12000
KANAL = ["hip_r_deg", "hip_l_deg", "knee_r_deg", "knee_l_deg"]
GECMIS = 20                      # girdi penceresi (1 s)
T0, T1 = 30 * FS, 570 * FS       # puanlama bölgesi
SOS = butter(4, 6, fs=FS, output="sos")   # 6 Hz alçak geçiren (nedensel uygulanır)


def izgara(df):
    df = df.copy()
    df["i"] = (df["time_s"] * FS).round().astype("Int64")
    df = df.dropna(subset=["i"]).drop_duplicates("i").set_index("i")
    return df[KANAL].reindex(np.arange(N)).astype(float)


def spike_at(x, esik, tol=3):
    x = x.copy(); son = np.nan; ihlal = 0
    for t in range(len(x)):
        v = x[t]
        if np.isnan(v):
            continue
        if np.isnan(son) or abs(v - son) <= esik or ihlal >= tol:
            son = v; ihlal = 0
        else:
            x[t] = np.nan; ihlal += 1
    return x


def temizle(g, nedensel=True):
    """Spike (Hampel), donma, kısa boşluk doldurma. nedensel=True: yalnız geçmiş kullanılır."""
    g = g.copy()
    for c in KANAL:
        x = g[c]
        # donma: >=8 ardışık birebir eşit değer (0,4 s)
        grp = (x != x.shift()).cumsum()
        uzun = x.groupby(grp).transform("size") >= 8
        x = x.mask(uzun & x.notna())
        # spike: son geçerli örneğe göre ani sıçrama (hız sınırı); 3 ardışık ihlalde yeni seviye kabul
        x = spike_at(x.to_numpy(), 14 if c.startswith("hip") else 22)
        x = pd.Series(x, index=g.index)
        if c.startswith("knee"):
            x = x.mask(x < -3)          # ortez hiperekstansiyonu engeller (≈ -1°)
        # boşluk doldurma: <=1,2 s (24 örnek)
        if nedensel:
            x = x.ffill(limit=24)
        else:
            x = x.interpolate(limit=24, limit_area="inside")
        g[c] = x
    return g


def filtre_nedensel(g):
    out = g.copy()
    for c in KANAL:
        x = g[c].to_numpy()
        ok = ~np.isnan(x)
        if ok.sum() > 50:
            y = np.full_like(x, np.nan)
            y[ok] = sosfilt(SOS, x[ok])
            out[c] = y
    return out


def ozellik_matris(girdi, ayar, yan, capa):
    """Eğitim ve tahmin için ORTAK özellik hattı. Satır t: girdi[t-GECMIS+1..t] kullanılır (geleceğe bakmaz).
    Döner: idx (t), F (özellikler, NaN olabilir), son (t anındaki filtresiz son gözlenen değer)."""
    X = girdi.to_numpy()
    C = capa.to_numpy()
    idx = np.arange(max(T0, GECMIS) - 1, T1)
    pen = np.stack([X[idx - k] for k in range(GECMIS)], axis=1)       # (n, GECMIS, 4)
    son_f = pen[:, 0, :]
    fark = pen[:, :-1, :] - pen[:, 1:, :]                             # hızlar
    F = np.hstack([(pen - son_f[:, None, :]).reshape(len(idx), -1), son_f, fark[:, :5, :].reshape(len(idx), -1),
                   np.tile(ayar, (len(idx), 1)), np.full((len(idx), 1), yan)])
    return idx, F, C[idx]


def ozellik_hedef(girdi, hedef, ayar, yan, capa):
    """Eğitim: hedef = temiz referans[t+1] - son gözlenen değer (kalıcılığa göre artık)."""
    idx, F, son = ozellik_matris(girdi, ayar, yan, capa)
    hdf = hedef.to_numpy()[idx + 1] - son
    ok = ~(np.isnan(F).any(1) | np.isnan(hdf).any(1))
    return idx[ok], F[ok], hdf[ok], son[ok]


def yukle(veri, split, pat, ses, alt=5):
    sx, sy, ss, sp, sid = [], [], [], [], []
    for _, p in pat[pat.split == split].iterrows():
        yan = {"R": 1, "L": -1}.get(p.affected_side, 0)
        for _, s in ses[ses.patient_id == p.patient_id].iterrows():
            f = Path(veri) / "data" / p.patient_id / f"{s.session_id}.csv"
            g = izgara(pd.read_csv(f))
            capa = temizle(g, nedensel=True)
            girdi = filtre_nedensel(capa)
            tf = Path(veri) / "temiz_veri" / "data" / p.patient_id / f"{s.session_id}.csv"
            hedef = izgara(pd.read_csv(tf))        # doğrulanmış temiz referans (yalnız eğitim/değerlendirme)
            ayar = s[["speed_kmh", "bws_pct", "gf_pct", "hip_rom_scale", "knee_rom_scale", "hip_offset_deg"]].to_numpy(float)
            i, F, h, son = ozellik_hedef(girdi, hedef, ayar, yan, capa)
            i, F, h, son = i[::alt], F[::alt], h[::alt], son[::alt]
            print(f"  {s.session_id} tamam ({len(sx)+1})", flush=True)
            sx.append(F); sy.append(h); ss.append(son); sp += [p.profile] * len(F); sid += [s.session_id] * len(F)
    return np.vstack(sx), np.vstack(sy), np.vstack(ss), np.array(sp), np.array(sid)


def metrik(h, tahmin_h):
    e = h - tahmin_h
    return np.abs(e).mean(0), np.sqrt((e ** 2).mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--cikti", default="sonuc")
    a = ap.parse_args()
    cikti = Path(a.cikti); cikti.mkdir(exist_ok=True)
    pat = pd.read_csv(Path(a.veri) / "patients.csv"); ses = pd.read_csv(Path(a.veri) / "sessions.csv")

    Xtr, Ytr, _, ptr, _ = yukle(a.veri, "train", pat, ses, alt=10)
    Xva, Yva, Sva, pva, _ = yukle(a.veri, "val", pat, ses, alt=2)
    print("eğitim", Xtr.shape, "doğrulama", Xva.shape, "-> modeller eğitiliyor", flush=True)

    modeller = {
        "Kalıcılık": None,
        "Ridge": Ridge(alpha=1.0),
        "HistGB": [HistGradientBoostingRegressor(max_iter=150, learning_rate=0.12, random_state=0) for _ in range(4)],
    }
    satir = []
    for ad, m in modeller.items():
        if m is None:
            P = np.zeros_like(Yva)
        elif ad == "Ridge":
            m.fit(Xtr, Ytr); P = m.predict(Xva)
        else:
            m = Parallel(n_jobs=4)(delayed(lambda mk, k: mk.fit(Xtr, Ytr[:, k]))(mk, k) for k, mk in enumerate(m))
            print("  HistGB 4 kanal bitti", flush=True)
            P = np.column_stack([mk.predict(Xva) for mk in m])
        mae, rmse = metrik(Yva, P)
        satir.append(dict(model=ad, profil="Genel", MAE=mae.mean(), RMSE=rmse.mean()))
        for pr in range(1, 6):
            mk = pva == pr
            mae, rmse = metrik(Yva[mk], P[mk])
            satir.append(dict(model=ad, profil=f"P{pr}", MAE=mae.mean(), RMSE=rmse.mean()))
    tab = pd.DataFrame(satir)
    tab.to_csv(cikti / "sonuc_tablosu.csv", index=False)
    print("MAE (derece)"); print(tab.pivot(index="profil", columns="model", values="MAE").round(3))
    print("RMSE (derece)"); print(tab.pivot(index="profil", columns="model", values="RMSE").round(3))


if __name__ == "__main__":
    main()