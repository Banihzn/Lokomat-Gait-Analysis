"""Teslim dosyası üretici.
1) Model eğitimi (eğitim+doğrulama hastaları, temiz_veri hedefleriyle):   python tahmin.py egit
2) Test tahmini (hocanın verdiği ham test klasörü):                        python tahmin.py tahmin --test <klasor>
Test klasörü yapısı (eğitim paketiyle aynı): <klasor>/patients.csv, <klasor>/sessions.csv, <klasor>/data/<hasta>/<seans>.csv
Çıktı: tahmin.csv  ->  session_id,sample_idx,hip_r_deg,hip_l_deg,knee_r_deg,knee_l_deg  (30 s <= t <= 570 s)
Tahmin NEDENSELDİR: t+1 için yalnız t ve öncesi ham veri kullanılır."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from joblib import Parallel, delayed
import proje as P

KOK = Path(__file__).resolve().parent
MODEL = KOK / "model.joblib"
AYAR = ["speed_kmh", "bws_pct", "gf_pct", "hip_rom_scale", "knee_rom_scale", "hip_offset_deg"]


def yeni_model():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, early_stopping=True,
                                         n_iter_no_change=15, random_state=0)


def egit(alt=4):
    pat = pd.read_csv(KOK / "patients.csv"); ses = pd.read_csv(KOK / "sessions.csv")
    parcalar = [P.yukle(str(KOK), sp, pat, ses, alt=alt) for sp in ("train", "val")]
    X = np.vstack([p[0] for p in parcalar]); Y = np.vstack([p[1] for p in parcalar])
    print("eğitim matrisi", X.shape, flush=True)
    m = Parallel(n_jobs=4)(delayed(lambda k: yeni_model().fit(X, Y[:, k]))(k) for k in range(4))
    joblib.dump(m, MODEL); print("model kaydedildi:", MODEL)
    return m


def tahmin_uret(modeller, test_dir, cikis):
    test_dir = Path(test_dir)
    pat = pd.read_csv(test_dir / "patients.csv"); ses = pd.read_csv(test_dir / "sessions.csv")
    yan = {r.patient_id: {"R": 1, "L": -1}.get(r.affected_side, 0) for r in pat.itertuples()}
    satir = []
    for s in ses.itertuples():
        f = test_dir / "data" / s.patient_id / f"{s.session_id}.csv"
        if not f.exists():
            print("UYARI: dosya yok", f); continue
        capa = P.temizle(P.izgara(pd.read_csv(f)), nedensel=True)
        girdi = P.filtre_nedensel(capa)
        ayar = np.array([getattr(s, k) for k in AYAR], float)
        idx, F, son = P.ozellik_matris(girdi, ayar, yan.get(s.patient_id, 0), capa)
        gecerli = ~np.isnan(F).any(1)
        # yedek: özellik eksikse son bilinen değeri (ileri doldurma) kullan -> kapsam %100
        yedek = capa.ffill().to_numpy()[idx]
        tah = np.where(np.isnan(yedek), 0.0, yedek)
        if gecerli.any():
            d = np.column_stack([m.predict(F[gecerli]) for m in modeller])
            tah[gecerli] = son[gecerli] + d
        out = pd.DataFrame(tah, columns=P.KANAL)
        out.insert(0, "sample_idx", idx + 1); out.insert(0, "session_id", s.session_id)
        satir.append(out)
        print(f"  {s.session_id}: {len(out)} satır, modelle {gecerli.mean()*100:.1f}%", flush=True)
    df = pd.concat(satir); df.round(3).to_csv(cikis, index=False)
    print("yazıldı:", cikis, df.shape)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="egit", choices=["egit", "tahmin"])
    ap.add_argument("--test", default=None)
    ap.add_argument("--cikti", default="tahmin.csv")
    ap.add_argument("--alt", type=int, default=4)
    a = ap.parse_args()
    if a.komut == "egit":
        egit(a.alt)
    else:
        assert a.test, "--test <klasor> gerekli"
        tahmin_uret(joblib.load(MODEL), a.test, a.cikti)