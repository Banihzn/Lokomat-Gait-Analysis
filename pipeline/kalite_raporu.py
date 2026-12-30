"""Temiz verinin kalitesini ve eğitime uygunluğunu ölçer (ham ile karşılaştırarak).
Çıktı: sonuc/kalite_seans.csv (seans başına), sonuc/kalite_ozet.csv (profil bazında), terminalde özet + uyarılı seanslar.
Kullanım: python kalite_raporu.py          (yalnız eğitim hastaları)
          python kalite_raporu.py val      (doğrulama hastaları)"""
from pathlib import Path
import numpy as np, pandas as pd
import proje as P

kok = Path(__file__).resolve().parent
cik = kok / "sonuc"; cik.mkdir(exist_ok=True)
import sys
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "train"      # varsayılan: yalnız eğitim hastaları
pat = pd.read_csv(kok / "patients.csv")
pat = pat[pat.split == SPLIT]
print(f"Bölüm: {SPLIT} -> {len(pat)} hasta", flush=True)
ESIK = {"hip": 14, "knee": 22}


def en_uzun_bosluk(m):          # m: bool, True=NaN
    en = k = 0
    for v in m:
        k = k + 1 if v else 0
        en = max(en, k)
    return en


def donma_sayisi(x):            # >=8 ardışık birebir eşit örnek içinde kalan örnek sayısı
    s = pd.Series(x); g = (s != s.shift()).cumsum()
    return int(((s.groupby(g).transform("size") >= 8) & s.notna()).sum())


def pencere_uygun(temiz):       # 20 örnek geçmiş + hedef örnek, 4 kanalda da geçerli mi
    ok = ~np.isnan(temiz)
    ok4 = ok.all(1).astype(int)
    c = np.convolve(ok4, np.ones(P.GECMIS), "valid")          # c[j]: j..j+19 hepsi geçerli
    idx = np.arange(max(P.T0, P.GECMIS) - 1, P.T1)
    return float(np.mean((c[idx - P.GECMIS + 1] == P.GECMIS) & (ok4[idx + 1] == 1)))


satir = []
for _, p in pat.iterrows():
    for f in sorted((kok / "data" / p.patient_id).glob("*.csv")):
        tf = kok / "temiz_veri" / "data" / p.patient_id / f.name
        if not tf.exists():
            satir.append(dict(session_id=f.stem, profil=p["profile"], temiz_dosya_yok=True)); continue
        ham = P.izgara(pd.read_csv(f))
        tem = P.izgara(pd.read_csv(tf))
        sl = slice(P.T0, P.T1)
        r = dict(session_id=f.stem, profil=p["profile"], temiz_dosya_yok=False)
        for c in P.KANAL:
            h, t = ham[c].to_numpy(), tem[c].to_numpy()
            e = ESIK[c.split("_")[0]]
            hs, ts = h[sl], t[sl]
            r[f"{c}_ham_nan"] = np.isnan(hs).mean()
            r[f"{c}_temiz_nan"] = np.isnan(ts).mean()
            r[f"{c}_ham_spike"] = int((np.abs(np.diff(hs)) > e).sum())
            r[f"{c}_temiz_spike"] = int((np.abs(np.diff(ts)) > e).sum())
            r[f"{c}_ham_donma"] = donma_sayisi(hs)
            r[f"{c}_temiz_donma"] = donma_sayisi(ts)
            r[f"{c}_uzun_bosluk"] = en_uzun_bosluk(np.isnan(ts))
            r[f"{c}_std_orani"] = np.nanstd(ts) / np.nanstd(hs)          # <0,9: aşırı yumuşatma şüphesi
            ort = ~np.isnan(hs) & ~np.isnan(ts) & (np.abs(np.diff(h, prepend=h[0]))[sl] <= e)
            r[f"{c}_duzeltme_rms"] = float(np.sqrt(np.mean((hs[ort] - ts[ort]) ** 2)))   # ham↔temiz farkı (°)
            if c.startswith("knee"):
                r[f"{c}_fizik_ihlal"] = int((ts < -3).sum())               # ortez sınırı
        r["kullanilabilir_pct"] = 100 * pencere_uygun(tem[P.KANAL].to_numpy())
        satir.append(r)
    print(p.patient_id, "tamam", flush=True)

df = pd.DataFrame(satir)
df.to_csv(cik / "kalite_seans.csv", index=False)
ok = df[~df.temiz_dosya_yok.astype(bool)].copy()
ch = lambda k: [f"{c}_{k}" for c in P.KANAL]
ok["temiz_nan_pct"] = 100 * ok[ch("temiz_nan")].mean(axis=1)
ok["ham_nan_pct"] = 100 * ok[ch("ham_nan")].mean(axis=1)
ok["temiz_spike_top"] = ok[ch("temiz_spike")].sum(axis=1)
ok["ham_spike_top"] = ok[ch("ham_spike")].sum(axis=1)
ok["temiz_donma_top"] = ok[ch("temiz_donma")].sum(axis=1)
ok["ham_donma_top"] = ok[ch("ham_donma")].sum(axis=1)
ok["uzun_bosluk_max"] = ok[ch("uzun_bosluk")].max(axis=1)
ok["std_orani_min"] = ok[ch("std_orani")].min(axis=1)
ok["duzeltme_rms_ort"] = ok[ch("duzeltme_rms")].mean(axis=1)
ok["fizik_ihlal"] = ok[["knee_r_deg_fizik_ihlal", "knee_l_deg_fizik_ihlal"]].sum(axis=1)

oz = ok.groupby("profil")[["ham_nan_pct", "temiz_nan_pct", "ham_spike_top", "temiz_spike_top", "ham_donma_top",
                           "temiz_donma_top", "uzun_bosluk_max", "std_orani_min", "duzeltme_rms_ort", "kullanilabilir_pct"]].mean().round(3)
oz.loc["Genel"] = ok[oz.columns].mean().round(3)
oz.to_csv(cik / "kalite_ozet.csv")

print("\n=== PROFİL BAZINDA ORTALAMA (puanlama bölgesi 30–570 s) ===")
print(oz.to_string())

uyari = {
    "temiz'de hâlâ NaN > %2": ok.temiz_nan_pct > 2,
    "temiz'de spike kaldı": ok.temiz_spike_top > 0,
    "temiz'de donma kaldı": ok.temiz_donma_top > 0,
    "diz fiziksel ihlal (< -3°)": ok.fizik_ihlal > 0,
    "aşırı yumuşatma (std oranı < 0,9)": ok.std_orani_min < 0.9,
    "büyük düzeltme (ham↔temiz RMS > 1,5°)": ok.duzeltme_rms_ort > 1.5,
    "kullanılabilir pencere < %95": ok.kullanilabilir_pct < 95,
}
print(f"\n=== KONTROLLER ({len(ok)} seans) ===")
for ad, m in uyari.items():
    print(f"{'OK  ' if m.sum() == 0 else 'DİKKAT'}  {ad}: {int(m.sum())} seans")
kotu = ok[pd.concat(uyari.values(), axis=1).any(axis=1)]
if len(kotu):
    print("\nUyarılı seanslar (ilk 15):")
    print(kotu[["session_id", "profil", "temiz_nan_pct", "temiz_spike_top", "temiz_donma_top", "fizik_ihlal",
                "std_orani_min", "duzeltme_rms_ort", "kullanilabilir_pct"]].head(15).round(2).to_string(index=False))
if df.temiz_dosya_yok.any():
    print("\nTemiz dosyası olmayan seans sayısı:", int(df.temiz_dosya_yok.sum()))
print("\nDetay: sonuc/kalite_seans.csv, sonuc/kalite_ozet.csv")