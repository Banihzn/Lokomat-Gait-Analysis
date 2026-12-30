"""Ham seansları temizleyip temiz_veri/data/<hasta>/<seans>.csv olarak kaydeder (20 Hz ızgara).
Temizlik: spike + donma -> NaN, <=1,2 s boşluk enterpolasyonu, 6 Hz sıfır fazlı Butterworth.
Uzun boşluklar NaN kalır. Kullanım: python temiz_kaydet.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import filtfilt, butter
import proje as P

kok = Path(__file__).resolve().parent
cikis = kok / "temiz_veri" / "data"
b, a = butter(4, 6, fs=P.FS)
pat = pd.read_csv(kok / "patients.csv")
for pid in pat.patient_id:
    (cikis / pid).mkdir(parents=True, exist_ok=True)
    for f in sorted((kok / "data" / pid).glob("*.csv")):
        g = P.temizle(P.izgara(pd.read_csv(f)), nedensel=False)
        for c in P.KANAL:
            x = g[c].to_numpy().copy(); ok = ~np.isnan(x)
            # yalnız kesintisiz parçalarda filtrele (NaN boşluklarını atlamamak için)
            idx = np.flatnonzero(ok); kes = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            for s in kes:
                if len(s) > 15:
                    x[s] = filtfilt(b, a, x[s])
            g[c] = x
        g.insert(0, "time_s", g.index / P.FS)
        g.round(3).to_csv(cikis / pid / f.name, index=False)
    print(pid, "tamam", flush=True)