# -*- coding: utf-8 -*-
"""
zorluk_testi.py — Üretilen sentetik verinin "ne çok kolay ne çok zor" olduğunu hızlıca doğrular.
Hedef aralıklar: sınıflandırmada en iyi model F1-macro ≈ 0,60–0,80; regresyonda R² ≈ 0,75–0,95;
basit doğrusal model ile boosting arasında anlamlı fark.

Kullanım:  python dogrulama/zorluk_testi.py [veri_klasoru]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier, DummyRegressor

warnings.filterwarnings("ignore")
VERI = sys.argv[1] if len(sys.argv) > 1 else "data"

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except ImportError:
    LGBMClassifier = LGBMRegressor = None


def ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def on_isleme(X):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", ohe())]), cat),
    ])


def rapor(ad, skorlar):
    print(f"  {ad:<28} {np.mean(skorlar):.4f} ± {np.std(skorlar):.4f}")


# ---------------- SINIFLANDIRMA ----------------
s = pd.read_csv(f"{VERI}/konya_verim_siniflandirma.csv")
ekim = pd.to_datetime(s["ekim_tarihi"])
s["ekim_gun_sezon"] = (ekim - pd.to_datetime((s["sezon_yili"] - 1).astype(str) + "-09-01")).dt.days
s["ekim_ay"] = ekim.dt.month
X = s.drop(columns=["kayit_id", "ekim_tarihi", "verim_sinifi"])
X["sezon_yili"] = X["sezon_yili"].astype(str)
y = s["verim_sinifi"]
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("SINIFLANDIRMA (5-kat stratified CV, F1-macro)")
modeller = {
    "Dummy (most_frequent)": DummyClassifier(strategy="most_frequent"),
    "Lojistik Regresyon": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(400, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0),
}
if LGBMClassifier:
    modeller["LightGBM"] = LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, verbose=-1, random_state=0)
for ad, m in modeller.items():
    rapor(ad, cross_val_score(Pipeline([("pre", on_isleme(X)), ("m", m)]), X, y, cv=cv, scoring="f1_macro", n_jobs=1))

# ---------------- REGRESYON ----------------
t = pd.read_csv(f"{VERI}/konya_kuyu_su_tahmin.csv")
tarih = pd.to_datetime(t["hafta_tarihi"])
t["hafta_no"] = (tarih.dt.dayofyear - 1) // 7 + 1
t["ay"] = tarih.dt.month
X = t.drop(columns=["kayit_id", "kuyu_id", "hafta_tarihi", "haftalik_su_cekimi_m3"])
y = t["haftalik_su_cekimi_m3"]
g = t["kuyu_id"]
print("\nREGRESYON (R²)")
modeller = {
    "Dummy (mean)": DummyRegressor(),
    "Ridge": Ridge(1.0),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0),
}
if LGBMRegressor:
    modeller["LightGBM"] = LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=31, verbose=-1, random_state=0)
for ad, m in modeller.items():
    p = Pipeline([("pre", on_isleme(X)), ("m", m)])
    a = cross_val_score(p, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    b = cross_val_score(p, X, y, cv=GroupKFold(5), groups=g, scoring="r2")
    print(f"  {ad:<28} KFold: {a.mean():.4f} ± {a.std():.4f} | GroupKFold(kuyu): {b.mean():.4f} ± {b.std():.4f}")
