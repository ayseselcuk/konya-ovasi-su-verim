# -*- coding: utf-8 -*-
"""
veri_uretici.py
================
Konya Ovası'nda Su–Verim Dengesi  |  SENTETİK (SİMÜLASYON) VERİ ÜRETİCİSİ

!!! UYARI: Bu betiğin ürettiği veriler GERÇEK DEĞİLDİR. !!!
Değişkenler arasındaki ilişkiler; tarım bilimindeki bilinen mekanizmalar
(FAO-56 bitki su tüketimi, FAO-33 verim-su ilişkisi katsayıları, Maas-Hoffman
tuzluluk eşikleri vb.) taklit edilerek elle tasarlanmıştır. Sayılar gerçek
Konya Ovası ölçümlerini temsil etmez; ancak büyüklük mertebeleri ve yönleri
gerçekçi olacak şekilde seçilmiştir. Eğitim ve portfolyo amaçlıdır.

Üretilen iki veri seti:
  1) data/konya_verim_siniflandirma.csv   -> parsel-sezon düzeyi, hedef: verim_sinifi (Düşük/Orta/Yüksek)
  2) data/konya_kuyu_su_tahmin.csv        -> kuyu-hafta düzeyi,   hedef: haftalik_su_cekimi_m3 (sürekli)

Kullanım:
    python veri_uretici.py                 # varsayılan seed=42, çıktılar ./data altına
    python veri_uretici.py --seed 7 --out veriler

Tekrarlanabilirlik: Tüm rastgelelik tek bir numpy Generator (PCG64) üzerinden,
sabit seed ile üretilir. Aynı seed + aynı numpy sürümü => aynı CSV.
"""

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0) ORTAK SABİTLER: İlçeler ve ürünler
# ---------------------------------------------------------------------------
# Her ilçe için (sentetik) iklim/toprak/yeraltı suyu eğilimleri.
#   yagis   : uzun yıllar sezon yağışı ortalaması (mm) - kurgusal ama mertebe gerçekçi
#   gw      : 2019'daki ortalama yeraltı suyu derinliği (m)
#   ec      : toprak tuzluluğu (EC, dS/m) log-normal dağılımının medyanı
#   sicaklik: haziran ortalama maksimum sıcaklık sapması (°C)
ILCELER = {
    #  ilçe          yagis   gw    ec    sicaklik  seçilme olasılığı
    "Karatay":     (320,   60,  1.8,  0.3,  0.12),
    "Çumra":       (310,   55,  2.2,  0.6,  0.14),
    "Ereğli":      (290,   70,  3.0,  0.8,  0.10),
    "Karapınar":   (260,   90,  3.4,  1.0,  0.09),
    "Cihanbeyli":  (300,   75,  3.8,  0.2,  0.10),  # Tuz Gölü yakını -> tuzluluk yüksek
    "Kulu":        (360,   50,  1.6, -0.4,  0.09),
    "Sarayönü":    (370,   45,  1.4, -0.3,  0.08),
    "Altınekin":   (330,   65,  2.0,  0.1,  0.09),
    "Kadınhanı":   (390,   50,  1.3, -0.6,  0.09),
    "Ilgın":       (410,   35,  1.2, -0.8,  0.10),
}

# Sezon yılı etkisi (yağış çarpanı, sıcaklık sapması). 2021 ve 2024 kurak/sıcak kurgulanmıştır.
YIL_ETKISI = {
    2019: (1.00, 0.0),
    2020: (0.88, 0.5),
    2021: (0.70, 2.0),
    2022: (1.08, -0.3),
    2023: (0.95, 0.6),
    2024: (0.80, 1.5),
}

# Ürün parametreleri
#   pay      : ürünün parseller içindeki payı
#   ky       : FAO-33 verim tepki katsayısı (su eksikliğine duyarlılık)
#   ec_esik  : Maas-Hoffman tuzluluk eşiği (dS/m)  -> bu değerin üstünde verim düşer
#   ec_egim  : eşik üstündeki her 1 dS/m için % verim kaybı
#   n_opt    : optimum azot (kg/da)
#   sicak    : sıcak gün (>32°C) hassasiyeti
#   su_ihtiyac: sezon boyunca gereken toplam (yağış+sulama) su, mm
#   potansiyel: iyi koşullarda kg/da verim (sadece hedef türetmek için, CSV'ye yazılmaz)
URUNLER = {
    "Buğday":        dict(pay=0.38, ky=1.05, ec_esik=6.0, ec_egim=7.1, n_opt=16, sicak=0.14, su_ihtiyac=420, potansiyel=550),
    "Arpa":          dict(pay=0.20, ky=0.95, ec_esik=8.0, ec_egim=5.0, n_opt=12, sicak=0.07, su_ihtiyac=380, potansiyel=480),
    "Şeker pancarı": dict(pay=0.15, ky=1.10, ec_esik=7.0, ec_egim=5.9, n_opt=22, sicak=0.08, su_ihtiyac=750, potansiyel=7500),
    "Mısır":         dict(pay=0.14, ky=1.25, ec_esik=1.7, ec_egim=12.0, n_opt=25, sicak=0.22, su_ihtiyac=700, potansiyel=1300),
    "Ayçiçeği":      dict(pay=0.13, ky=0.95, ec_esik=4.8, ec_egim=5.0, n_opt=8,  sicak=0.12, su_ihtiyac=550, potansiyel=320),
}
KISLIK = {"Buğday", "Arpa"}  # sonbaharda ekilen ürünler

# Sulama yöntemi -> su kullanım randımanı (FAO tipik değerleri civarında)
SULAMA_RANDIMAN = {"Damla": 0.90, "Yağmurlama": 0.75, "Salma": 0.50, "Kuru tarım": 0.0}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1) SINIFLANDIRMA VERİSİ: parsel-sezon
# ---------------------------------------------------------------------------
def uret_siniflandirma(rng: np.random.Generator, n: int = 8000) -> pd.DataFrame:
    """Her satır = bir parselin bir üretim sezonu. Hedef: verim_sinifi."""
    ilce_adlari = list(ILCELER)
    ilce_p = np.array([v[4] for v in ILCELER.values()])
    ilce_p = ilce_p / ilce_p.sum()

    urun_adlari = list(URUNLER)
    urun_p = np.array([URUNLER[u]["pay"] for u in urun_adlari])
    urun_p = urun_p / urun_p.sum()

    df = pd.DataFrame({
        "kayit_id": [f"PS-{i:06d}" for i in range(1, n + 1)],  # ID sütunu (modelde KULLANILMAZ)
        "sezon_yili": rng.choice(list(YIL_ETKISI), size=n),
        "ilce": rng.choice(ilce_adlari, size=n, p=ilce_p),
        "urun": rng.choice(urun_adlari, size=n, p=urun_p),
    })
    ilce_bilgi = np.array([ILCELER[i] for i in df["ilce"]])  # (n,5)
    yil_bilgi = np.array([YIL_ETKISI[y] for y in df["sezon_yili"]])
    urun = df["urun"].values
    kislik = np.isin(urun, list(KISLIK))

    # --- Sulama yöntemi: ürüne bağlı (yazlık ürünler çoğunlukla sulanır) ---
    yontemler = np.array(["Damla", "Yağmurlama", "Salma", "Kuru tarım"])
    p_kislik = [0.08, 0.30, 0.12, 0.50]
    p_yazlik = [0.40, 0.33, 0.22, 0.05]
    df["sulama_yontemi"] = np.where(
        kislik,
        rng.choice(yontemler, size=n, p=p_kislik),
        rng.choice(yontemler, size=n, p=p_yazlik),
    )
    sulu = (df["sulama_yontemi"] != "Kuru tarım").values

    # --- Ekim tarihi: kışlıklar bir önceki yılın sonbaharında ---
    #   'gecikme' = optimum tarihten sonra geçen gün (eşik etkisi için kullanılır)
    ekim = []
    gecikme = np.zeros(n)
    for i in range(n):
        y = int(df.at[i, "sezon_yili"])
        u = urun[i]
        if u in KISLIK:
            bas, opt = pd.Timestamp(y - 1, 10, 1), pd.Timestamp(y - 1, 10, 30)
            gun = int(rng.gamma(4.0, 9.0))  # sağa çarpık: çoğu Ekim, bazıları Aralık'a sarkar
        elif u == "Şeker pancarı":
            bas, opt = pd.Timestamp(y, 3, 15), pd.Timestamp(y, 4, 10)
            gun = int(rng.gamma(3.5, 8.0))
        elif u == "Mısır":
            bas, opt = pd.Timestamp(y, 4, 20), pd.Timestamp(y, 5, 15)
            gun = int(rng.gamma(3.0, 10.0))   # ikinci ürün mısır geç ekilir
        else:  # Ayçiçeği
            bas, opt = pd.Timestamp(y, 4, 10), pd.Timestamp(y, 5, 5)
            gun = int(rng.gamma(3.5, 7.0))
        t = bas + pd.Timedelta(days=min(gun, 75))
        ekim.append(t)
        gecikme[i] = max(0, (t - opt).days)
    df["ekim_tarihi"] = pd.to_datetime(ekim).strftime("%Y-%m-%d")

    # --- Toprak ve arazi ---
    df["toprak_tipi"] = rng.choice(["Killi", "Killi-tınlı", "Tınlı", "Kumlu-tınlı"], size=n, p=[0.25, 0.30, 0.28, 0.17])
    ec = rng.lognormal(np.log(ilce_bilgi[:, 2].astype(float)), 0.70)
    df["toprak_EC_dS_m"] = np.round(np.clip(ec, 0.3, 16), 2)
    df["organik_madde_yuzde"] = np.round(np.clip(rng.normal(1.7, 0.45, n), 0.5, 3.8), 2)
    df["toprak_pH"] = np.round(np.clip(rng.normal(7.9, 0.28, n), 7.0, 8.9), 2)
    df["parsel_alani_da"] = np.round(np.clip(rng.lognormal(np.log(45), 0.85, n), 3, 900), 1)
    df["egim_yuzde"] = np.round(np.clip(rng.gamma(1.6, 1.8, n), 0, 18), 1)

    # --- Tarım uygulamaları ---
    onceki_secenek = np.array(["Buğday", "Arpa", "Şeker pancarı", "Mısır", "Ayçiçeği", "Nadas", "Nohut"])
    df["onceki_urun"] = rng.choice(onceki_secenek, size=n, p=[0.30, 0.15, 0.12, 0.10, 0.10, 0.13, 0.10])
    deneyim = np.clip(rng.gamma(3.0, 7.0, n), 1, 50).round()
    df["ciftci_deneyimi_yil"] = deneyim
    # Deneyimli çiftçi sertifikalı tohum ve kooperatife biraz daha yatkın (gerçekçi korelasyon)
    df["sertifikali_tohum"] = np.where(rng.random(n) < _sigmoid(-0.3 + 0.03 * deneyim), "Evet", "Hayır")
    df["kooperatif_uyesi"] = np.where(rng.random(n) < 0.55, "Evet", "Hayır")
    df["tarsim_sigortali"] = np.where(rng.random(n) < _sigmoid(-0.6 + 0.02 * deneyim), "Evet", "Hayır")
    n_opt = np.array([URUNLER[u]["n_opt"] for u in urun])
    df["azot_kg_da"] = np.round(np.clip(rng.normal(n_opt * 0.9, n_opt * 0.35), 0, 45), 1)
    df["ilaclama_sayisi"] = rng.poisson(np.where(kislik, 1.6, 2.4))

    # --- İklim (ilçe + yıl + parsel düzeyi mikroklima gürültüsü) ---
    yagis = ilce_bilgi[:, 0].astype(float) * yil_bilgi[:, 0] + rng.normal(0, 28, n)
    df["sezon_yagis_mm"] = np.round(np.clip(yagis, 120, 650), 1)
    temp = 30.0 + ilce_bilgi[:, 3].astype(float) + yil_bilgi[:, 1] + rng.normal(0, 1.1, n)
    df["haziran_ort_max_sicaklik"] = np.round(temp, 1)
    df["sicak_gun_sayisi_32C"] = rng.poisson(np.clip((temp - 28.0) * 3.2, 0.2, None))

    # --- Yeraltı suyu: ilçe tabanı + yıllık yaklaşık 1,8 m düşüş + parsel gürültüsü ---
    gw = ilce_bilgi[:, 1].astype(float) + 1.8 * (df["sezon_yili"].values - 2019) + rng.normal(0, 14, n)
    df["yeralti_su_derinligi_m"] = np.round(np.clip(gw, 8, 220), 1)

    # =======================================================================
    # HEDEFİN TÜRETİLMESİ (gizli 'göreli verim' -> sınıf)
    # Göreli verim = çarpanların çarpımı x log-normal gürültü
    # =======================================================================
    ky = np.array([URUNLER[u]["ky"] for u in urun])
    ec_esik = np.array([URUNLER[u]["ec_esik"] for u in urun])
    ec_egim = np.array([URUNLER[u]["ec_egim"] for u in urun])
    sicak_h = np.array([URUNLER[u]["sicak"] for u in urun])
    su_ihtiyac = np.array([URUNLER[u]["su_ihtiyac"] for u in urun])
    randiman = df["sulama_yontemi"].map(SULAMA_RANDIMAN).values

    # (a) SU KARŞILAMA ORANI W  ---------------------------------------------
    #   Kuru tarımda yalnız yağış; sulu tarımda yağış + sulama katkısı.
    #   Sulama katkısı kuyu derinleştikçe (pompa maliyeti/debisi) EŞİK etkisiyle azalır.
    yagis_orani = df["sezon_yagis_mm"].values * 0.85 / su_ihtiyac
    kuyu_kisiti = 1 - 0.65 * _sigmoid((df["yeralti_su_derinligi_m"].values - 95) / 6)
    sulama_katki = np.where(sulu, (0.45 + 0.55 * randiman) * kuyu_kisiti, 0.0)
    # Kumlu toprak suyu tutamaz -> özellikle kuru tarımda dezavantaj (ETKİLEŞİM)
    kumlu = (df["toprak_tipi"] == "Kumlu-tınlı").values
    yagis_orani = yagis_orani * np.where(kumlu & ~sulu, 0.85, 1.0)
    W = np.minimum(1.0, yagis_orani + sulama_katki)
    f_su = np.clip(1 - ky * (1 - W), 0.05, 1.0)               # FAO-33: 1 - Ya/Ym = ky (1 - ETa/ETm)

    # (b) TUZLULUK: Maas-Hoffman EŞİK etkisi ---------------------------------
    #   Salma sulama + tuzlu toprak -> etkin tuzluluk artar (ETKİLEŞİM)
    ec_etkin = df["toprak_EC_dS_m"].values * np.where(df["sulama_yontemi"].values == "Salma", 1.25, 1.0)
    f_tuz = np.clip(1 - ec_egim * np.maximum(0, ec_etkin - ec_esik) / 100, 0.15, 1.0)

    # (c) EKİM GECİKMESİ: 10 günlük tolerans sonrası doğrusal kayıp (EŞİK) -------
    f_ekim = np.clip(1 - 0.010 * np.maximum(0, gecikme - 10), 0.45, 1.0)

    # (d) AZOT: azalan getiri; kuraklıkta azotun faydası yarıya iner (ETKİLEŞİM) ----
    N = df["azot_kg_da"].values
    azot_fayda = 0.28 * (1 - np.exp(-2.5 * N / n_opt)) * np.where(W < 0.6, 0.5, 1.0)
    asiri = 0.004 * np.maximum(0, N - 1.6 * n_opt)
    f_azot = 0.72 + azot_fayda - asiri

    # (e) SICAKLIK STRESİ: sulama stresi kısmen hafifletir (ETKİLEŞİM) ----------
    f_sicak = np.clip(1 - sicak_h * np.maximum(0, df["sicak_gun_sayisi_32C"].values - 6) / 20
                      * np.where(sulu, 0.45, 1.0), 0.4, 1.0)

    # (f) Diğer doğrusal / küçük etkiler ---------------------------------------
    onceki = df["onceki_urun"].values
    tahil = np.isin(urun, ["Buğday", "Arpa"])
    f_munavebe = np.ones(n)
    f_munavebe[tahil & np.isin(onceki, ["Buğday", "Arpa"])] = 0.92      # tahıl-tahıl monokültür
    f_munavebe[np.isin(onceki, ["Nadas", "Nohut"])] = 1.07                # nadas/baklagil sonrası
    f_munavebe[(urun == "Şeker pancarı") & (onceki == "Şeker pancarı")] = 0.80  # nematod riski
    f_diger = (
        np.where(df["sertifikali_tohum"].values == "Evet", 1.06, 1.0)
        * (1 + 0.05 * np.log1p(deneyim) / np.log(51))
        * (1 + 0.06 * (df["organik_madde_yuzde"].values - 1.7))
        * (1 - 0.12 * np.maximum(0, df["toprak_pH"].values - 8.2))
        * (1 - 0.005 * df["egim_yuzde"].values)
        * (1 - 0.045 * np.maximum(0, 2 - df["ilaclama_sayisi"].values))
        * np.where(df["kooperatif_uyesi"].values == "Evet", 1.02, 1.0)
        * f_munavebe
    )
    # tarsim_sigortali: hedefe DOĞRUDAN etkisi yok (yalnız deneyimle korelasyonlu "gürültü" değişken)

    # (g) Gözlenmeyen parsel kalitesi + ölçüm/şans gürültüsü -----------------
    gizli_kalite = rng.normal(0, 0.07, n)          # NDVI kısmen bunu yakalar
    sans = rng.normal(0, 0.085, n)                 # dolu, hastalık, hasat kaybı vb.

    goreli_verim = f_su * f_tuz * f_ekim * f_azot * f_sicak * f_diger * np.exp(gizli_kalite + sans)

    # --- Nisan NDVI (uydu) : yalnızca ERKEN sezon bitki gelişimi ---
    #   Kışlık tahıllarda nisan ayında yeşil aksam var -> erken canlılığın göstergesi.
    #   Yazlık ürünler nisanda henüz çıkmamış -> NDVI çıplak toprak (bilgisiz).
    erken_canlilik = f_ekim * (0.72 + azot_fayda) * np.minimum(1, yagis_orani * 1.3) * np.exp(gizli_kalite)
    ndvi = np.where(kislik,
                    0.18 + 0.55 * np.clip(erken_canlilik, 0, 1.1) + rng.normal(0, 0.06, n),
                    0.14 + rng.normal(0, 0.035, n) + 0.03 * (df["organik_madde_yuzde"].values - 1.7))
    df["nisan_NDVI"] = np.round(np.clip(ndvi, 0.05, 0.92), 3)

    # --- HEDEF: ürün içi çeyrekliklere göre sınıf ---
    #   Alt %25 -> Düşük, üst %25 -> Yüksek, arası -> Orta (ürün bazında).
    #   Böylece "pancar 7 ton, buğday 550 kg" gibi ölçek farkı sınıfı belirlemez.
    sinif = np.empty(n, dtype=object)
    for u in urun_adlari:
        m = urun == u
        q25, q75 = np.quantile(goreli_verim[m], [0.25, 0.75])
        sinif[m] = np.where(goreli_verim[m] < q25, "Düşük", np.where(goreli_verim[m] > q75, "Yüksek", "Orta"))
    df["verim_sinifi"] = sinif
    # NOT: göreli verim / kg-da verim CSV'ye YAZILMAZ -> veri sızıntısı olmaz.

    # =======================================================================
    # GERÇEKÇİLİK: eksik değerler ve aykırı değerler (hedef üretildikten SONRA)
    # =======================================================================
    eksik_oranlari = {
        "toprak_EC_dS_m": 0.04,            # analiz yaptırılmamış parseller
        "organik_madde_yuzde": 0.03,
        "nisan_NDVI": 0.06,                # bulutlu görüntü
        "ciftci_deneyimi_yil": 0.02,
        "yeralti_su_derinligi_m": 0.05,    # yakında gözlem kuyusu yok
        "haziran_ort_max_sicaklik": 0.02,
        "toprak_tipi": 0.03,
    }
    for col, p in eksik_oranlari.items():
        df.loc[rng.random(n) < p, col] = np.nan

    # Aykırı değerler: veri giriş hataları ve gerçek uç durumlar
    idx = rng.choice(n, 12, replace=False)
    df.loc[idx, "parsel_alani_da"] = np.round(rng.uniform(2500, 6000, 12), 1)  # büyük işletme / birim hatası
    idx = rng.choice(n, 10, replace=False)
    df.loc[idx, "azot_kg_da"] = np.round(rng.uniform(120, 300, 10), 1)        # kg/ha yerine kg/da girilmiş
    idx = rng.choice(n, 8, replace=False)
    df.loc[idx, "toprak_EC_dS_m"] = np.round(rng.uniform(25, 40, 8), 2)        # laboratuvar hatası

    df["sicak_gun_sayisi_32C"] = df["sicak_gun_sayisi_32C"].astype(int)
    df["ilaclama_sayisi"] = df["ilaclama_sayisi"].astype(int)
    return df


# ---------------------------------------------------------------------------
# 2) TAHMİN VERİSİ: kuyu-hafta
# ---------------------------------------------------------------------------
# FAO-56'dan esinlenen haftalık bitki katsayısı (Kc) eğrileri: (başlangıç haftası, tepe haftası, bitiş haftası, tepe Kc)
KC_EGRI = {
    "Buğday":        (10, 20, 27, 1.15),
    "Arpa":          (9, 18, 25, 1.10),
    "Şeker pancarı": (15, 31, 42, 1.20),
    "Mısır":         (20, 30, 38, 1.20),
    "Ayçiçeği":      (18, 28, 34, 1.15),
}


def _kc(urun: np.ndarray, hafta: np.ndarray) -> np.ndarray:
    """Haftalık bitki katsayısı: başlangıçta 0,35 -> tepe -> bitişte 0,4 -> sonra 0."""
    kc = np.zeros(len(hafta))
    for u, (b, t, s, tepe) in KC_EGRI.items():
        m = urun == u
        w = hafta[m]
        k = np.where(w < b, 0.0,
            np.where(w <= t, 0.35 + (tepe - 0.35) * (w - b) / max(1, t - b),
            np.where(w <= s, tepe - (tepe - 0.40) * (w - t) / max(1, s - t), 0.0)))
        kc[m] = k
    return kc


def uret_tahmin(rng: np.random.Generator, n_kuyu: int = 120, yil: int = 2024) -> pd.DataFrame:
    """Her satır = bir kuyunun bir haftası. Hedef: haftalik_su_cekimi_m3."""
    ilce_adlari = list(ILCELER)
    # 12 sulama kooperatifi, her biri bir ilçede
    koop_ilce = rng.choice(ilce_adlari, 12, replace=True)
    kooperatifler = [f"KOOP-{i+1:02d}-{koop_ilce[i]}" for i in range(12)]

    # ---- Kuyu (statik) özellikleri ----
    k = pd.DataFrame({"kuyu_id": [f"KY-{i:04d}" for i in range(1, n_kuyu + 1)]})
    k["kooperatif"] = rng.choice(kooperatifler, n_kuyu)
    k["ilce"] = k["kooperatif"].str.split("-").str[2]
    gw0 = np.array([ILCELER[i][1] for i in k["ilce"]], dtype=float)
    k["statik0"] = np.clip(gw0 + rng.normal(0, 15, n_kuyu), 15, 180)
    k["kuyu_derinligi_m"] = np.round(k["statik0"] + rng.uniform(40, 160, n_kuyu))
    k["pompa_gucu_kW"] = rng.choice([15, 22, 30, 37, 45, 55, 75, 90, 110], n_kuyu,
                                    p=[0.05, 0.08, 0.12, 0.15, 0.16, 0.16, 0.13, 0.09, 0.06]).astype(float)
    k["sulanan_alan_da"] = np.round(np.clip(rng.lognormal(np.log(220), 0.55, n_kuyu), 30, 1200))
    k["baskin_urun"] = rng.choice(list(KC_EGRI), n_kuyu, p=[0.30, 0.12, 0.22, 0.22, 0.14])
    k["sulama_yontemi"] = rng.choice(["Damla", "Yağmurlama", "Salma"], n_kuyu, p=[0.38, 0.40, 0.22])
    k["sayacli_mi"] = np.where(rng.random(n_kuyu) < 0.70, "Evet", "Hayır")
    k["ruhsatli_mi"] = np.where(rng.random(n_kuyu) < 0.78, "Evet", "Hayır")
    k["elektrik_tarifesi"] = rng.choice(["Tek zamanlı", "Çok zamanlı"], n_kuyu, p=[0.6, 0.4])
    k["kuyu_etkisi"] = rng.normal(0, 0.12, n_kuyu)   # gözlenmeyen çiftçi alışkanlığı

    # ---- Haftalık hava (ilçe düzeyinde ortak + küçük yerel sapma) ----
    haftalar = pd.date_range(f"{yil}-01-01", periods=52, freq="7D")  # her haftanın ilk günü
    hafta_no = np.arange(1, 53)
    hava = {}
    for ilce in ilce_adlari:
        mevsim = np.sin((hafta_no - 16) / 52 * 2 * np.pi)                    # yazın +1, kışın -1
        sic = 11.5 + 13.5 * mevsim + rng.normal(0, 1.8, 52)
        ruz = np.clip(rng.gamma(4, 0.8, 52) + 0.6 * (mevsim > 0), 0.5, 12)
        et0 = np.clip(19 + 17 * mevsim + 0.6 * (sic - (11.5 + 13.5 * mevsim)) + 0.7 * ruz + rng.normal(0, 2.0, 52), 2, 60)
        yagis_ort = (ILCELER[ilce][0] / 52) * (1.25 - 0.85 * np.clip(mevsim, 0, None))  # yaz kurak
        yag = np.where(rng.random(52) < 0.55, rng.gamma(1.1, yagis_ort / 0.55 / 1.1), 0.0)
        hava[ilce] = (sic, ruz, et0, yag)

    rows = []
    for _, r in k.iterrows():
        sic, ruz, et0, yag = hava[r["ilce"]]
        for h in range(52):
            rows.append((r["kuyu_id"], haftalar[h], h + 1,
                         sic[h] + rng.normal(0, 0.6), max(0.3, ruz[h] + rng.normal(0, 0.4)),
                         max(1.0, et0[h] + rng.normal(0, 1.0)), max(0.0, yag[h] * rng.uniform(0.7, 1.3))))
    w = pd.DataFrame(rows, columns=["kuyu_id", "hafta_tarihi", "hafta_no", "ort_sicaklik",
                                    "ruzgar_hizi", "haftalik_ET0_mm", "haftalik_yagis_mm"])
    df = w.merge(k, on="kuyu_id", how="left")
    n = len(df)

    # ---- Statik su seviyesi: sezon içinde düşer, kışın kısmen toparlanır ----
    yaz = np.clip(np.sin((df["hafta_no"].values - 14) / 52 * 2 * np.pi), 0, None)
    df["statik_su_seviyesi_m"] = np.round(df["statik0"].values + 9 * yaz + 0.03 * df["hafta_no"].values
                                          + rng.normal(0, 1.2, n), 1)

    # =======================================================================
    # HEDEF: haftalık su çekimi (m³)
    # =======================================================================
    urun = df["baskin_urun"].values
    kc = _kc(urun, df["hafta_no"].values)
    etc = kc * df["haftalik_ET0_mm"].values                                  # bitki su tüketimi (mm/hafta)

    # Etkin yağış: hafif yağışın çoğu kullanılır; 15 mm üstü haftada çiftçi sulamayı ERTELER (EŞİK)
    yag = df["haftalik_yagis_mm"].values
    etkin_yagis = 0.8 * yag
    net = np.maximum(0, etc - etkin_yagis)
    erteleme = np.where(yag > 15, 0.35, 1.0)

    randiman = df["sulama_yontemi"].map(SULAMA_RANDIMAN).values
    brut_mm = net / randiman * erteleme
    # 1 mm su x 1 dekar = 1 m³
    talep = brut_mm * df["sulanan_alan_da"].values
    # Sayaçsız kuyu daha fazla çeker; ruhsatsız kuyu da biraz (ETKİLEŞİM: sayaçsız x salma daha da fazla)
    sayacsiz = df["sayacli_mi"].values == "Hayır"
    talep = talep * np.where(sayacsiz, 1.25, 1.0) * np.where(sayacsiz & (df["sulama_yontemi"].values == "Salma"), 1.15, 1.0)
    talep = talep * np.where(df["ruhsatli_mi"].values == "Hayır", 1.08, 1.0)

    # POMPA KAPASİTESİ (fizik): Q[m³/h] ≈ P[kW] * η * 367 / H[m];  haftada en çok ~126 saat
    #   Çok zamanlı tarifede çiftçi gece çalıştırır -> pratik çalışma saati biraz daha yüksek
    basma_yuksekligi = df["statik_su_seviyesi_m"].values + 12
    debi = df["pompa_gucu_kW"].values * 0.62 * 367 / basma_yuksekligi
    saat = np.where(df["elektrik_tarifesi"].values == "Çok zamanlı", 126, 105)
    kapasite = debi * saat
    # Talep kapasiteyi aşarsa çekim kapasitede doyar (KIRPMA / EŞİK etkisi)
    cekim = np.minimum(talep, kapasite * rng.uniform(0.85, 1.0, n))

    # Kış/sezon dışı taban kullanım (hayvan sulama, ev) ve davranışsal gürültü
    taban = rng.gamma(2.0, 40, n)
    cekim = (cekim * np.exp(df["kuyu_etkisi"].values + rng.normal(0, 0.18, n))) + taban
    df["haftalik_su_cekimi_m3"] = np.round(cekim, 1)

    # =======================================================================
    # GERÇEKÇİLİK: eksik ve aykırı değerler
    # =======================================================================
    for col, p in {"haftalik_yagis_mm": 0.03, "ruzgar_hizi": 0.04, "statik_su_seviyesi_m": 0.05,
                   "pompa_gucu_kW": 0.02, "ort_sicaklik": 0.02}.items():
        df.loc[rng.random(n) < p, col] = np.nan
    idx = rng.choice(n, 8, replace=False)
    df.loc[idx, "haftalik_ET0_mm"] = np.round(rng.uniform(120, 200, 8), 1)    # sensör arızası
    idx = rng.choice(n, 6, replace=False)
    df.loc[idx, "haftalik_yagis_mm"] = np.round(rng.uniform(150, 260, 6), 1)  # istasyon hatası / sağanak

    # Son düzen
    df["hafta_tarihi"] = df["hafta_tarihi"].dt.strftime("%Y-%m-%d")
    df["kayit_id"] = [f"KH-{i:06d}" for i in range(1, n + 1)]
    for c in ["ort_sicaklik", "ruzgar_hizi", "haftalik_ET0_mm", "haftalik_yagis_mm"]:
        df[c] = df[c].round(1)
    kolonlar = ["kayit_id", "kuyu_id", "kooperatif", "ilce", "hafta_tarihi",
                "kuyu_derinligi_m", "statik_su_seviyesi_m", "pompa_gucu_kW", "sulanan_alan_da",
                "baskin_urun", "sulama_yontemi", "haftalik_yagis_mm", "haftalik_ET0_mm",
                "ort_sicaklik", "ruzgar_hizi", "sayacli_mi", "ruhsatli_mi", "elektrik_tarifesi",
                "haftalik_su_cekimi_m3"]
    return df[kolonlar]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Konya Ovası sentetik veri üreticisi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # İki veri seti için ayrı ama seed'den türetilen akışlar -> biri değişse diğeri değişmez
    ss = np.random.SeedSequence(a.seed)
    rng_s, rng_t = [np.random.default_rng(s) for s in ss.spawn(2)]

    s = uret_siniflandirma(rng_s)
    t = uret_tahmin(rng_t)
    p1 = os.path.join(a.out, "konya_verim_siniflandirma.csv")
    p2 = os.path.join(a.out, "konya_kuyu_su_tahmin.csv")
    s.to_csv(p1, index=False, encoding="utf-8")
    t.to_csv(p2, index=False, encoding="utf-8")

    print(f"[OK] {p1}: {s.shape}")
    print(s["verim_sinifi"].value_counts(normalize=True).round(3).to_string())
    print(f"[OK] {p2}: {t.shape}")
    print(t["haftalik_su_cekimi_m3"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
