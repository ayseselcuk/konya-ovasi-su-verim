# 🌾💧 Konya Ovası'nda Su–Verim Dengesi: Uçtan Uca Sınıflandırma ve Regresyon

> ⚠️ **Bu projedeki tüm veriler SENTETİKTİR (simülasyon).** Veriler [`veri_uretici.py`](veri_uretici.py) ile, tarım bilimindeki bilinen mekanizmalar taklit edilerek üretilmiştir: FAO-33 su–verim ilişkisi, Maas-Hoffman tuzluluk eşikleri, FAO-56 bitki su tüketimi ve pompa fiziği. Hiçbir satır gerçek bir çiftçiye, parsele veya kuyuya ait değildir. Amaç, uçtan uca bir veri madenciliği iş akışını kontrollü bir ortamda göstermektir.

Bu repo, **Veri Madenciliği** dersi kapsamında hazırlanmış iki görevden oluşur:

| | Sınıflandırma | Regresyon |
|---|---|---|
| **Soru** | Bir parselin verimi, aynı ürünü eken parsellere göre Düşük / Orta / Yüksek mi? | Bir sulama kuyusundan bu hafta kaç m³ su çekilecek? |
| **Birim** | Parsel-sezon (8.000 satır, 23 özellik) | Kuyu-hafta (120 kuyu × 52 hafta = 6.240 satır) |
| **Hedef** | `verim_sinifi` (3 sınıf, %25/%50/%25) | `haftalik_su_cekimi_m3` (sürekli, çok çarpık) |
| **Ana değerlendirme** | 5-kat Stratified CV + %20 stratified test | 5-kat **GroupKFold (kuyu)** + %20 kuyu bazlı test |
| **Notebook** | [`01_siniflandirma_verim_sinifi.ipynb`](notebooks/01_siniflandirma_verim_sinifi.ipynb) | [`02_tahmin_su_cekimi.ipynb`](notebooks/02_tahmin_su_cekimi.ipynb) |

## 📊 Öne çıkan sonuçlar
Notebook'lar `FAST_MODE=True` ile çalıştırılmıştır. Aşağıdaki tüm sayılar [`results/`](results/) altındaki ZIP'lerden alınmıştır.

### Sınıflandırma (birincil ölçüt: F1-macro)
| Model | CV F1-macro |
|---|---|
| CatBoost | **0,750** |
| XGBoost | 0,748 |
| LightGBM | 0,747 |
| Gradient Boosting | 0,744 |
| HistGB | 0,743 |
| SVM (RBF) | 0,712 |
| Random Forest | 0,711 |
| Lojistik regresyon | 0,687 |
| Karar ağacı | 0,677 |
| KNN | 0,524 |
| Dummy (çoğunluk) | 0,222 |

**Nihai model:** CatBoost (RandomizedSearchCV ile ayarlı, CV F1-macro 0,754). **Test kümesinde:**

| Ölçüt | Değer |
|---|---|
| F1-macro | 0,751 |
| Accuracy | 0,759 |
| Balanced accuracy | 0,735 |
| Cohen's kappa | 0,603 |
| Kuadratik ağırlıklı kappa | 0,735 |
| MCC | 0,607 |
| ROC-AUC (OvR, macro) | 0,910 |

- **Hataların yapısı:** Testteki hataların %41'i "Yüksek → Orta" karışmasıdır. Büyük hata (Düşük ↔ Yüksek) 1.600 parselde yalnızca 3 kez görüldü.
- **İstatistiksel testler:** Friedman testi anlamlıdır (χ² = 71,5; p ≈ 2×10⁻⁹). Ancak en iyi beş boosting modeli arasındaki farklar, Nadeau-Bengio düzeltmeli t-testinde anlamlı değildir.
- **En önemli değişkenler (permütasyon önemi):** `sulama_yontemi`, `ekim_gun_sezon` (ekim gecikmesi), `sezon_yagis_mm`, `toprak_EC_dS_m`, `azot_kg_da`. Hedefe hiçbir etkisi olmayacak şekilde üretilen `tarsim_sigortali` sıfıra yakın çıktı. Bu da modelin doğru sinyali öğrendiğini doğruluyor.

### Regresyon (birincil ölçüt: R², kuyu bazlı GroupKFold)
| Model | CV R² | CV MAE (m³) |
|---|---|---|
| HistGB | **0,769** | 1.245 |
| CatBoost | 0,769 | 1.310 |
| LightGBM | 0,764 | 1.273 |
| XGBoost | 0,756 | 1.305 |
| Extra Trees | 0,743 | 1.241 |
| Random Forest | 0,727 | 1.303 |
| MLP | 0,683 | 1.573 |
| SVR | 0,634 | 1.760 |
| Ridge / Doğrusal regresyon | 0,369 | 2.844 |
| Dummy | −0,005 | 3.734 |

**Nihai model:** HistGB (ayarlı, CV R² 0,773). **Test kümesinde (24 yeni kuyu):**

| Ölçüt | Değer |
|---|---|
| R² | 0,844 |
| MAE | 1.040 m³ |
| RMSE | 2.001 m³ |
| MedAE | 243 m³ |

**Panel veri dersi:** Aynı referans model (HistGB), bölme stratejisine göre çok farklı skorlar aldı:

| Bölme stratejisi | R² |
|---|---|
| Rastgele KFold | 0,890 |
| GroupKFold (kuyu) | 0,768 |
| GroupKFold (kooperatif) | 0,749 |
| KFold, `shuffle=False` | −2,15 |
| TimeSeriesSplit | −9,60 |

Rastgele bölme, kuyuları ezberleyerek iyimser bir skor verir. Zaman bazlı bölmelerde ise model kışın eğitilip yazı tahmin etmeye çalıştığı için başarısız olur.

**Diğer bulgular:**
- **MAPE tuzağı:** Tüm test kümesinde MAPE %459 çıktı, çünkü kış haftalarında hedef çok küçük. Yalnızca sulama haftalarında (y > 500 m³) MAPE %35.
- **Log dönüşümü:** Hedefe log uygulamak Ridge'i kötüleştirdi (0,369 → 0,116), HistGB'yi ise iyileştirdi (0,759 → 0,791). Dönüşümün faydası varsayılmamalı, ölçülmelidir.
- **Negatif tahmin:** Boosting modeli testteki tahminlerin 325'inde negatif değer üretti. Su çekimi negatif olamayacağı için bu tahminler 0'da kırpıldı.

## 🗂️ Repo yapısı
```
.
├── README.md                         ← bu dosya
├── veri_uretici.py                   ← sentetik veri üreticisi (seed=42, deterministik)
├── data/
│   ├── konya_verim_siniflandirma.csv ← 8.000 × 25
│   └── konya_kuyu_su_tahmin.csv      ← 6.240 × 19
├── VERI_KARTI_siniflandirma.md       ← Kaggle veri kartı (değişken sözlüğü, üretim mekanizması, lisans)
├── VERI_KARTI_tahmin.md
├── notebooks/
│   ├── 01_siniflandirma_verim_sinifi.ipynb   ← çıktılarıyla birlikte
│   └── 02_tahmin_su_cekimi.ipynb
├── results/
│   ├── ciktilar_siniflandirma.zip    ← tüm tablo (CSV) ve grafikler (PNG) + summary.json + 00_MANIFEST.md + REPORT_PROMPT.md
│   ├── ciktilar_tahmin.zip
│   └── modeller/                     ← eğitilmiş nihai modeller (joblib), ZIP'lerin dışında
├── dogrulama/
│   ├── zorluk_testi.py               ← "veri ne çok kolay ne çok zor" doğrulaması
│   ├── zorluk_testi_cikti.txt
│   └── uretim_cikti.txt
├── requirements.txt
└── LICENSE                           ← kod: MIT, veri: CC BY 4.0
```

## 🚀 Kaggle'da çalıştırma (adım adım)
**1. Veri setini Kaggle'a yükleyin**
1. kaggle.com → **Datasets** → **New Dataset**.
2. `data/` altındaki iki CSV'yi sürükleyip bırakın. Başlık önerisi: *"Konya Ovası Su–Verim (Sentetik)"*.
3. **Create** dedikten sonra veri seti sayfasında **Edit** ile açıklama alanına `VERI_KARTI_siniflandirma.md` ve `VERI_KARTI_tahmin.md` içeriklerini yapıştırın. Lisans olarak **CC BY 4.0** seçin.
4. Etiket önerileri: *agriculture, water, classification, regression, synthetic data, Turkey*.

**2. Notebook'u açın**
1. **Code** → **New Notebook** → üst menüden **File → Import Notebook** → `notebooks/01_siniflandirma_verim_sinifi.ipynb` dosyasını yükleyin.
2. Sağ panelde **Add Input** (veya *Add Data*) → kendi veri setinizi arayıp ekleyin. CSV, `/kaggle/input` altında **otomatik bulunur**; dosya yolunu değiştirmenize gerek yok.
3. *Settings*: CPU yeterlidir; internet gerekmez. XGBoost, LightGBM ve CatBoost Kaggle'da kurulu gelir. Kurulu değilse ilgili model otomatik atlanır.
4. **Run All**. `FAST_MODE=True` ile bu repodaki test ortamında (2 çekirdek) sınıflandırma yaklaşık 7,5 dk, regresyon yaklaşık 5 dk sürdü. Tam çalışma için CONFIG hücresinde `FAST_MODE=False` yapın: daha fazla ağaç, 30 seed ve 40 RandomizedSearch denemesi kullanılır, süre uzar.
5. Çıktılar `/kaggle/working/` altına yazılır:
   - `ciktilar_siniflandirma.zip`: tüm tablolar, grafikler, `summary.json`, `00_MANIFEST.md`, `REPORT_PROMPT.md`
   - `nihai_model_siniflandirma.joblib`: eğitilmiş model (ZIP'in dışında)

   Bunları sağ paneldeki **Output** bölümünden indirebilir ya da **Save Version → Save & Run All** ile kalıcı hâle getirebilirsiniz.
6. Aynı adımları `02_tahmin_su_cekimi.ipynb` için tekrarlayın.

> 📱 **Telefondan:** Kaggle mobil tarayıcıda da çalışır, ancak notebook'u içe aktarma ve veri yükleme adımlarını bilgisayardan yapmak çok daha rahattır.

## 💻 Yerelde / Colab'da çalıştırma
```bash
pip install -r requirements.txt
python veri_uretici.py                  # data/ altındaki CSV'leri yeniden üretir (seed=42 -> aynı dosyalar)
python dogrulama/zorluk_testi.py        # zorluk doğrulaması (~1 dk)
cd notebooks && jupyter notebook        # veya: jupyter nbconvert --to notebook --execute 01_siniflandirma_verim_sinifi.ipynb
```
**Colab:** CSV'yi notebook ile aynı klasöre (`/content`) yükleyin. `csv_bul()` fonksiyonu dosyayı bulunduğu klasörde ve alt klasörlerde arar.

**Weka:** CSV'ler doğrudan Weka Explorer'da açılabilir (*Open file → CSV*). Türkçe karakterler için dosya UTF-8'dir. Weka'da `kayit_id` sütununu *Remove* filtresiyle çıkarmayı unutmayın.

## 🧪 Notebook'ların içeriği
Her iki notebook da aynı iskeleti izler ve tüm açıklamalar Türkçedir:
1. **CONFIG** hücresi (dosya, hedef, çıkarılacak sütunlar, tarih/grup/zaman sütunları, seed, test oranı, CV kat sayısı, birincil ölçüt, `FAST_MODE`)
2. CSV'yi `/kaggle/input` altında **otomatik bulma**
3. **EDA:** özet, eksik değerler (ve regresyonda kuyu × hafta eksik haritası), dağılımlar, aykırı değerler, hedef dağılımı, korelasyon, kategorik–hedef ilişkisi (Cramér's V), zaman eğilimi
4. **Ön işleme:** `Pipeline` + `ColumnTransformer`. **Veri sızıntısı deneyi:** 2.000 rastgele sütunla, CV dışında özellik seçimi yapmanın skoru nasıl şişirdiği gösterilir.
5. **Bölme stratejileri:** hold-out, stratified, k-fold, repeated k-fold, ShuffleSplit, 10 seed ile seed etkisi, test oranı etkisi. Regresyonda ek olarak `shuffle=False`, GroupKFold (kuyu ve kooperatif) ve TimeSeriesSplit.
6. **16–17 model** (Dummy dahil), aynı CV katlarında, çoklu ölçüt ve süre ölçümüyle
7. **Friedman testi** ve **eşleştirilmiş t-testi** (klasik ve Nadeau-Bengio düzeltmeli)
8. Eğitim vs test **aşırı öğrenme** kontrolü
9. **Hiperparametre:** parametre-etki tablosu, 4 validation curve, GridSearchCV ısı haritası, en iyi 3 model için RandomizedSearchCV ve öncesi/sonrası karşılaştırma
10. Nihai modelin **CV'ye göre** seçimi ve ayrıntılı ölçütler:
    - Sınıflandırma: karmaşıklık matrisi, özgüllük, kappa, MCC, log loss, ROC ve PR eğrileri
    - Regresyon: R², düzeltilmiş R², MAE, RMSE, MAPE, sMAPE, MedAE ve artık analizi
11. Öğrenme eğrisi, permütasyon önemi ve modelin kendi önemi, **hata analizi** (en çok karışan sınıflar / en büyük hatalar, gruplara ve aylara göre hata)
12. **Tek ZIP:** CSV + PNG, `summary.json`, `00_MANIFEST.md`, `REPORT_PROMPT.md`. Model ZIP'in dışına kaydedilir.
13. **Tartışma soruları**

Sürüm uyumluluğu: `OneHotEncoder` (`sparse` → `sparse_output`), matplotlib `boxplot` (`labels` → `tick_labels`) ve pandas 2/3 string tipi farkları için geriye uyumlu kod kullanılmıştır. Test ortamı: Python 3, scikit-learn 1.9.1, pandas 3.0.5, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10.

## 📝 Raporlama
Her ZIP'teki `REPORT_PROMPT.md`, ZIP içeriğiyle birlikte bir LLM'e verildiğinde yalnızca dosyalardaki sayıları kullanarak Türkçe bir rapor yazdırmak için hazırlanmış bir istemdir.

## 🔬 Neden sentetik veri?
- **Özgünlük:** Binlerce kez kullanılmış hazır veri setleri yerine, Türkiye'nin gündemdeki su problemine (yeraltı suyu düşüşü, obruklar) dair özgün bir senaryo.
- **Doğrulanabilirlik:** Gerçek mekanizma bilindiği için modelin "doğru şeyi" öğrenip öğrenmediği kontrol edilebilir. Örneğin hedefe etkisi olmayan `tarsim_sigortali` değişkeninin önemi sıfıra yakın çıktı.
- **Kontrollü zorluk:** Eşik ve etkileşim etkileri, doğrusal modeller ile boosting arasında anlamlı bir fark yaratacak şekilde tasarlandı (bkz. `dogrulama/`).
- **Sınırlılık:** Sonuçlar simülasyon varsayımlarına bağlıdır ve gerçek Konya Ovası hakkında bir iddia taşımaz.

## 📄 Lisans ve atıf
- Kod: **MIT**. Veri: **CC BY 4.0**.
- Atıf: *"Konya Ovası Su–Verim Sentetik Veri Seti ve Analizi (2026). veri_uretici.py, seed=42. Simülasyon verisidir."*
