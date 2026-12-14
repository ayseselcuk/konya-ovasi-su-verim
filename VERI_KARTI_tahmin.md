# Veri Kartı — Konya Ovası Haftalık Kuyu Su Çekimi (Sentetik)

> ⚠️ **BU VERİ SETİ SENTETİKTİR (SİMÜLASYON).** Hiçbir satır gerçek bir kuyuya, kooperatife veya sayaç okumasına ait değildir. Veri `veri_uretici.py` ile, bitki su tüketimi ve pompa fiziği gibi mekanizmalar taklit edilerek üretilmiştir. Bulgular gerçek Konya Ovası hakkında bir iddia olarak kullanılmamalıdır.

| | |
|---|---|
| **Dosya** | `konya_kuyu_su_tahmin.csv` (UTF-8, virgülle ayrılmış) |
| **Boyut** | 6.240 satır × 19 sütun (120 kuyu × 52 hafta) |
| **Analiz birimi** | Kuyu-hafta (2024 yılı) |
| **Görev** | Regresyon |
| **Hedef** | `haftalik_su_cekimi_m3` (sürekli, m³/hafta) |
| **Grup yapısı** | `kuyu_id` (120), `kooperatif` (12) |
| **Zaman boyutu** | `hafta_tarihi` (52 hafta) |
| **Üretim** | `python veri_uretici.py --seed 42` (deterministik) |

## 1. Problem tanımı
Konya Ovası'nda tarımsal sulamanın büyük kısmı yeraltı suyu kuyularından yapılır. Kuyu bazında haftalık su çekimini tahmin etmek, su bütçesi planlaması, enerji talebi tahmini ve olağandışı çekimlerin (ör. kaçak kullanım) fark edilmesi için değerlidir. Soru şu: **Bir kuyudan bu hafta kaç m³ su çekilecek?**

## 2. Verinin nasıl üretildiği
1. **Kuyu özellikleri** (statik): kooperatif ve ilçe, kuyu derinliği, pompa gücü, sulanan alan, baskın ürün, sulama yöntemi, sayaç/ruhsat durumu, elektrik tarifesi ve gözlenmeyen bir "çiftçi alışkanlığı" etkisi.
2. **Haftalık hava** (ilçe düzeyinde ortak + kuyu düzeyinde küçük sapma): sinüs biçimli mevsimsellikle sıcaklık, rüzgâr, ET0 (referans bitki su tüketimi) ve yaz aylarında azalan yağış.
3. **Hedef** şu adımlarla hesaplanır:

| Adım | Formül / mekanizma | Tür |
|---|---|---|
| Bitki katsayısı Kc | Ürüne özgü haftalık eğri (FAO-56'dan esinli; ör. buğdayda 10.–27. haftalar, mısırda 20.–38. haftalar) | Doğrusal olmayan, mevsimsel |
| Bitki su tüketimi | ETc = Kc × ET0 | **Etkileşim** (çarpımsal) |
| Net ihtiyaç | max(0, ETc − 0,8 × yağış) | Kırpma |
| Yağmur ertelemesi | Haftalık yağış > 15 mm ise sulama %35'e düşer | **Eşik** |
| Brüt ihtiyaç | net / randıman (damla 0,90, yağmurlama 0,75, salma 0,50) × alan (1 mm × 1 da = 1 m³) | Çarpımsal |
| Davranış | Sayaçsız kuyu ×1,25, sayaçsız + salma ek ×1,15, ruhsatsız ×1,08 | **Etkileşim** |
| Pompa kapasitesi | Q ≈ P(kW) × 0,62 × 367 / (statik seviye + 12 m); haftada 105 saat (çok zamanlı tarifede 126 saat) | Fizik |
| Çekim | min(talep, kapasite) | **Eşik / doyma** |
| Gürültü | × exp(kuyu etkisi + N(0; 0,18)) + taban kullanım (hayvan/ev) | **Rastgele gürültü** |

**Gerçekçilik eklemeleri:** 5 sütunda %2–5 eksik değer. `haftalik_ET0_mm` (8 adet, sensör arızası, 120–200 mm) ve `haftalik_yagis_mm` (6 adet, 150–260 mm) sütunlarında aykırı değerler.

**Veri sızıntısı kontrolü:** Elektrik tüketimi, fatura tutarı veya sayaç okuması gibi hedefi doğrudan ele veren bir değişken yoktur. `kuyu_id` ve `kayit_id` yalnızca tanımlayıcıdır; özellik olarak kullanılmamalıdır (`kuyu_id` grup bölmesi için kullanılır).

## 3. Değişken sözlüğü
| # | Sütun | Tür | Birim / değerler | Açıklama | Eksik % |
|---|---|---|---|---|---|
| 1 | `kayit_id` | ID | KH-000001… | Satır kimliği | 0 |
| 2 | `kuyu_id` | ID / grup | KY-0001…KY-0120 | Kuyu kimliği (GroupKFold için) | 0 |
| 3 | `kooperatif` | Kategorik / grup | 12 | Sulama kooperatifi (ad ilçeyi içerir) | 0 |
| 4 | `ilce` | Kategorik | — | Kuyunun ilçesi | 0 |
| 5 | `hafta_tarihi` | Tarih | YYYY-AA-GG | Haftanın ilk günü (2024) | 0 |
| 6 | `kuyu_derinligi_m` | Sayısal | m | Kuyu derinliği | 0 |
| 7 | `statik_su_seviyesi_m` | Sayısal | m | Haftalık statik su seviyesi (yazın düşer) | 5,1 |
| 8 | `pompa_gucu_kW` | Sayısal | kW | Dalgıç pompa gücü (15–110) | 2,1 |
| 9 | `sulanan_alan_da` | Sayısal | dekar | Kuyudan sulanan toplam alan | 0 |
| 10 | `baskin_urun` | Kategorik | 5 | Buğday, Arpa, Şeker pancarı, Mısır, Ayçiçeği | 0 |
| 11 | `sulama_yontemi` | Kategorik | 3 | Damla, Yağmurlama, Salma | 0 |
| 12 | `haftalik_yagis_mm` | Sayısal | mm | Haftalık yağış (aykırılar var) | 2,8 |
| 13 | `haftalik_ET0_mm` | Sayısal | mm | Haftalık referans evapotranspirasyon (aykırılar var) | 0 |
| 14 | `ort_sicaklik` | Sayısal | °C | Haftalık ortalama sıcaklık | 2,1 |
| 15 | `ruzgar_hizi` | Sayısal | m/s | Haftalık ortalama rüzgâr | 4,0 |
| 16 | `sayacli_mi` | Kategorik | Evet/Hayır | Akıllı sayaç var mı | 0 |
| 17 | `ruhsatli_mi` | Kategorik | Evet/Hayır | Kuyu ruhsatlı mı | 0 |
| 18 | `elektrik_tarifesi` | Kategorik | Tek zamanlı / Çok zamanlı | Tarımsal sulama elektrik tarifesi | 0 |
| 19 | **`haftalik_su_cekimi_m3`** | **Hedef** | m³/hafta | Haftalık çekilen su | 0 |

## 4. Hedef dağılımı
| İstatistik | Değer (m³/hafta) |
|---|---|
| Ortalama | 2.901,3 |
| Std | 5.100,5 |
| Min | 1,1 |
| %25 | 57,5 |
| Medyan | 122,4 |
| %75 | 4.375,5 |
| Maks | 45.389,2 |

Dağılım **iki tepelidir ve sağa çok çarpıktır**: kış haftalarında yalnızca taban kullanım vardır, sulama sezonunda binlerce m³ çekilir. Log dönüşümü ve MAPE'nin yanıltıcılığı notebook'ta ele alınmıştır.

## 5. Zorluk doğrulaması (`dogrulama/zorluk_testi.py`, R²)
| Model | KFold (rastgele) | GroupKFold (kuyu) |
|---|---|---|
| Dummy (ortalama) | −0,002 | −0,004 |
| Ridge | 0,404 | 0,382 |
| HistGradientBoosting | 0,897 | 0,767 |
| LightGBM | 0,895 | 0,771 |

Rastgele bölme ile kuyu bazlı bölme arasındaki fark, panel verilerde grup bazlı değerlendirmenin neden gerekli olduğunu gösterir.

## 6. Gerçek hayatta bu değişkenler nereden toplanabilir?
DSİ kuyu ruhsat kayıtları ve gözlem kuyuları (derinlik, statik seviye), sulama kooperatifleri, MEDAŞ tarımsal sulama abonelikleri (pompa gücü, tarife), akıllı sayaç sistemleri, Çiftçi Kayıt Sistemi (ürün, alan), MGM istasyonları (yağış, sıcaklık, rüzgâr) ve FAO-56 Penman-Monteith ile hesaplanan ET0.

## 7. Bilinen sınırlılıklar
- Tek yıl (2024) vardır. Yıllar arası değişkenlik ve gerçek bir zaman serisi tahmini (gelecek yıl) değerlendirilemez.
- Kuyu başına tek bir "baskın ürün" varsayılmıştır.
- Kuyular arası etkileşim (aynı akiferi paylaşma) modellenmemiştir.

## 8. Lisans önerisi
- **Veri:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (veya CC0). **Kod:** MIT.
- **Atıf önerisi:** *"Konya Ovası Kuyu Su Çekimi Sentetik Veri Seti (2026). veri_uretici.py, seed=42. Simülasyon verisidir."*
