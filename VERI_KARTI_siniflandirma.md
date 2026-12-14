# Veri Kartı — Konya Ovası Parsel Verim Sınıfı (Sentetik)

> ⚠️ **BU VERİ SETİ SENTETİKTİR (SİMÜLASYON).** Hiçbir satır gerçek bir çiftçiye, parsele veya ölçüme ait değildir. Veri `veri_uretici.py` ile, tarım bilimindeki bilinen mekanizmalar taklit edilerek üretilmiştir. Değerlerin büyüklük mertebeleri gerçekçi olacak şekilde seçilmiştir, ancak hiçbir bulgu gerçek Konya Ovası hakkında bir iddia olarak kullanılmamalıdır.

| | |
|---|---|
| **Dosya** | `konya_verim_siniflandirma.csv` (UTF-8, virgülle ayrılmış) |
| **Boyut** | 8.000 satır × 25 sütun (1 ID + 23 özellik + 1 hedef) |
| **Analiz birimi** | Parsel-sezon (her satır bir parselin bir üretim sezonu; sezonlar 2019–2024) |
| **Görev** | Çok sınıflı sınıflandırma (3 sınıf, sıralı) |
| **Hedef** | `verim_sinifi` ∈ {Düşük, Orta, Yüksek} |
| **Üretim** | `python veri_uretici.py --seed 42` (deterministik; aynı seed → aynı dosya) |

## 1. Problem tanımı
Konya Ovası, Türkiye'nin en önemli tahıl ve şeker pancarı üretim alanlarından biridir. Bölgede yeraltı suyu seviyesinin düşmesi ve toprak tuzluluğu ciddi sorunlardır. Bu veri seti şu soruyu sorar: **Bir parselin sezon sonundaki verimi, aynı ürünü eken parsellere göre düşük mü, orta mı, yüksek mi olacak?** Bu sorunun yanıtı, sezon ortasında risk altındaki parselleri belirlemeye yardımcı olabilir.

## 2. Verinin nasıl üretildiği
Her parsel için önce özellikler rastgele ama birbiriyle tutarlı biçimde üretilir. Örneğin deneyimli çiftçinin sertifikalı tohum kullanma olasılığı daha yüksektir, kışlık tahıllar sonbaharda ekilir ve ilçeye göre yağış, tuzluluk ve yeraltı suyu derinliği farklıdır. Ardından **gizli bir "göreli verim"** şu çarpanların çarpımı olarak hesaplanır:

| Mekanizma | Kaynak/esin | Tür |
|---|---|---|
| Su karşılama oranı → verim kaybı `1 − ky·(1 − W)` | FAO-33 verim tepki katsayıları (ky) | Doğrusal + kırpma |
| Sulama katkısı, yeraltı suyu ~95 m'den derinse sigmoid ile azalır | Pompa maliyeti/debisi | **Eşik** |
| Kuru tarım × kumlu toprak dezavantajı | Su tutma kapasitesi | **Etkileşim** |
| Tuzluluk: ürüne özgü eşiğin üstünde doğrusal kayıp | Maas-Hoffman (buğday 6, arpa 8, pancar 7, mısır 1,7, ayçiçeği 4,8 dS/m) | **Eşik** |
| Salma sulama tuzluluğun etkisini artırır | Tuz birikimi | **Etkileşim** |
| Ekim gecikmesi: 10 gün toleranstan sonra kayıp | Agronomik pratik | **Eşik** |
| Azotun azalan getirisi; kuraklıkta faydası yarıya iner | Azot-su etkileşimi | Doğrusal olmayan + **etkileşim** |
| Sıcak gün stresi, sulama ile hafifler | Çiçeklenme/dane dolumu stresi | **Etkileşim** |
| Münavebe, sertifikalı tohum, deneyim, organik madde, pH, eğim, ilaçlama, kooperatif | Literatür yönleri | Küçük doğrusal etkiler |
| Gözlenmeyen parsel kalitesi + şans (dolu, hastalık vb.) | — | **Rastgele gürültü** (log-normal) |

`nisan_NDVI`, kışlık tahıllarda erken sezon canlılığından (ekim zamanı, azot, yağış, gizli kalite) gürültülü olarak türetilir. Yazlık ürünlerde nisan ayında bitki henüz çıkmadığı için çıplak toprak değeri taşır ve bilgi içermez.

**Hedefin tanımı:** Göreli verim her ürün içinde sıralanır. Alt %25 **Düşük**, üst %25 **Yüksek**, arası **Orta** olarak etiketlenir. Göreli verimin kendisi ve kg/da verim CSV'ye **yazılmaz**.

**Gerçekçilik eklemeleri (hedef üretildikten sonra):** 7 sütunda %2–6 eksik değer; `parsel_alani_da` (12 adet, 2.500–6.000 da), `azot_kg_da` (10 adet, 120–300; birim hatası) ve `toprak_EC_dS_m` (8 adet, 25–40; laboratuvar hatası) sütunlarında aykırı değerler.

**Veri sızıntısı kontrolü:** Hedefi doğrudan veren bir değişken (hasat verimi, hasat sonrası NDVI, sigorta tazminatı vb.) yoktur. Tüm özellikler sezon ortasına kadar bilinebilecek bilgilerdir.

## 3. Değişken sözlüğü
| # | Sütun | Tür | Birim / değerler | Açıklama | Eksik % |
|---|---|---|---|---|---|
| 1 | `kayit_id` | ID | PS-000001… | Satır kimliği. **Modelde kullanılmamalı** | 0 |
| 2 | `sezon_yili` | Sayısal (yıl) | 2019–2024 | Hasat yılı | 0 |
| 3 | `ilce` | Kategorik | 10 ilçe | Karatay, Çumra, Ereğli, Karapınar, Cihanbeyli, Kulu, Sarayönü, Altınekin, Kadınhanı, Ilgın | 0 |
| 4 | `urun` | Kategorik | 5 ürün | Buğday, Arpa, Şeker pancarı, Mısır, Ayçiçeği | 0 |
| 5 | `sulama_yontemi` | Kategorik | 4 | Damla, Yağmurlama, Salma, Kuru tarım | 0 |
| 6 | `ekim_tarihi` | Tarih | YYYY-AA-GG | Kışlıklar bir önceki yılın sonbaharında | 0 |
| 7 | `toprak_tipi` | Kategorik | 4 | Killi, Killi-tınlı, Tınlı, Kumlu-tınlı | 2,7 |
| 8 | `toprak_EC_dS_m` | Sayısal | dS/m | Toprak tuzluluğu (elektriksel iletkenlik) | 3,8 |
| 9 | `organik_madde_yuzde` | Sayısal | % | Toprak organik maddesi | 2,6 |
| 10 | `toprak_pH` | Sayısal | — | Toprak pH'ı (kireçli, 7,0–8,8) | 0 |
| 11 | `parsel_alani_da` | Sayısal | dekar | Parsel büyüklüğü (sağa çarpık, aykırılar var) | 0 |
| 12 | `egim_yuzde` | Sayısal | % | Arazi eğimi | 0 |
| 13 | `onceki_urun` | Kategorik | 7 | Bir önceki sezonun ürünü (Nadas ve Nohut dahil) | 0 |
| 14 | `ciftci_deneyimi_yil` | Sayısal | yıl | Çiftçinin deneyimi | 2,1 |
| 15 | `sertifikali_tohum` | Kategorik | Evet/Hayır | Sertifikalı tohum kullanımı | 0 |
| 16 | `kooperatif_uyesi` | Kategorik | Evet/Hayır | Tarım kooperatifi üyeliği | 0 |
| 17 | `tarsim_sigortali` | Kategorik | Evet/Hayır | TARSİM sigortası. **Hedefe doğrudan etkisi yok**, yalnızca deneyimle korelasyonlu | 0 |
| 18 | `azot_kg_da` | Sayısal | kg/da | Uygulanan saf azot (aykırılar var) | 0 |
| 19 | `ilaclama_sayisi` | Sayısal (sayım) | adet | Sezon içi ilaçlama sayısı | 0 |
| 20 | `sezon_yagis_mm` | Sayısal | mm | Sezon toplam yağışı | 0 |
| 21 | `haziran_ort_max_sicaklik` | Sayısal | °C | Haziran ortalama maksimum sıcaklık | 2,1 |
| 22 | `sicak_gun_sayisi_32C` | Sayısal (sayım) | gün | 32 °C'yi aşan gün sayısı | 0 |
| 23 | `yeralti_su_derinligi_m` | Sayısal | m | En yakın gözlem kuyusunda yeraltı suyu derinliği | 5,0 |
| 24 | `nisan_NDVI` | Sayısal | 0–1 | Nisan ayı uydu bitki örtüsü indeksi (erken sezon) | 5,9 |
| 25 | **`verim_sinifi`** | **Hedef** | Düşük/Orta/Yüksek | Ürün içi göreli verim çeyrekliğine göre sınıf | 0 |

## 4. Hedef dağılımı
| Sınıf | Adet | Oran |
|---|---|---|
| Düşük | 2.001 | %25,0 |
| Orta | 3.998 | %50,0 |
| Yüksek | 2.001 | %25,0 |

Ürün dağılımı: Buğday 3.055, Arpa 1.630, Şeker pancarı 1.184, Mısır 1.131, Ayçiçeği 1.000.

## 5. Zorluk doğrulaması (`dogrulama/zorluk_testi.py`, 5-kat stratified CV, F1-macro)
| Model | F1-macro |
|---|---|
| Dummy (çoğunluk sınıfı) | 0,222 |
| Lojistik regresyon | 0,690 |
| Random Forest | 0,706 |
| HistGradientBoosting | 0,744 |
| LightGBM | 0,747 |

## 6. Gerçek hayatta bu değişkenler nereden toplanabilir?
Çiftçi Kayıt Sistemi (ÇKS: ilçe, ürün, parsel alanı, ekim tarihi), toprak analiz laboratuvarları (EC, pH, organik madde), TARSİM, MGM meteoroloji istasyonları (yağış, sıcaklık), Sentinel-2 uydu görüntüleri (NDVI), DSİ yeraltı suyu gözlem kuyuları, kooperatif kayıtları ve çiftçi anketleri.

## 7. Bilinen sınırlılıklar
- İlişkiler bilinçli olarak basitleştirilmiştir. Gerçek tarımda zararlılar, dolu ve pazar fiyatı gibi çok daha fazla etken vardır.
- Her satır bağımsız bir parseldir. Aynı parselin yıllar arası ilişkisi modellenmemiştir.
- Sınıf tanımı ürün içi göreli olduğu için `urun` tek başına sınıfı belirlemez.

## 8. Lisans önerisi
- **Veri:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sentetik ve tamamen yazarın üretimidir. Atıf verilerek serbestçe kullanılabilir. (Daha serbest bir seçenek: CC0.)
- **Kod (`veri_uretici.py`, notebook'lar):** MIT.
- **Atıf önerisi:** *"Konya Ovası Su–Verim Sentetik Veri Seti (2026). veri_uretici.py, seed=42. Simülasyon verisidir."*
