# StegoGuard

Veri sızdırma (data exfiltration) amacıyla görüntülere gizlenmiş veriyi, yalnızca **OpenCV + NumPy**
ile matris analizi ve istatistiksel testler kullanarak tespit eden Blue Team / DFIR aracı.

## Kurulum

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Kullanım

```powershell
# Modül 1 – Referanslı karşılaştırma
.venv\Scripts\python -m stegoguard baseline "images(sifresiz).jpeg" images.jpeg

# Modül 2 – Kör analiz (birden fazla dosya -> karşılaştırma tablosu)
.venv\Scripts\python -m stegoguard blind images.jpeg "images(sifresiz).jpeg"

# Testler
.venv\Scripts\python -m unittest discover -s tests -v

# Doğrulama verisi: herhangi bir görüntüden kontrollü LSB örnekleri (PNG)
.venv\Scripts\python lab\make_lsb_samples.py kapak.jpg -o lab\samples
```

Çıktılar `reports/` altına yazılır: JSON rapor + PNG görselleştirmeler.

## Makine öğrenmesi modeli (steghide dedektörü)

Kör analiz, `models/steghide_ensemble.npz` varsa modelin kararını da gösterir
(`--no-model` ile kapatılabilir). Modeli sıfırdan üretmek için:

```powershell
.venv\Scripts\python lab\fetch_bossbase_subset.py --n 500      # 1) 500 temiz görsel (~85 MB)
.venv\Scripts\python lab\prepare_covers.py --n 500 --quality 75 # 2) JPEG'e çevir
docker build -t stegoguard-steghide -f lab\Dockerfile.steghide lab
docker run --rm -v "%CD%:/work" -w /work stegoguard-steghide bash lab/embed_steghide.sh   # 3) steghide
.venv\Scripts\python lab\build_features.py                      # 4) 648 Markov özelliği
.venv\Scripts\python lab\train_eval.py                          # 5) eğit + test et + kaydet
```

| Gizlenen veri | Tespit oranı | Yanlış alarm |
|---|---|---|
| 128 bayt | %35 | %5 |
| 256 bayt | %69 | %5 |
| 512 bayt | %92 | %5 |
| ≥ 1 KB | %100 | %4–5 |

(Karma model, eğitimde görülmemiş 150 fotoğraf ailesi üzerinde.) Sınırlar: yalnızca
steghide ile eğitildi; gri tonlamalı, kalite 75 görsellerden öğrendi. Farklı kaynaklarda
(renkli, farklı kalite) başarı düşebilir; araç bu durumda uyarı verir.

## Gerçek dünya testi ve çeşitlendirilmiş model (varsayılan)

Wikimedia Commons'tan 100 gerçek fotoğraf (`lab/fetch_wikimedia.py`, lisanslar
`datasets/real_world/manifest.csv`'de) ile yapılan test, ilk modelin **kaynak uyuşmazlığı**
yaşadığını gösterdi: iki kez sıkıştırılmış temiz görsellerde yanlış alarm %89'a çıkıyordu.
Çözüm: temiz görselleri çeşitlendirip (tek/çift sıkıştırma, küçültme, kalite 70–95, kamera,
web, WhatsApp benzeri) **aynı görsellere** veri gömerek yeniden eğitmek.

```powershell
.venv\Scripts\python lab\real_world_test.py          # gerçek dünya yanlış alarm ölçümü
.venv\Scripts\python lab\prepare_diverse_covers.py   # 1.139 çeşitli temiz görsel
docker run --rm -v "%CD%:/work" -w /work stegoguard-steghide bash lab/embed_steghide_list.sh datasets/diverse/steghide_jobs.csv datasets/diverse/steghide_results.csv
.venv\Scripts\python lab\build_diverse_features.py   # + JSteg/±1/F5 simülasyonları
.venv\Scripts\python lab\train_diverse.py            # eğit + eski modellerle karşılaştır
```

| (aynı test görselleri) | Eski steghide modeli | **Yeni steghide modeli** |
|---|---|---|
| Ortalama yanlış alarm (7 görsel türü) | %11 | **%5** |
| Web kopyası / kamera orijinali yanlış alarm | %13 / %17 | **%3 / %6** |
| steghide tespiti, 0,10 bit/katsayı | %86 | **%93** |
| steghide tespiti, 0,20 bit/katsayı | %93 | **%98** |

Yük oranı "bpnzac" (sıfır-dışı AC katsayısı başına bit) ile ölçülür; Kali'deki gerçek örnek ≈0,15.
`models/steghide_diverse.npz` artık `blind` komutunun varsayılan modelidir;
`models/universal_diverse.npz` dört algoritmayı birden hedefler (ort. yanlış alarm %9).

### Deney: kartezyen kalibrasyon (olumsuz sonuç)

`stegoguard/features.py` içindeki `cc1368` özellik seti, gözlenen Markov özelliklerine
kalibre edilmiş (4×4 piksel kırpılıp yeniden kuantize edilmiş) görüntünün özelliklerini ve
DCT histogramlarını ekler (`lab/build_diverse_features.py --features cc1368`,
`lab/train_calibrated.py`). İlk bakışta tespit oranı arttı, ancak modeller **aynı yanlış
alarm seviyesinde (%5)** karşılaştırıldığında steghide/±1/JSteg tespitinde kazanç yoktur;
yalnızca F5 (0,20 bit/katsayı) %20 → %35 iyileşir ve çift sıkıştırma yanlış alarmı
değişmez (kalibrasyon tek sıkıştırma varsayar). Varsayılan model bu yüzden değişmedi;
`models/universal_cc.npz` isteğe bağlı olarak kullanılabilir.

## Evrensellik deneyleri (deneysel)

`lab/simulators.py` JSteg, ±1 gömme ve F5'i (matris kodlamalı, mesaj geri okuma testiyle
doğrulanmış) doğrudan DCT katsayıları üzerinde simüle eder.

```powershell
.venv\Scripts\python lab\build_sim_features.py   # 500 görsel × 3 algoritma × 5 yük
.venv\Scripts\python lab\train_universal.py      # A/B/C deneyleri + models\universal_ensemble.npz
.venv\Scripts\python -m stegoguard blind dosya.jpg --model models\universal_ensemble.npz
```

Bulgular (≥1 KB yükte tespit oranı): steghide, JSteg ve ±1, modelin eğitimde **hiç görmediği**
algoritma olarak bile %100 yakalanır (hepsi ±1 tipi değişiklik yapar). F5 farklıdır (mutlak
değeri azaltır, matris kodlamayla çok az değişiklik yapar): görmeden %18, eğitime katılınca %92.
Evrensel model gerçek temiz örneğimizde yanlış alarm verdiği için (muhtemelen internetten
gelen görsellerdeki çift sıkıştırma izi) varsayılan değildir; gerçek dünya temiz JPEG'leriyle
doğrulanması gerekir.

## Önemli teknik not: steghide JPEG'de piksel LSB'si kullanmaz

steghide bir JPEG kapağa gömerken pikselleri değil, **kuantize DCT katsayılarını** değiştirir.
Tek bir katsayıdaki ±1 değişim, ters DCT ile 8×8 bloğun 64 pikseline yayılır. Bu yüzden:

* Piksel farkı "yalnızca LSB" görünmez; LSB'nin ötesinde ±2, ±3… farklar çıkar.
  Baseline modülü bunu algılar ve sizi DCT analizine yönlendirir.
* Gerçek iz DCT uzayındadır. OpenCV katsayılara erişim vermediği için
  `stegoguard/jpeg_parser.py`, JPEG'i Huffman seviyesinde çözen saf Python/NumPy bir
  ayrıştırıcıdır (baseline JPEG; progressive desteklenmez).
* steghide, değer takası (graf-teorik eşleme) ile **global katsayı histogramını korur**.
  Histogram tabanlı ki-kare saldırısı bu yüzden steghide'a karşı zayıftır. Bu bir hata
  değil, aracın tasarım hedefidir. Daha hassas sinyal, kalibrasyon (mod-bazlı histogram,
  bloklanma) metriklerindedir.

"Şifreli veri LSB'de %50 dağılım yaratır" sezgisi doğrudur, ama doğal görüntülerin LSB
düzlemi de zaten ~%50'dir. Ayırt edici olan, bunun istatistiksel karşılığıdır:
**(2k, 2k+1) değer çiftlerinin frekanslarının eşitlenmesi**. Ki-kare saldırısı ve çift
dengesizlik indeksi (PII) tam olarak bunu ölçer.

## Testler

| Alan | Test | Neyi yakalar |
|---|---|---|
| Piksel | Ki-kare (Westfeld–Pfitzmann) + kayan eğri | LSB değiştirme; sıralı gömmenin uzunluğu |
| Piksel | RS analizi (Fridrich) | Rastgele dağıtılmış LSB gömme oranı (tam kapasitede kararsız, orada ki-kare kullanın) |
| Piksel | LSB düzlemi görüntüsü | Görsel saldırı |
| DCT | Ki-kare (0/1 hariç AC) + kayan eğri | JSteg tipi gömme |
| DCT | PII gözlenen / kalibre | Katsayı LSB'lerinin rastgeleleşmesi |
| DCT | Kalibrasyon (4 px kırp + yeniden kuantize) | Kapak istatistiğinden sapma (mod histogramı, bloklanma) |
| Yapı | EOI/IEND sonrası bayt, COM segmenti | Dosya sonuna eklenmiş veri |

Eşikler (`blind.py` başı) literatürdeki tipik değerlerdir. Mutlak eşiği olmayan kalibrasyon
metrikleri için kendi temiz görüntü korpusunuzla bir dağılım çıkarıp eşik belirleyin.
