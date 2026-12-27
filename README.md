# RAG: Vektörel Benzerlik ve HNSW Deneyleri

RAG sistemlerinde bilgi getirme aşamasını inceleyen dört deney. Defter iki soruya yanıt arıyor:

1. Kosinüs benzerliği, Öklid mesafesi ve iç çarpım aynı belgeleri mi öne çıkarır?
2. HNSW, kesin aramaya göre ne kadar hesap kazandırır, karşılığında ne kadar doğruluk kaybettirir?

HNSW algoritması, aramanın her adımı izlenebilsin diye Python ve NumPy ile sıfırdan yazıldı. Süre karşılaştırmasında ayrıca Faiss kullanıldı.

## Öne çıkan sonuçlar

- Normalize vektörlerde üç ölçüt, 200 sorgunun tamamında aynı sıralamayı verdi.
- Ham vektörlerde ilk 10 sonucun örtüşmesi kosinüs ile Öklid arasında 0,24, kosinüs ile iç çarpım arasında 0,19'da kaldı.
- 10.000 belgede `ef` 10'dan 160'a çıkınca Recall@10 0,531'den 0,981'e, sorgu başına mesafe hesabı 392'den 2.855'e yükseldi.
- Faiss ile HNSW, 5.000 belgeye kadar kesin aramadan yavaş kaldı. 50.000 belgede 2,95 kat hızlandı ama Recall@10 0,795'e düştü.

## Deneyler

| Deney | Konu | Veri |
|---|---|---|
| 1 | Vektör geometrisi | 2 boyut, 7 belge, 1 sorgu |
| 2 | Üç ölçütün karşılaştırılması ve normalizasyonun etkisi | 2 boyutlu örnek; 64 boyut, 2.000 belge, 200 sorgu |
| 3 | HNSW katmanları ve tek bir aramanın yolu | 2 boyut, 150 belge |
| 4 | Kesin arama ile HNSW'nin recall, mesafe hesabı ve süre karşılaştırması | 64 boyut, 100 sorgu; 1.000–10.000 belge, Faiss süreleri için 50.000'e kadar |

## Çalıştırma

### Google Colab

1. [Colab](https://colab.research.google.com)'da **Dosya > Not defteri yükle** ile `rag_deneyleri.ipynb` dosyasını açın.
2. **Çalışma zamanı > Tümünü çalıştır** deyin.
3. Paketler kurulduktan sonra oturumu yeniden başlatmanızı isteyen bir hata çıkarsa oturumu yeniden başlatıp tekrar **Tümünü çalıştır** deyin.

### Kendi bilgisayarınızda

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook rag_deneyleri.ipynb
```

Defter Python 3.13 ve iki çekirdekli bir Linux makinede baştan sona yaklaşık 90 saniyede çalıştı.

## Çıktılar

Defter çalışınca şunlar oluşur:

- `results/figures/`: 9 şekil, her biri PDF, SVG ve PNG olarak
- `results/tables/`: 8 tablo, CSV olarak
- `timing_record.json`: Tablo 8 ve Şekil 9'da kullanılan süreler

Rastgelelik tohumu 42'ye sabit olduğundan sonuçlar tekrarlanabilir.

### Süreler hakkında

Süreler donanıma göre değişir. Bu yüzden defter varsayılan olarak yeni ölçüm yapmaz, daha önce kaydedilmiş süreleri çizer. Kendi makinenizde ölçmek için ilgili hücrede şu ayarı değiştirin:

```python
MEASURE_TIME = True
```

Tablo 8 ve Şekil 9 bu durumda defterde kayıtlı olandan farklı çıkar.

## Sınırlılıklar

- Vektörler sentetiktir, gerçek bir embedding modeli kullanılmadı.
- Üretici dil modelinin yanıt kalitesi ölçülmedi.
- Sonuçlar tek bir rastgelelik tohumuna ve belirli HNSW parametrelerine dayanır.
- Sıfırdan yazılan HNSW öğretme amaçlıdır. Gerçek uygulamalar için Faiss gibi bir kütüphane daha uygundur.

## Kaynaklar

- Y. A. Malkov ve D. A. Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs," *IEEE TPAMI*, 42(4), 824–836, 2020. [doi:10.1109/TPAMI.2018.2889473](https://doi.org/10.1109/TPAMI.2018.2889473)
- M. Douze vd., "The Faiss Library," *IEEE Transactions on Big Data*, 12(2), 346–361, 2026. [doi:10.1109/TBDATA.2025.3618474](https://doi.org/10.1109/TBDATA.2025.3618474)
- P. Lewis vd., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," *NeurIPS*, 33, 9459–9474, 2020.
