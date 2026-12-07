# Paket hakkında

Bu paket kabul edilen makalenin son revizyon kodlarını, sayısal deney sonuçlarını ve son tablo/şekil üretim betiğini içerir. Kaynak dosyalar değiştirilmeden kopyalanmıştır.

Ana deney kodu `dc_rev/`, nihai makale çıktıları `paper_outputs/published/`, bunları üreten betik `paper_analysis/make_rev1_outputs.py` içindedir. İngilizce `README.md` GitHub ana sayfası için hazırlanmıştır.

Veri setleri, model ağırlıkları, embedding dosyaları, indeksler, sorgu metinleri, sıralama arşivleri, yerel günlükler ve makalenin PDF/LaTeX kaynakları pakete alınmamıştır. Bağımlılıkların kaynak kodları da dahil değildir. Paket yalnız yazar kodu, türetilmiş sayısal sonuçlar ve bu pakete ait açıklamaları içerir.

Ana tablolar sekiz özgün veri seti × 12 model üzerinden hesaplanır. Ek üç veri setini aynı ortalamaya katmak farklı sonuç verir. Çalışmayı yeniden koşmadan, yalnız paket içindeki dört rapordan tablo ve şekiller yeniden üretilebilir; komutlar `README.md` içindedir.

Yeniden deney çalıştırmak için ayrı çalışma klasörü oluşturulmalıdır. Paket hazırlığı bir yazılım lisansı atamamıştır; GitHub'da yayımlamadan önce kendi kodunuz için tercih ettiğiniz lisansı ekleyebilirsiniz.
