# Kanıta dayalı doğrulama prototipi

## İlk 10 adayın kapsam kontrolü (v5)

Colab ve `/retrieve` aynı `coverage` alanını üretir. Reranker sırasındaki ilk
10 metin incelenir. Eski ilk 5 listeleri ve `max_sources` sınırı korunur.
Reranker kapalıysa mevcut embedding seçimleri incelenir. Model hatasında
kapsam boş bırakılır. Bu deney gerçeklik kararı vermez ve /verify için
gönderilen paragraf sayısını değiştirmez.

| Durum | Anlamı |
| --- | --- |
| missing_details | En az bir ad veya sayı bulunamadı |
| date_review | İddiadaki tarih bulunamadı |
| negation_review | İddiada olumsuz ifade var |
| markers_found | Aranan ifadeler havuzda geçti |
| no_markers | Kurallar izlenecek ifade çıkaramadı |
| no_passages | İncelenecek metin yok |

İlk uygun durum gösterilir. Ayrıntı alanları diğer eksikleri de korur.
`checks` her paragrafı sırası ve kimliğiyle gösterir. Farklı metinlerde geçen
ifadeler farklı olaylarla ilgili olabilir. İngilizce büyük harf, sayı ve
takvim kuralları eş anlamları, takma adları veya tüm tarih biçimlerini
yakalayamaz. Yayın tarihi kullanılmaz. Başka bir tarihin bulunması tek
başına çelişki sayılmaz. Olumsuzluk denetimi yalnız iddiadaki sözcüklere bakar.

Kayıtlı v4 veya v5 sonuçlarını çevrimdışı incelemek için proje kökünde
`python -m scripts.replay_coverage rag_reranker_comparison.json` çalıştırın.
Çıktı `artifacts/coverage/replay.json` yoluna yazılır. Yeni Colab deneyi
`rag_coverage_result.json` üretir. Önceki RRF deneyi yalnız etiketlenen
orijinal kayıtla `python scripts/compare_mpox_rrf.py rag_reranker_comparison.json`
komutuyla tekrarlanabilir.

Bu modül, mevcut haber sınıflandırıcısından bağımsızdır. `/predict` yalnızca
eğitim verisindeki dil örüntülerine göre bir sınıf tahmini yaparken, `/verify`
bir iddiayı seçilmiş kaynaklardan bulduğu kanıtlarla değerlendirir.

## Akış

```text
claim
  -> Tavily arama adaptörü (yalnız allow-list kaynakları)
  -> sayfa gövdesi ayıklama
  -> yerel embedding ile en fazla 20 aday pasajı seçme
  -> hazır BGE reranker ile adayları yeniden sıralama, ilk 5 pasajı alma
  -> DeepSeek'e claim + seçilmiş pasajları gönderme
  -> kaynaklı supported/refuted/insufficient_evidence yanıtı
```

Her aşama ayrı bir Python modülüdür. Yeni bir arama sağlayıcısı,
sayfa ayıklayıcı veya LLM eklemek için yalnız ilgili adaptör değiştirilir;
endpoint ve veri sözleşmeleri değişmez.

## Kurulum

1. `pip install -r requirements.txt`
2. `.env.example` dosyasını `.env` adıyla kopyalayın.
3. Yalnız `/verify` için `DEEPSEEK_API_KEY` değerini ekleyin. `/retrieve` bunu kullanmaz.
4. `TAVILY_API_KEY` değerini ekleyin.
5. Uygulamayı `python server.py` ile başlatın.

Örnek istek:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/verify `
  -ContentType 'application/json' `
  -Body '{"claim":"The World Health Organization declared a global emergency for X."}'
```

## Kaynak politikası

- `configs/verification_sources.json` proje içindeki tek kaynak otoritesidir.
- Arama motoru yanlışlıkla başka alan adı döndürse bile uygulama sonucu eler.
- Kaynağın kullanım koşulları ve `robots.txt` politikası uygulanmadan otomatik
  sayfa alma yapılmamalıdır. RSS veya resmî API varsa önceliklidir.
- Haber sayfası ayıklanamazsa o sonuç atlanır; model uydurma kanıtla
  çalıştırılmaz.

## Model politikası

- `sentence-transformers` modeli ilk kullanımda yerel makineye indirilir ve
  yalnız ilgili paragrafı seçer. Karar üretmez.
- DeepSeek model ağırlıkları yerelde indirilmez; API'ye sadece kısa, seçilmiş
  kanıt parçaları gönderilir.
- DeepSeek çıktısı JSON şemasına doğrulanır. Modelin gönderilmeyen bir kaynak
  numarasını kullanması hata olarak reddedilir.

## Arama sağlayıcısı

Varsayılan sağlayıcı Tavily'dir. Her istekte `include_domains` ile yalnız
`verification_sources.json` içindeki alan adları istenir; ayrıca uygulama
sonuçları ikinci kez aynı allow-list ile kontrol eder. Google gibi başka bir
sağlayıcıya geçmek gerekirse yalnız `src/verification/search.py` içindeki
adaptör değişir; geri kalan RAG akışı korunur.

## Sonraki adımlar

1. Dört Colab senaryosunun gerçek embedding çıktısını incelemek.
2. Kaynakların RSS/API seçeneklerini eklemek.
3. JavaScript ile yüklenen izinli kaynaklar için Playwright tabanlı ikinci bir
   ayıklayıcı eklemek.
4. Elle doğrulanmış İngilizce iddialarla küçük bir değerlendirme seti oluşturmak.

## Retrieval-only API ve teşhis

`POST /retrieve` aynı `claim` ve `max_sources` girdilerini alır; DeepSeek'e
gitmeden `evidence`, `fetch_report`, `status`, `retrieved_at` döndürür.
`max_sources` eski alan adıdır: seçilecek pasaj sayısının üst sınırıdır,
bağımsız yayıncı sayısı değildir. Birden fazla WHO sayfası bağımsız kanıt sayılmaz.

Durumlar: `evidence_found`, `no_search_results`, `no_usable_articles`,
`no_usable_passages`, `embedding_unavailable`, `reranker_unavailable`. Son iki durum çalışma hatasıdır;
iddianın yanlış veya kanıtsız olduğunu göstermez.

Başlık-only sayfalar elenir. Yayın tarihi trafilatura metadata çıkarımıdır;
olay tarihi değildir ve doğruluğu garanti edilmez. Bilinmeyen tarih null kalır.
Cümle bölme hafif bir kural tabanlı yaklaşımdır; kısaltmalar ve sıra dışı
noktalama için sınırlamaları vardır. Uzun bir cümle kelime sınırını aşabilir.
Yakın tekrarlar 5 kelimelik örtüşme ile elenir; tarih/sayı/olumsuzluk farkları
olan parçalar korunur. Her iki işlem de tüm dil durumlarını kapsamaz.

HTTPS allow-list yönlendirmelerde yeniden kontrol edilir, sayfa boyutu 2 MB
ile sınırlıdır. robots.txt izin vermiyorsa veya politika okunamıyorsa sayfa
atlanır; bu bir genel kullanım/lisans izni kontrolünün yerine geçmez.
Dinamik sayfalar için tarayıcı fallback'i henüz yoktur.

## Colab paketini yenileme

`python scripts/package_rag_colab.py` yalnız izinli kaynak dosyalarını paketler;
anahtarlar, .env, model ağırlıkları ve Python önbelleği pakete girmez.
Notebook ZIP içindeki dosyaların SHA256 bütünlüğünü kontrol eder.
Yeni koddan sonra paketi yeniden üretin ve Colab oturumunu yeniden başlatın.

Yerel test: `.venv/Scripts/python -m unittest tests.test_verification tests.test_retrieval_pipeline tests.test_reranker -v`
Testler API kredisi ve model indirme gerektirmez. Gerçek embedding testinin
yerine geçmezler. Windows DLL engeli nedeniyle embedding Colab'da denenmelidir.

## Hazır reranker ve karşılaştırma (v4)

`BAAI/bge-reranker-base`, iddia ve paragrafı birlikte okuyup ilgililik puanı
üreten hazır bir CrossEncoder modelidir. Yeniden eğitim yapılmaz. Ağırlıkları
ilk kullanımda çalışan ortama indirilir; Colab'da bilgisayara indirmek gerekmez.
Mevcut sentence-transformers bağımlılığı kullanılır. API üzerinden ücretli
model çağrısı yapılmaz; Tavily arama kotası kullanılmaya devam eder.

`src/verification/rerank.py` değiştirilebilir bir `rank(claim, candidates)`
arayüzü sunar. API ayarları `.env` üzerinden yönetilir:

| Ayar | Varsayılan | İşlev |
| --- | --- | --- |
| RAG_RERANKER_ENABLED | true | false ile embedding sıralamasına dönme |
| RAG_RERANKER_MODEL | BAAI/bge-reranker-base | Hazır CrossEncoder modeli |
| RAG_CANDIDATE_POOL_SIZE | 20 | Yeniden sıralanacak en fazla aday; 10–100 |

Colab karşılaştırması bu ayarlardan bağımsız olarak raporda belirtilen sabit
20 aday / 5 çıktı ve BGE modellerini kullanır. Önceki dört iddia aynen korunur.
Arama ve sayfa indirme her iddia için bir kez yapılır. Embedding'in ilk 5'i
ile aynı havuzun reranker sonrasındaki ilk 5'i tek rapora yazılır:

- `embedding_candidates`: embedding sırasındaki tüm adaylar.
- `embedding_only_evidence`: eski yöntemle seçilen ilk 5.
- `reranked_candidates`: tüm adayların yeni sırası ve ham reranker puanları.
- `reranked_evidence`: yeni ilk 5; `evidence` başarılı durumda bu listeyi taşır.
- `passage_id`: URL ve metinden türetilen sabit kimlik; sıra değişse de aynı kalır.
- `embedding_rank`: adayın embedding sırası; `source_id`: bulunduğu listedeki sırası.
- `comparison`: ilk 5'teki ortak paragraf sayısı ve tüm sıra değişimleri.

`relevance_score` eski embedding benzerliğidir, üzerine reranker puanı yazılmaz.
`reranker_score` negatif de olabilen ham ilgililik puanıdır. Bu iki puan
birbirleriyle doğrudan kıyaslanamaz, hiçbiri doğruluk olasılığı değildir.
`rerank_seconds` ilk senaryoda model indirme/yükleme süresini de içerir.

Reranker çalışamazsa `status=reranker_unavailable`,
`ranking_method=embedding_only` ve açıklayıcı uyarı döner. Eski liste inceleme
için korunur; `/verify` bu hatayı sessizce başarılı saymaz. Sonuç bulunmaması
ve modelin çalışmaması farklı durumlardır.

Notebook: `notebooks/RAG_Retrieval_Colab_Test.ipynb`. T4 GPU önerilir. Temiz
oturumda güncel ZIP yüklenir; çıktı `rag_reranker_comparison.json` olarak iner.
Kaynak dosya özetleri, paket sürümleri, cihaz ve model adları rapora eklenir.
Eski rapor korunmalıdır. Web zamanla değiştiği için yeni rapordaki iki yöntem
arasındaki karşılaştırma, farklı günlerde alınan raporların karşılaştırmasından
daha kontrollüdür. Model ağırlık sürümleri ve bağımlılıklar tam kilitli değildir;
bu paket bit düzeyinde aynı sonuç garantisi vermez.

Sınırlamalar: Reranker aramada bulunmayan veya ilk 20'ye girmeyen kanıtı
geri getiremez. İddia + paragraf girdisi 512 model tokenıyla sınırlıdır;
uzun girdiler kısaltılır. Tarih uyuşmazlıklarını veya çelişkileri kesin
ayırt ettiği varsayılmaz. Kanıtsız iddiaya da ilgili görünen paragraflar
sıralayabilir. Sıra değişmesi kalite artışını kanıtlamaz. Gerçek Colab
çıktısında doğru olay/tarih bağlamını ve iddiayı çürüten kanıtların korunmasını
inceleyeceğiz. Bu aşamada DeepSeek ve doğru/yanlış kararı çalıştırılmaz.

## Benzer açık kaynak projeler: inceleme notları

11 Aralık 2026 tarihinde README ve ilgili sıralama kodları incelendi;
bu projeler kurulup çalıştırılmadı, kodları kopyalanmadı.

- [HerO](https://github.com/ssu-humane/HerO): gerçek iddialar için kanıt
  bulma ve değerlendirme hattı. [reranking.py](https://github.com/ssu-humane/HerO/blob/main/reranking.py)
  adayları ikinci aşamada sıralayıp metin–URL eşleşmesini ayrı çıktıya kaydediyor.
  Buradaki sıralama embedding tabanlıdır, bizim eklediğimiz BGE CrossEncoder
  değildir. Yararlı fikir: aşamaları ayrı inceleyebilmek ve kaynak bağlantısını korumak.
- [HerO2](https://github.com/ssu-humane/HerO2): kanıt bulma, soru üretme,
  cevap düzenleme ve doğruluk değerlendirmesini ayrı aşamalara ayırıyor.
  Bizim modüler yapı için iyi bir referans; bu prototipe soru üretme veya
  büyük bir karar modeli eklemedik.
- [BGE model kartı](https://huggingface.co/BAAI/bge-reranker-base): seçtiğimiz
  modelin resmi CrossEncoder kullanım örneği. İngilizce desteği bulunuyor.

Öncelik, aynı adaylar üzerinde gerçek karşılaştırmayı tamamlamak. Sonraki
değişiklikler bu raporu temel almalı; birden çok aşama aynı anda değiştirilirse
hangi değişikliğin sonucu iyileştirdiği anlaşılamaz.
