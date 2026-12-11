"""Replay the 11 December mpox experiment offline. Run with the original JSON path."""
import json, sys, hashlib
from pathlib import Path
from fractions import Fraction
from html import escape as esc

raw = Path(sys.argv[1]).read_bytes()
digest = hashlib.sha256(raw).hexdigest()
if digest != '654ba9373f4ea81b7bbb748c64029b22f44aa89799aad72b833d6196b6d9c6b1':
    raise ValueError('Manual labels apply only to the reviewed snapshot.')
out = Path(__file__).resolve().parents[1] / 'artifacts/rrf_mpox'
out.mkdir(parents=True, exist_ok=True)
cases = json.loads(raw)['cases']
names = ['Doğru tarih', 'Yanlış tarih', 'Karşıt iddia', 'Kurgusal proje']
notes = [
'WHO’nun tarihi açıkça belirten ikinci metni 8 → 3 → 5 sırasını aldı. Hibrit ve reranker aynı beş paragrafı seçti. Reranker iki doğrudan metni de ilk üçe yerleştirdi.',
'WHO karar metni 1 → 3 → 1 oldu. Hibritte ilk iki aday eşit puanda. UKHSA metnindeki 14 Ağustos komite toplantısına bağlı. WHO metni kararın aynı gün alındığını da açıkça söylüyor. FactCheck.org’un 14 Ağustos ifadesi 5 → 10 → 7 oldu. WHO’nun diğer tam tarihli açıklaması 11 → 7 → 10 ile ilk beşe giremedi.',
'WHO’nun kısa açıklaması 3 → 1 → 2 oldu. İkinci WHO metni de üç yöntemde ilk üçte kaldı. Hibritin 4. sırasına çıkan komite metni kararın etkilerini anlatıyor. İlk üçteki metinler değişmedi.',
'Hiçbir aday Silver Lantern, 742 veya Moon ifadelerini içermiyor. İlk sıradaki hibrit metni aşı stoklarıyla, reranker metni gerçek bir dağıtım mekanizmasıyla ilgili. İkisi de kurgusal projenin onaylandığını veya reddedildiğini göstermiyor. Bu örnekte yeterli kanıt yok.']
labels = {
'd9d080':'WHO kararı ve tam tarih', '75301a':'Salgın ilanı ve tam tarih',
'9b6536':'Karar toplantıyla aynı gün', '5fa814':'Tarihli WHO karar açıklaması',
'84c737':'Karar açık, tarih toplantıya ait', '10446e':'İlan günü ve ayı var, yıl bağlamdan',
'5e3789':'Ağustos 2024 açık, gün yok', '9db26c':'Tarihli karara atıf, olay bağlama bağlı',
'bdc196':'Afrika CDC kararı ve vaka sayıları','a884e2':'WHO kararının gerekçesi, gün yok',
'323443':'2022 salgını ve 2023’te sona eren durum','18f692':'Vaka istatistikleri',
'665ac0':'Kararın etkileri, tarih yok','e52a27':'Geçici tavsiyeler',
'35c47a':'Önceki acil durum ve tavsiyeler','47e706':'Uluslararası yayılma riski',
'c1a313':'Laboratuvar ve finansman','651645':'Aşı stokları ve önceki ilanlar',
'b4a706':'Gerçek aşı dağıtım mekanizması','0c0dbe':'Ülkelerin doz taahhütleri'}
direct = {'d9d080','75301a','9b6536','5fa814'}
methods = ['Embedding', 'Reranker', 'Hibrit']
def fusion(row, k):
    return Fraction(1,k+row['E']) + Fraction(1,k+row['R'])
def combine(rows,k=60,tie='E'):
    return sorted(rows,key=lambda x:(-fusion(x,k),x[tie]))
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
records=[]
for i,c in enumerate(cases):
    a,b=c['embedding_candidates'],c['reranked_candidates']
    assert len(a)==len(b)==len({x['passage_id'] for x in b})==20
    assert a[:5]==c['embedding_only_evidence'] and b[:5]==c['reranked_evidence']
    rows=[]
    for j,x in enumerate(b,1):
        e=x['embedding_rank']
        assert x['source_id']==j and all(x[f]==a[e-1][f] for f in ('passage_id','url','text','relevance_score','published_at','embedding_rank'))
        key=x['passage_id'][:6]
        rows.append(dict(E=e,R=j,direct=i<3 and key in direct,comment=labels.get(key,'Diğer bağlam'),passage=x))
    assert sorted(x['E'] for x in rows)==list(range(1,21))
    for h,x in enumerate(combine(rows),1):
        x.update(H=h,rrf=float(fusion(x,60)))
    records.append(dict(case=c['case_id'],claim=c['claim'],rows=combine(rows)))
def ordered(r,m):
    return sorted(r['rows'],key=lambda x:x[m])
def hits(rows,n):
    return sum(x['direct'] for x in rows[:n])
def ranks(rows):
    return ' · '.join(str(x['E']) for x in rows[:5])
def metrics(lists):
    return [sum(hits(a,n) for a in lists) for n in (1,3,5,10,20)]
summary=[]
for name,m in zip(methods,'ERH'):
    lists=[ordered(r,m) for r in records[:3]]
    summary.append([name,*metrics(lists)])
sensitivity=[]
for k in (10,60,100):
    for tie in 'ER':
        lists=[combine(r['rows'],k,tie) for r in records]
        sensitivity.append([k,tie,*[ranks(a) for a in lists],metrics(lists[:3])[2]])
print(summary,sensitivity)
for r in records:
    print(r['case'],[(x['E'],x['R'],x['H']) for x in r['rows'] if x['direct']])
(out/'results.json').write_text(json.dumps(dict(input_sha256=digest,k=60,tie='E',cases=records),ensure_ascii=False,indent=2),encoding='utf8')
html="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mpox • Üç sıralama yöntemi</title>
<style>body{margin:auto;max-width:1080px;padding:4vw;font:16px/1.55 system-ui;color:#19354a;background:#fafbf9}h1,h2{line-height:1.15;color:#10344b}h1{font-size:clamp(32px,5vw,52px)}h2{margin-top:2em}p{max-width:85ch}table{width:100%;border-collapse:collapse;font-size:14px;display:block;overflow:auto}td,th{padding:9px 13px;border-bottom:1px solid #d6dfdf;text-align:left}th{background:#14384a;color:white;white-space:nowrap}td{vertical-align:top}summary,a,b{color:#006958}summary{cursor:pointer}details p{max-width:70ch}small{color:#526878}blockquote{margin:1em 0;padding:1em;background:#e4f2ef;border-left:4px solid #087968}code{overflow-wrap:anywhere}@media print{details{break-inside:avoid}}</style>
<small>11 ARALIK 2026　 /　 RAG DENEYİ　 /　 04 İDDİA</small>
<h1>Hangi sıralama kanıtı öne çıkardı?</h1>
<blockquote><b>İlk üçte reranker önde. İlk beşte hibrit ile reranker eşit.</b> Hibrit, yanlış tarih örneğindeki kaybı tamamen gideremedi. Üç gerçek olay iddiası aynı kararı konu aldığı için sonuçlar başka haberlere genellenemez.</blockquote>
<p>Embedding paragrafları anlam benzerliğine göre sıralıyor. Reranker iddiayı her paragrafla birlikte değerlendiriyor. Hibrit (RRF) iki listedeki sıraları eşit ağırlıkla birleştiriyor. Her iddianın 20 adayı sabit. Yeni arama veya model çağrısı yapılmadı.</p>
<h2>Doğrudan tarih kanıtı sayısı</h2>
<p>Elle uyguladığım dar ölçüt, paragrafın mpox acil durum kararını 14 Ağustos 2024’e açıkça bağlaması. Tarihli WHO açıklaması ve aynı gün karar alındığını söyleyen metin dahil. Yalnız toplantı tarihi, yalnız ay veya yılı eksik gün bilgisi bu ölçüte girmiyor. Bu metinler yine de yararlı olabilir. Özellikle Ağustos 2024 ifadesi Temmuz iddiasını sorgulamak için yeterlidir.</p>
<p>İlk üç senaryonun toplamı gösteriliyor. Aynı metin farklı iddialarda tekrar sayılabilir. Bu sayılar bağımsız kaynak sayısını veya karar doğruluğunu ölçmüyor. Kurgusal proje bu tabloya dahil edilmedi.</p>"""
html+=table(['Yöntem','İlk 1','İlk 3','İlk 5','İlk 10','Havuzda'],summary)
html+='<h2>İlk beşe hangi paragraflar girdi?</h2><p>Her sayı o iddianın başlangıçtaki embedding sırasıdır. Örneğin 8’in üçüncü konumda görünmesi, başlangıçta sekizinci olan paragrafın üçüncülüğe yükseldiğini gösterir.</p>'
html+=table(['İddia',*methods],[[names[i],*[ranks(ordered(r,m)) for m in 'ERH']] for i,r in enumerate(records)])
html+='<h2>Eşitlik ve ayar deneyi</h2><p>Hibrit puan = 1/(k + E) + 1/(k + R). E embedding sırası, R reranker sırası. Ana deneyde k = 60. Puan eşitse E’de önde olanı seçtim. Yanlış tarih için (1, 3) ve (3, 1) aynı toplamı veriyor. Eşitliği R ile çözmek ilk sırayı değiştiriyor. Aşağıdaki son sütun ilk üç iddiadaki tam tarihli karar metinlerinin ilk beşteki toplamıdır.</p>'
html+=table(['k','Öncelik',*names,'Toplam'],sensitivity)
html+='<p>İlk beşin tamamını değiştirmek yerine bir sonraki deneyde iki ilk beş listesinin birleşimini değerlendirmek mantıklı. Bu, yanlış tarih örneğinde kaybolan FactCheck.org metnini korur. Her iki listede de ilk beşe giremeyen WHO metni için aday sınırını ayrıca genişletmek gerekir.</p>'
for i,r in enumerate(records):
    html+=f'<h2>{i+1}. {names[i]}</h2><blockquote lang="en">{esc(r["claim"])}</blockquote><p>{notes[i]}</p>'
    html+='<p>Hibrit sırasına göre 20 aday. E ve R ilk iki yöntemdeki sıralardır. Tam paragrafı ve kaynak bağlantısını görmek için açıklamayı açın. ◆ tam tarihli karar metnini gösterir.</p>'
    lines=[]
    for x in r['rows']:
        e=x['passage']
        info=f'<details><summary>{esc(x["comment"])}</summary><p lang="en">{esc(e["text"])}</p><a href="{esc(e["url"])}">{esc(e["title"])}</a></details>'
        lines.append([x['H'],x['E'],x['R'],format(x['rrf'],'.7f'),esc(e['source_name']),('◆ ' if x['direct'] else '')+info])
    html+=table(['Hibrit','E','R','RRF','Kaynak','Paragraf ve bağlantı'],lines)
html+=f'<h2>Deney kaydı</h2><p>BAAI/bge-small-en-v1.5 ve BAAI/bge-reranker-base. Kaynak dosya rag_reranker_comparison.json. SHA-256 <code>{digest}</code>. Her iki listenin kimlik, metin, adres ve yayın tarihi eşleşmeleri doğrulandı. Değerlendirme tek inceleyicinin deney sonrası etiketlerine dayanıyor. Bağımsız bir referans kümesi kullanılmadı.</p></html>'
(out/'rapor.html').write_text(html,encoding='utf8')
