"""작은 독립 질의·gold로 검색 지표를 측정; 실 코퍼스 전체 성능으로 일반화하지 않는다."""
import sys, pathlib, json, time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from search import Searcher
DOCS=['rocket launch space orbit', 'astronaut space station orbit',
      'bread baking flour recipe', 'cake baking kitchen recipe',
      'football team league match', 'basketball team court match',
      'graphics card memory rendering', 'computer graphics GPU rendering']
GOLD=[('rocket space',{0,1}),('baking recipe',{2,3}),('team match',{4,5}),('graphics rendering',{6,7})]
rows=[]
for norm in ['l2',None]:
 s=Searcher(DOCS,norm=norm)
 for q,relevant in GOLD:
  start=time.perf_counter(); hits=s.hits(q,5); ms=(time.perf_counter()-start)*1000
  ranks=[i+1 for i,h in enumerate(hits) if h.doc_id in relevant]
  dcg=sum(1/np.log2(r+1) for r in ranks)
  ideal=sum(1/np.log2(r+1) for r in range(1,min(5,len(relevant))+1))
  rows.append(dict(norm=norm,query=q,gold=sorted(relevant),top5=[h.doc_id for h in hits],
                   recall_at_5=len(ranks)/len(relevant),mrr=1/min(ranks) if ranks else 0,
                   ndcg_at_5=float(dcg/ideal),latency_ms=ms))
out={'scope':'8-document curated unit benchmark; not production corpus relevance', 'rows':rows}
(ROOT/'reports/retrieval-quality.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False,indent=2))
