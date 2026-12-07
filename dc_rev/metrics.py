from __future__ import annotations
import numpy as np

CUTS=(1,3,5,10,20,50,100,1000)

def per_query_metrics(ranking,qrels):
    """trec_eval linear-gain NDCG; no query-wise retention division."""
    ranking=np.asarray(ranking);out={};n,k=ranking.shape
    for cut in CUTS:
        if cut>k:continue
        disc=1/np.log2(np.arange(2,cut+2));ndcg=[];recall=[];precision=[];mrr=[];ap=[];hole=[]
        for row,rels in zip(ranking,qrels):
            gain=np.array([max(0,rels.get(int(doc),0)) if doc>=0 else 0 for doc in row[:cut]],dtype=float)
            hits=gain>0;ideal=np.array(sorted((v for v in rels.values() if v>0),reverse=True)[:cut],dtype=float)
            ideal_dcg=float(ideal@disc[:len(ideal)])
            ndcg.append(float(gain@disc)/ideal_dcg if ideal_dcg else 0.)
            nr=sum(v>0 for v in rels.values());nh=int(hits.sum());recall.append(nh/nr if nr else 0.);precision.append(nh/cut)
            locations=np.flatnonzero(hits);mrr.append(1/(int(locations[0])+1) if len(locations) else 0.)
            ap.append(float(((np.cumsum(hits)/(np.arange(cut)+1))*hits).sum())/nr if nr else 0.)
            hole.append(sum(int(doc)>=0 and int(doc) not in rels for doc in row[:cut])/cut)
        for name,values in [('ndcg',ndcg),('recall',recall),('precision',precision),('mrr',mrr),('map',ap),('unjudged',hole)]:out[f'{name}@{cut}']=np.asarray(values,dtype=np.float64)
    return out

def overlap(ranking,reference):
    out={}
    for k in [10,100,1000]:
        if ranking.shape[1]<k or reference.shape[1]<k:continue
        out[f'exact_overlap@{k}']=np.array([len(set(a[:k][a[:k]>=0])&set(b[:k][b[:k]>=0]))/max(1,len(set(b[:k][b[:k]>=0]))) for a,b in zip(ranking,reference)],dtype=np.float64)
    return out

def remove_self(indices,scores,self_indices,k):
    ids=np.full((len(indices),k),-1,dtype=np.int32);values=np.full((len(indices),k),-np.inf,dtype=np.float32)
    for i,(row,s,own) in enumerate(zip(indices,scores,self_indices)):
        valid=(row>=0)&(row!=own);r=row[valid];v=s[valid]
        # Stable, declared tie order among retrieved candidates. Boundary tie selection is FAISS backend-specific.
        order=np.lexsort((r,-v))[:k];r=r[order];v=v[order];ids[i,:len(r)]=r;values[i,:len(v)]=v
    return ids,values

def legacy_ndcg(indices,scores,qrows,qrels,doc_ids):
    # Original BEIR flow: retrieve exactly 10, then remove self (no refill).
    out=[]
    for row,values,q,rel in zip(indices,scores,qrows,qrels):
        items=[(float(s),doc_ids[int(j)],int(j)) for j,s in zip(row,values) if j>=0 and int(j)!=q['self_doc']]
        items.sort(reverse=True) # trec_eval ties use document IDs, descending.
        rank=np.full((1,10),-1,dtype=np.int32)
        for j,(_,_,idx) in enumerate(items[:10]):rank[0,j]=idx
        out.append(per_query_metrics(rank,[rel])['ndcg@10'][0])
    return np.asarray(out)
