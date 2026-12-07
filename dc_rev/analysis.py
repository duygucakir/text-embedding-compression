from __future__ import annotations
import csv,json,math
from pathlib import Path
import numpy as np
from .common import ROOT,read_json,write_json,atomic_npz,emit,pause_checkpoint

def bootstrap_pair(base,comp,reps,seed):
    rng=np.random.default_rng(seed);base=np.asarray(base);comp=np.asarray(comp);n=len(base);delta=[];ratio=[]
    for start in range(0,reps,128):
        pause_checkpoint();idx=rng.integers(0,n,(min(128,reps-start),n));b=base[idx].mean(1);a=comp[idx].mean(1)
        delta.extend((a-b).tolist());ratio.extend(np.divide(a,b,out=np.full(len(a),np.nan),where=b>0).tolist())
    good=np.asarray(ratio);good=good[np.isfinite(good)]
    return dict(delta_mean=float((comp-base).mean()),delta_ci95=[float(x) for x in np.percentile(delta,[2.5,97.5])],retention=float(comp.mean()/base.mean()) if base.mean()>0 else None,retention_ci95=[float(x) for x in np.percentile(good,[2.5,97.5])] if len(good) else None,query_win_fraction=float(np.mean(comp>base)),query_tie_fraction=float(np.mean(comp==base)))

def holm(pvalues):
    if not pvalues:return []
    order=np.argsort(pvalues);out=np.empty(len(order));last=0
    for rank,i in enumerate(order):last=max(last,min(1.,pvalues[i]*(len(order)-rank)));out[i]=last
    return out.tolist()

def export_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));temp=path.with_suffix('.partial')
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    temp.replace(path)

def analyse(c,progress):
    from scipy.stats import wilcoxon
    out=ROOT/'reports';out.mkdir(exist_ok=True);rows=[];tests=[];legacy={'svd':[],'trunc':[],'quant':[]};records=[]
    for path in sorted((ROOT/'results').glob('*/result.json')):
        r=read_json(path)
        if 'metrics' not in r:continue
        records.append(r);rows.append(dict(task_id=r['task_id'],model=r['model'],dataset=r['dataset'],protocols=';'.join(r['labels']),method=r['variant']['method'],parameters=json.dumps(r['variant'],sort_keys=True),experiment=r['experiment'],source_dataset=r.get('source_dataset'),drift_mode=r.get('drift_mode'),drift_donor=r.get('drift_donor'),drift_fraction=r.get('drift_fraction_of_donor'),D=r['D'],bytes_per_vector=r['bytes_per_vector'],index_bytes=r['index_bytes'],auxiliary_transform_bytes=r['auxiliary_transform_bytes'],**r['metrics']))
        ndcg=r['metrics'].get('legacy_ndcg@10');v=r['variant']
        if ndcg is not None:
            common=dict(dataset=r['dataset'],model=r['model'],ndcg10=ndcg,D=next(x['D'] for x in c['models'] if x['id']==r['model']),d=r['D'],quality_threads=r['quality_threads'],legacy_full_query_timing_enabled=c['timing']['legacy_full_query_timing'])
            if v['method'] in ('float32','pca'):
                svd_common=dict(common,ndcg10=r['metrics'].get('legacy_numpy_ndcg@10',ndcg))
                legacy['svd'].append(dict(**svd_common,method='baseline' if v['method']=='float32' else 'pca',var=v.get('variance','baseline'),fit_s=(read_json(ROOT/'cache/pca'/f"{r['doc_key']}.json")['fit_s'] if v['method']=='pca' else 0.),fit_measurement_shared_doc_key=(r['doc_key'] if v['method']=='pca' else ''),search_s=r.get('legacy_numpy_search_s',r['quality_search_s']),proj_s=r.get('query_projection_s',0.),compression_ratio=1-r['D']/common['D']))
            if v['method'] in ('float32','trunc') and not v.get('normalize'):
                legacy['trunc'].append(dict(**dict(common,ndcg10=r['metrics'].get('legacy_numpy_ndcg@10',ndcg)),method='baseline' if v['method']=='float32' else 'trunc',search_s=r.get('legacy_numpy_search_s',r['quality_search_s']),proj_s=0.,compression_ratio=1-r['D']/common['D']))
                if v['method']=='float32':legacy['trunc'].append(dict(legacy['trunc'][-1],method='trunc',measurement_alias='full_dimension_truncation_equals_baseline'))
            if v['method'] in ('float32','int8','binary'):
                legacy['quant'].append(dict(**common,method={'float32':'float32_exact','int8':'int8_asym','binary':'binary_sym'}[v['method']],bytes_per_vec=r['bytes_per_vector'],actual_index_bytes=r['index_bytes'],**r.get('legacy_timing',{})))
    for i,r in enumerate(records):
        ref=r.get('baseline_id')
        if not ref:continue
        emit(progress,stage='paired query statistics',completed=i,total=len(records))
        with np.load(ROOT/'results'/ref/'query_metrics.npz') as f:base={k:f[k] for k in ['ndcg@10','recall@100','recall@1000']}
        with np.load(ROOT/'results'/r['task_id']/'query_metrics.npz') as f:
          for metric,b in base.items():
            a=f[metric];diff=a-b
            p=float(wilcoxon(diff,zero_method='wilcox',alternative='two-sided').pvalue) if np.any(diff) else 1.
            test=dict(task_id=r['task_id'],model=r['model'],dataset=r['dataset'],method=r['variant']['method'],parameters=r['variant'],protocols=r['labels'],experiment=r['experiment'],source_dataset=r.get('source_dataset'),drift_mode=r.get('drift_mode'),metric=metric,n_queries=len(a),wilcoxon_p=p,**bootstrap_pair(b,a,c['statistics']['bootstrap_replicates'],c['seed']))
            if test['retention_ci95']:test['noninferior_at_prespecified_margin']=test['retention_ci95'][0]>=1-c['statistics']['noninferiority_relative_margin']
            tests.append(test)
    adjusted=holm([x['wilcoxon_p'] for x in tests])
    for test,p in zip(tests,adjusted):test['holm_adjusted_p']=p
    write_json(out/'paired_query_tests.json',tests);export_csv(out/'all_quality_results.csv',rows)
    timing_rows=[]
    for path in sorted((ROOT/'results').glob('*/result.json')):
        r=read_json(path)
        if 'timing' not in r:continue
        t=r['timing'];timing_rows.append(dict(task_id=r['task_id'],model=r['model'],dataset=r['dataset'],method=r['variant']['method'],parameters=json.dumps(r['variant'],sort_keys=True),shared_index_key=r.get('shared_index_key'),build_s=r['build_s'],index_load_s=r.get('index_load_s'),index_build_performed_this_task=r['index_build_performed_this_task'],index_bytes=r['index_bytes'],**{k:v for k,v in t.items() if not isinstance(v,(dict,list))},batch_latency_ms_p95=t['batch_latency_ms']['p95'],batch_latency_ms_p99=t['batch_latency_ms']['p99']))
    export_csv(out/'timing_results.csv',timing_rows)
    for name,items in legacy.items():export_csv(out/f'legacy_{name}_results.csv',items)
    # Paired model/dataset and family summaries; never pool all queries across datasets as independent.
    groups={}
    for t in tests:
        for protocol in t['protocols']:
            key=(t['metric'],t['method'],json.dumps(t['parameters'],sort_keys=True),t['experiment'],protocol,t.get('source_dataset'),t.get('drift_mode'))
            groups.setdefault(key,[]).append(t)
    summary=[]
    for (metric,method,parameters,experiment,protocol,source,drift_mode),items in groups.items():
        valid=[x for x in items if x['retention'] is not None];values=[x['retention'] for x in valid]
        ci=crossed_cell_bootstrap(valid,c['statistics']['bootstrap_replicates'],c['seed']) if valid else None
        summary.append(dict(metric=metric,method=method,parameters=parameters,experiment=experiment,protocol=protocol,source_dataset=source,drift_mode=drift_mode,n_cells=len(items),retention_mean=float(np.mean(values)) if values else None,retention_median=float(np.median(values)) if values else None,retention_min=float(min(values)) if values else None,crossed_model_dataset_ci95=json.dumps(ci)))
    export_csv(out/'method_summary.csv',summary);export_geometry(records,out);make_plots(rows,out,c)
    write_json(out/'analysis.json',dict(quality_runs=len(rows),paired_query_comparisons=len(tests),bootstrap_replicates=c['statistics']['bootstrap_replicates'],multiple_testing='Holm across all saved metric comparisons',noninferiority_margin=c['statistics']['noninferiority_relative_margin'],ndcg_definition='linear gain rel / log2(rank+1), normalized by ideal DCG; trec_eval ndcg_cut',query_resampling='paired within each dataset; not IID pooled model-dataset observations',warning='Raw and recommended outputs are stratified in all_quality_results. Read separate source/target and drift metadata before aggregation.'))
    artifacts=[out/'analysis.json',out/'all_quality_results.csv',out/'paired_query_tests.json',out/'method_summary.csv']
    if timing_rows:artifacts.append(out/'timing_results.csv')
    return artifacts

def make_plots(rows,out,c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    df=pd.DataFrame(rows)
    if df.empty:return
    dims={m['id']:m['D'] for m in c['models']};families={m['id']:m['family'] for m in c['models']}
    original=[d['id'] for d in c['datasets'] if d['original']]
    frame=df[(df.experiment=='within_corpus')&df.dataset.isin(original)].copy()
    data=frame[frame.protocols.str.contains('recommended')].copy()
    bases=data[data.method=='float32'].set_index(['model','dataset'])['ndcg@10'].to_dict()
    data['retention']=[row['ndcg@10']/bases[(row['model'],row['dataset'])] if bases.get((row['model'],row['dataset']),0)>0 else np.nan for _,row in data.iterrows()]
    data['native_D']=data.model.map(dims);data['dimension_fraction']=data.D/data.native_D
    # Figure 1 replacement: one labelled row per model, explicit protocol symbols, external legend.
    native=sorted(set(dims.values()));fig,axes=plt.subplots(1,len(native),figsize=(5.0*len(native),5),squeeze=False)
    for ax,D in zip(axes[0],native):
        models=[m['id'] for m in c['models'] if m['D']==D]
        for label,marker,color in [('raw','o','#c77b30'),('recommended','s','#287f6b')]:
            z=frame[(frame.method=='float32')&frame.protocols.str.contains(label)].groupby('model')['ndcg@10'].mean()
            ax.scatter([z.get(m,np.nan) for m in models],range(len(models)),marker=marker,color=color,label=label)
        ax.set_yticks(range(len(models)),[m.split('/')[-1]+(' [prefix]' if families[m]!='plain' else '') for m in models],fontsize=8)
        ax.invert_yaxis();ax.set_title(f'Native dimension {D}');ax.set_xlabel('Mean NDCG@10');ax.grid(axis='x',alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2);fig.suptitle('Raw and recommended encoding protocols');fig.tight_layout(rect=(0,.09,1,.93));fig.savefig(out/'fig_baseline_protocols.png',dpi=200);plt.close(fig)
    # Figure 3 replacement: distinct markers for all variance budgets, both truncation controls.
    fig,axes=plt.subplots(1,len(native),figsize=(5*len(native),4.6),squeeze=False)
    pca=data[data.method=='pca']
    for ax,D in zip(axes[0],native):
        for variance,marker in [(.9,'o'),(.95,'s'),(.99,'^')]:
            z=pca[(pca.native_D==D)&pca.parameters.map(lambda x:json.loads(x).get('variance')==variance)]
            if not z.empty:ax.scatter(z.dimension_fraction.mean(),z.retention.mean(),marker=marker,s=70,label=f'PCA {variance:.0%} variance')
        for norm,color,name in [(False,'#cc7733','Truncation without renormalization'),(True,'#487c99','Truncation with renormalization')]:
            z=data[(data.method=='trunc')&(data.native_D==D)&data.parameters.map(lambda x:json.loads(x).get('normalize')==norm and 'd' in json.loads(x))]
            if not z.empty:
                g=z.groupby('dimension_fraction').retention.mean();ax.plot(g.index,g.values,color=color,marker='.',label=name)
        ax.axhline(1,color='gray',ls=':',lw=1);ax.set_title(f'Native dimension {D}');ax.set_xlabel('Fraction of dimensions retained');ax.set_ylabel('NDCG@10 retention');ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8);fig.tight_layout(rect=(0,.15,1,1));fig.savefig(out/'fig_truncation_pca.png',dpi=200);plt.close(fig)
    # Figure 5 replacement: strict Pareto definition, including the float32 quality endpoint.
    markers={'float32':'o','int8':'D','binary':'v','pca':'^','trunc':'s','pq':'P','opq':'X','pca_int8':'h','pca_binary':'*'}
    points=data[data.method.isin(markers)].groupby(['model','method','parameters'],as_index=False).agg(bytes=('bytes_per_vector','mean'),quality=('ndcg@10','mean'),n_datasets=('dataset','nunique'))
    points=points[points.n_datasets==len(original)]
    frontier=[];best=-np.inf
    for _,row in points.sort_values(['bytes','quality'],ascending=[True,False]).iterrows():
        if row.quality>best:frontier.append(row.to_dict());best=row.quality
    export_csv(out/'pareto_points.csv',points.to_dict('records'));export_csv(out/'pareto_frontier.csv',frontier)
    fig,ax=plt.subplots(figsize=(11,6))
    for method,marker in markers.items():
        z=points[points.method==method];ax.scatter(z.bytes,z.quality,marker=marker,label=method,alpha=.6)
    if frontier:
        f=pd.DataFrame(frontier);ax.step(f.bytes,f.quality,where='post',color='#333333',ls='--',lw=1,label='Strict Pareto frontier')
        selected=sorted(set([0,len(f)-1,*np.linspace(0,len(f)-1,min(4,len(f)),dtype=int)]))
        for i in selected:
            row=f.iloc[i];ax.annotate(row['model'].split('/')[-1]+' / '+row['method'],(row.bytes,row.quality),xytext=(8,9+(i%2)*14),textcoords='offset points',fontsize=7)
    ax.set_xscale('log');ax.set_xlabel('Mean serialized index bytes per vector');ax.set_ylabel('Mean NDCG@10 on original corpora');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8);fig.tight_layout();fig.savefig(out/'fig_pareto.png',dpi=200);plt.close(fig)
    (out/'figure_captions.txt').write_text('Figure 1: Each row identifies a model. Raw uses no retrieval prefix; recommended uses the pinned model protocol. [prefix] marks the six prefix-dependent models. Coincident markers indicate identical inputs.\nFigure 3: PCA markers identify 90%, 95%, and 99% explained-variance budgets. Two truncation curves distinguish document renormalization. Recommended encoding, original corpora only.\nFigure 5: Each point is a model and compression configuration averaged over the same original corpora. Annotated points are selected operating points, not all endpoints. The strict frontier retains any highest-quality float32 endpoint; no tolerance-based dominance is assumed. Auxiliary transform overhead is reported separately in the CSV.\n')


def crossed_cell_bootstrap(items,reps,seed):
    """Sensitivity interval preserving crossed model/dataset membership, not IID cells."""
    models=sorted({x['model'] for x in items});datasets=sorted({x['dataset'] for x in items});mi={x:i for i,x in enumerate(models)};di={x:i for i,x in enumerate(datasets)}
    rows=np.array([mi[x['model']] for x in items]);cols=np.array([di[x['dataset']] for x in items]);values=np.array([x['retention'] for x in items]);rng=np.random.default_rng(seed);draws=[]
    for start in range(0,reps,256):
        pause_checkpoint();n=min(256,reps-start);mw=rng.multinomial(len(models),np.ones(len(models))/len(models),size=n);dw=rng.multinomial(len(datasets),np.ones(len(datasets))/len(datasets),size=n);w=mw[:,rows]*dw[:,cols];den=w.sum(1);valid=den>0;draws.extend(((w[valid]@values)/den[valid]).tolist())
    return [float(x) for x in np.percentile(draws,[2.5,97.5])] if draws else None


def export_geometry(records,out):
    rows=[]
    for r in records:
        g=r.get('document_geometry')
        if not g:continue
        row=dict(task_id=r['task_id'],model=r['model'],dataset=r['dataset'],protocols=';'.join(r['labels']),method=r['variant']['method'],experiment=r['experiment'],**g)
        if r.get('baseline_id'):
            base=read_json(ROOT/'results'/r['baseline_id']/'result.json')['metrics']['ndcg@10'];row['retention']=r['metrics']['ndcg@10']/base if base>0 else None
        rows.append(row)
    export_csv(out/'geometry_by_configuration.csv',rows)
