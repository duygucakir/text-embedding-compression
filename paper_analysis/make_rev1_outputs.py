"""Regenerates every table, figure and quoted number of the revised manuscript
from the rev1 experiment reports (RAG/DiscoverComputing_rev1/reports).

Usage:  python make_rev1_outputs.py <reports_dir> <paper_dir>
Writes: <paper_dir>/images/rev1_*.png, <paper_dir>/tables/rev1_*.tex,
        <paper_dir>/tables/rev1_numbers.json
"""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R, P = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
IMG, TAB = P + 'images/', P + 'tables/'
os.makedirs(IMG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
SEED, REPS = 20261030, 10000

ORIG = ['nfcorpus', 'scifact', 'arguana', 'scidocs', 'fiqa', 'trec-covid', 'quora', 'vihealthqa']
NEW = ['miracl-sw', 'miracl-id', 'cqadupstack-android']
MODELS = ['mixedbread-ai/mxbai-embed-xsmall-v1', 'sentence-transformers/all-MiniLM-L6-v2', 'intfloat/e5-small-v2',
          'BAAI/bge-small-en-v1.5', 'intfloat/e5-base-v2', 'BAAI/bge-base-en-v1.5',
          'sentence-transformers/all-mpnet-base-v2', 'Snowflake/snowflake-arctic-embed-m-v1.5', 'intfloat/e5-large-v2',
          'BAAI/bge-large-en-v1.5', 'mixedbread-ai/mxbai-embed-large-v1', 'Snowflake/snowflake-arctic-embed-l']
SHORT = {m: m.split('/')[1].replace('snowflake-', '') for m in MODELS}
SM = [SHORT[m] for m in MODELS]
FAMILY = {'mxbai-embed-xsmall-v1': 'mxbai', 'all-MiniLM-L6-v2': 'SBERT', 'e5-small-v2': 'E5', 'bge-small-en-v1.5': 'BGE',
          'e5-base-v2': 'E5', 'bge-base-en-v1.5': 'BGE', 'all-mpnet-base-v2': 'SBERT', 'arctic-embed-m-v1.5': 'Arctic',
          'e5-large-v2': 'E5', 'bge-large-en-v1.5': 'BGE', 'mxbai-embed-large-v1': 'mxbai', 'arctic-embed-l': 'Arctic'}
PREFIX = {s: ('qp' if FAMILY[s] == 'E5' else 'q' if s in ('arctic-embed-m-v1.5', 'arctic-embed-l', 'mxbai-embed-large-v1') else '')
          for s in SM}
PD6 = ['e5-small-v2', 'e5-base-v2', 'e5-large-v2', 'mxbai-embed-large-v1', 'arctic-embed-m-v1.5', 'arctic-embed-l']
MET = ['ndcg@10', 'recall@100']
RN, RR = 'ret_ndcg@10', 'ret_recall@100'
NUM = {}

# validated categorical palette (colour is always paired with a marker shape)
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', magenta='#e87ba4', green='#008300',
         violet='#6250d6', grey='#8a8985', ink='#0b0b0b', sub='#52514e', grid='#e4e3df')
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': C['sub'], 'axes.labelcolor': C['ink'],
                     'xtick.color': C['sub'], 'ytick.color': C['sub'], 'text.color': C['ink'], 'grid.color': C['grid'],
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'savefig.dpi': 300, 'figure.dpi': 120,
                     'font.family': 'DejaVu Sans', 'legend.frameon': False})

def save(fig, name):
    fig.savefig(IMG + name, bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- data
q = pd.read_csv(R + 'all_quality_results.csv')
q['short'] = q.model.map(SHORT)
q['raw'] = q.protocols.str.contains('raw'); q['rec'] = q.protocols.str.contains('recommended')
pp = q.parameters.apply(json.loads)
for k in ['variance', 'd', 'normalize', 'match_variance', 'seed', 'M', 'efSearch', 'm']:
    q[k] = pp.apply(lambda x: x.get(k))
q['dcomp'] = q.D
q['D'] = q.model.map(q[q.method == 'float32'].groupby('model').D.max())

def with_ret(proto):
    b = q[(q.method == 'float32') & (q.experiment == 'within_corpus') & q[proto]][['model', 'dataset'] + MET]
    b = b.rename(columns={m: 'base_' + m for m in MET})
    x = q[q[proto]].merge(b, on=['model', 'dataset'], how='left')
    for m in MET: x['ret_' + m] = x[m] / x['base_' + m]
    return x

xr = with_ret('rec'); W = xr[xr.experiment == 'within_corpus']; WO = W[W.dataset.isin(ORIG)]; WN = W[W.dataset.isin(NEW)]
xw = with_ret('raw'); RO = xw[(xw.experiment == 'within_corpus') & xw.dataset.isin(ORIG)]

def crossed_ci(df, col):
    """95% interval that resamples models and datasets jointly (crossed design)."""
    models = sorted(df.model.unique()); dsets = sorted(df.dataset.unique())
    r = df.model.map({m: i for i, m in enumerate(models)}).values; c = df.dataset.map({d: i for i, d in enumerate(dsets)}).values
    v = df[col].values; rng = np.random.default_rng(SEED); draws = []
    for s in range(0, REPS, 256):
        n = min(256, REPS - s)
        mw = rng.multinomial(len(models), np.ones(len(models)) / len(models), size=n)
        dw = rng.multinomial(len(dsets), np.ones(len(dsets)) / len(dsets), size=n)
        w = mw[:, r] * dw[:, c]; den = w.sum(1); ok = den > 0; draws.extend(((w[ok] @ v) / den[ok]).tolist())
    return [float(a) for a in np.percentile(draws, [2.5, 97.5])]

def pm(mean, sd, nd=3): return f'{mean:.{nd}f} $\\pm$ {sd:.{nd}f}'
def bf(x, on=True): return '\\textbf{' + x + '}' if on else x
def wtab(name, lines): open(TAB + name, 'w').write('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table: baseline
base = WO[WO.method == 'float32']
bn = base.pivot(index='short', columns='dataset', values='ndcg@10').reindex(SM)[ORIG]
br = base.pivot(index='short', columns='dataset', values='recall@100').reindex(SM)[ORIG]
Dn = base.drop_duplicates('short').set_index('short').D.reindex(SM)
mean_n, mean_r = bn.mean(axis=1), br.mean(axis=1)
lines = []
for i, s in enumerate(SM):
    if i in (4, 8): lines.append('\\midrule')
    mark = {'qp': '$^{\\ddagger}$', 'q': '$^{\\dagger}$', '': ''}[PREFIX[s]]
    grp = [t for t in SM if Dn[t] == Dn[s]]
    lines.append(f'{s}{mark} & {Dn[s]} & ' + ' & '.join(f'{v:.3f}' for v in bn.loc[s]) + f' & {bf(f"{mean_n[s]:.3f}", mean_n[s] == mean_n[grp].max())} & {bf(f"{mean_r[s]:.3f}", mean_r[s] == mean_r[grp].max())} \\\\')
wtab('rev1_baseline.tex', lines)
gm = pd.DataFrame({'n': mean_n, 'r': mean_r, 'D': Dn}).groupby('D').agg(['mean', 'min', 'max'])
NUM['baseline_group'] = {int(D): {'ndcg_mean': gm.loc[D, ('n', 'mean')], 'ndcg_min': gm.loc[D, ('n', 'min')], 'ndcg_max': gm.loc[D, ('n', 'max')],
                                  'rec_mean': gm.loc[D, ('r', 'mean')], 'rec_min': gm.loc[D, ('r', 'min')], 'rec_max': gm.loc[D, ('r', 'max')]} for D in gm.index}
NUM['baseline_model_ndcg'] = mean_n.round(4).to_dict(); NUM['baseline_model_rec'] = mean_r.round(4).to_dict()

# ---------------------------------------------------------------- Table: PCA
pca = WO[WO.method == 'pca'].assign(frac=lambda d: d.dcomp / d.D)
g = pca.groupby(['D', 'variance']).agg(f=('frac', 'mean'), fs=('frac', 'std'), d=('dcomp', 'mean'), n=(RN, 'mean'), ns=(RN, 'std'), r=(RR, 'mean'), rs=(RR, 'std'))
lines = []
for D in (384, 768, 1024):
    if D != 384: lines.append('\\midrule')
    for v in (0.9, 0.95, 0.99):
        t = g.loc[(D, v)]
        lines.append(f'{D} & {int(round(v*100))}\\% & {pm(t.f, t.fs, 2)} & {bf(pm(t.n, t.ns), v == 0.95)} & {bf(pm(t.r, t.rs), v == 0.95)} \\\\')
wtab('rev1_pca.tex', lines)
NUM['pca_by_D'] = {f'{D}_{v}': g.loc[(D, v)].round(4).to_dict() for D in (384, 768, 1024) for v in (0.9, 0.95, 0.99)}
NUM['pca_overall'] = pca.groupby('variance').agg(frac=('frac', 'mean'), n=(RN, 'mean'), nmin=(RN, 'min'), r=(RR, 'mean'), rmin=(RR, 'min')).round(4).T.to_dict()
NUM['pca_overall_exVH'] = pca[pca.dataset != 'vihealthqa'].groupby('variance')[[RN, RR]].mean().round(4).T.to_dict()
NUM['pca95_by_dataset'] = pca[pca.variance == 0.95].groupby('dataset')[[RN, RR]].mean().round(3).T.to_dict()
NUM['pca95_by_model'] = pca[pca.variance == 0.95].groupby('short')[[RN, RR]].mean().round(3).T.to_dict()
cen = WO[WO.method == 'center']
NUM['center'] = {'n': cen[RN].mean(), 'r': cen[RR].mean(), 'n_exVH': cen[cen.dataset != 'vihealthqa'][RN].mean(),
                 'by_dataset': cen.groupby('dataset')[RN].mean().round(3).to_dict(), 'by_model': cen.groupby('short')[RN].mean().round(3).to_dict()}
NUM['pca_full_equals_center'] = float(np.abs(WO[WO.method == 'pca_full'].sort_values(['model', 'dataset'])[RN].values - cen.sort_values(['model', 'dataset'])[RN].values).max())

# ---------------------------------------------------------------- Table: truncation
tr = WO[(WO.method == 'trunc') & WO.d.notna() & (WO.d < WO.D)].assign(frac=lambda d: d.d / d.D)
g = tr.groupby(['normalize', 'd']).agg(n=(RN, 'mean'), ns=(RN, 'std'), r=(RR, 'mean'), rs=(RR, 'std'), k=(RN, 'size'))
lines = []
for d in (32, 64, 96, 128, 192, 256, 384, 512, 768):
    a, b = g.loc[(False, d)], g.loc[(True, d)]
    lines.append(f'{d} & {pm(a.n, a.ns)} & {pm(a.r, a.rs)} & {pm(b.n, b.ns)} & {pm(b.r, b.rs)} & {int(a.k)} \\\\')
wtab('rev1_trunc.tex', lines)
NUM['trunc_frac'] = {str(f): tr[np.isclose(tr.frac, f)].groupby('normalize')[[RN, RR]].agg(['mean', 'min', 'max']).round(3).to_dict() for f in (0.125, 0.25, 0.5)}
NUM['trunc_half_by_model'] = tr[np.isclose(tr.frac, 0.5)].pivot_table(index='short', columns='normalize', values=RN).round(3).to_dict()
mt = WO[(WO.method == 'trunc') & WO.match_variance.notna()]
mm = mt.merge(pca[['model', 'dataset', 'variance', 'ndcg@10', 'recall@100', RN, RR]], left_on=['model', 'dataset', 'match_variance'], right_on=['model', 'dataset', 'variance'], suffixes=('_t', '_p'))
NUM['matched_trunc_vs_pca'] = {str(v): {'trunc_n': s[RN + '_t'].mean(), 'pca_n': s[RN + '_p'].mean(), 'trunc_r': s[RR + '_t'].mean(), 'pca_r': s[RR + '_p'].mean(),
                                       'pca_better_cells_n': int((s['ndcg@10_p'] > s['ndcg@10_t']).sum()), 'pca_better_cells_r': int((s['recall@100_p'] > s['recall@100_t']).sum()), 'cells': len(s)}
                               for v, s in mm.groupby('match_variance')}
rs_ = WO[WO.method.isin(['random_select', 'random_projection'])].groupby(['method', 'd'])[[RN, RR]].mean()
tn_ = WO[(WO.method == 'trunc') & (WO.normalize == True) & WO.d.isin([64, 128, 256])].groupby('d')[[RN, RR]].mean()
NUM['random_controls'] = {'random_select': rs_.loc['random_select'].round(3).T.to_dict(), 'random_projection': rs_.loc['random_projection'].round(3).T.to_dict(), 'prefix_trunc_renorm': tn_.round(3).T.to_dict()}

# ---------------------------------------------------------------- Table: quantization
def row(df): return dict(n=df[RN].mean(), ns=df[RN].std(), nmin=df[RN].min(), r=df[RR].mean(), rs=df[RR].std(), rmin=df[RR].min(), bytes=df.bytes_per_vector.mean(), k=len(df))
Q = {'float32': WO[WO.method == 'float32'], 'fp16': WO[WO.method == 'fp16'], 'int8': WO[WO.method == 'int8'], 'sq6': WO[WO.method == 'sq6'],
     'sq4': WO[WO.method == 'sq4'], 'binary': WO[WO.method == 'binary'], 'center_binary': WO[WO.method == 'center_binary'],
     'rotate_binary': WO[WO.method == 'rotate_binary'],
     'pca95_int8': WO[(WO.method == 'pca_int8') & (WO.variance == 0.95)], 'pca95_binary': WO[(WO.method == 'pca_binary') & (WO.variance == 0.95)],
     'pq16': WO[(WO.method == 'pq') & (WO.m == 16)], 'pq32': WO[(WO.method == 'pq') & (WO.m == 32)], 'pq64': WO[(WO.method == 'pq') & (WO.m == 64)],
     'opq16': WO[(WO.method == 'opq') & (WO.m == 16)], 'opq32': WO[(WO.method == 'opq') & (WO.m == 32)], 'opq64': WO[(WO.method == 'opq') & (WO.m == 64)]}
QS = {k: row(v) for k, v in Q.items()}; NUM['quant'] = {k: {a: round(float(b), 4) for a, b in v.items()} for k, v in QS.items()}
lab = [('float32', 'float32 exact', '$4D$', '1$\\times$'), ('fp16', 'float16 scalar', '$2D$', '2$\\times$'), ('int8', 'int8 scalar (SQ8)', '$D$', '4$\\times$'),
       ('sq6', '6-bit scalar (SQ6)', '$0.75D$', '5.3$\\times$'), ('sq4', '4-bit scalar (SQ4)', '$0.5D$', '8$\\times$'),
       ('binary', 'binary (sign + Hamming)', '$D/8$', '32$\\times$'), ('center_binary', 'centered binary', '$D/8$', '32$\\times$'),
       ('pca95_int8', 'PCA-95 + int8', '$d^{*}$', '$4D/d^{*}$'), ('pca95_binary', 'PCA-95 + binary', '$d^{*}/8$', '$32D/d^{*}$'),
       ('pq64', 'PQ ($m{=}64$, 8 bit)', '64', '$D/16$'), ('opq64', 'OPQ ($m{=}64$, 8 bit)', '64', '$D/16$')]
lines = []
for k, name, byt, comp in lab:
    s = QS[k]
    if k in ('binary', 'pca95_int8', 'pq64'): lines.append('\\midrule')
    hb = k in ('int8', 'center_binary')
    lines.append(f'{bf(name, hb)} & {byt} & {comp} & {bf(pm(s["n"], s["ns"]), hb)} & {s["nmin"]:.3f} & {bf(pm(s["r"], s["rs"]), hb)} & {s["rmin"]:.3f} \\\\')
wtab('rev1_quant.tex', lines)
bfam = WO[WO.method.isin(['binary', 'center_binary', 'rotate_binary'])]
NUM['binary_by_model'] = bfam.pivot_table(index='short', columns='method', values=RN).round(3).to_dict()
NUM['binary_by_model_rec'] = bfam.pivot_table(index='short', columns='method', values=RR).round(3).to_dict()
NUM['binary_by_D'] = WO[WO.method == 'binary'].groupby('D')[[RN, RR]].mean().round(3).T.to_dict()
NUM['binary_by_dataset'] = WO[WO.method == 'binary'].groupby('dataset')[[RN, RR]].mean().round(3).T.to_dict()
nonE5 = WO[(WO.method == 'binary') & ~WO.short.str.startswith('e5')]
NUM['binary_nonE5'] = {'n': nonE5[RN].mean(), 'r': nonE5[RR].mean(), 'model_min': nonE5.groupby('short')[RN].mean().min(), 'model_max': nonE5.groupby('short')[RN].mean().max()}

# ---------------------------------------------------------------- Table: uncertainty / query-level tests
T = pd.DataFrame(json.load(open(R + 'paired_query_tests.json')))
T['params'] = T.parameters.apply(lambda x: json.dumps(x, sort_keys=True)); T['rec'] = T.protocols.apply(lambda x: 'recommended' in x)
TW = T[(T.experiment == 'within_corpus') & T.rec & T.dataset.isin(ORIG)]
def tests(method, extra=None, metric='ndcg@10', frame=TW):
    s = frame[(frame.method == method) & (frame.metric == metric)]
    if extra: s = s[s.params.str.contains(extra, regex=False)]
    return dict(cells=len(s), sig_loss=int(((s.holm_adjusted_p < 0.05) & (s.delta_mean < 0)).sum()), sig_gain=int(((s.holm_adjusted_p < 0.05) & (s.delta_mean > 0)).sum()),
                noninf=int(s.noninferior_at_prespecified_margin.fillna(False).sum()), ci_below0=int(s.delta_ci95.apply(lambda c: c[1] < 0).sum()),
                wilcoxon_raw=int((s.wilcoxon_p < 0.05).sum()), tie=float(s.query_tie_fraction.mean()), win=float(s.query_win_fraction.mean()), delta=float(s.delta_mean.mean()))
CI = [('int8', None, 'int8 scalar', Q['int8']), ('sq4', None, '4-bit scalar', Q['sq4']), ('binary', None, 'binary sign', Q['binary']),
      ('center_binary', None, 'centered binary', Q['center_binary']), ('center', None, 'mean-centering only', cen),
      ('pca', '"variance": 0.95', 'PCA 95\\% variance', pca[pca.variance == 0.95]), ('pca', '"variance": 0.99', 'PCA 99\\% variance', pca[pca.variance == 0.99]),
      ('trunc', '"match_variance": 0.95', 'truncation + renorm., $d{=}d^{*}_{95}$', mt[mt.match_variance == 0.95]),
      ('trunc', '"match_variance": 0.99', 'truncation + renorm., $d{=}d^{*}_{99}$', mt[mt.match_variance == 0.99])]
lines = []; NUM['uncertainty'] = {}
for method, extra, name, df in CI:
    cn, cr = crossed_ci(df, RN), crossed_ci(df, RR); tn, t2 = tests(method, extra), tests(method, extra, 'recall@100')
    NUM['uncertainty'][name] = dict(n=df[RN].mean(), n_ci=cn, r=df[RR].mean(), r_ci=cr, ndcg=tn, recall=t2)
    lines.append(f'{name} & {df[RN].mean():.3f} [{cn[0]:.3f}, {cn[1]:.3f}] & {df[RR].mean():.3f} [{cr[0]:.3f}, {cr[1]:.3f}] & {bf(str(tn["sig_loss"]) + '/' + str(tn["cells"]), tn["sig_loss"] == 0)} & {bf(str(tn["noninf"]) + '/' + str(tn["cells"]), tn["noninf"] >= 90)} \\\\')
wtab('rev1_uncertainty.tex', lines)
i8 = TW[(TW.method == 'int8')]
NUM['int8_tests'] = {m: tests('int8', None, m) for m in ('ndcg@10', 'recall@100')}
NUM['int8_tests_all11'] = {m: tests('int8', None, m, T[(T.experiment == 'within_corpus') & T.rec]) for m in ('ndcg@10', 'recall@100')}
NUM['total_query_tests'] = int(len(T))

# ---------------------------------------------------------------- Table: search cost
tm = pd.read_csv(R + 'timing_results.csv'); tp = tm.parameters.apply(json.loads)
tm['k'] = [m if m != 'hnsw' else f"hnsw_M{p['M']}_ef{p['efSearch']}" for m, p in zip(tm.method, tp)]
tm['ms'] = tm.per_query_s_median * 1000
tq = tm[tm.dataset == 'quora']
piv = tq.pivot_table(index='k', columns=['batch_size', 'threads'], values='ms', aggfunc='median')
hq = q[(q.method == 'hnsw') & (q.dataset == 'quora')].assign(k=lambda d: 'hnsw_M' + d.M.astype(int).astype(str) + '_ef' + d.efSearch.astype(int).astype(str)).groupby('k')['exact_overlap@100'].mean()
ov = {'float32': 1.0, 'int8': q[(q.method == 'int8') & (q.dataset == 'quora') & q.rec]['exact_overlap@100'].mean(), 'binary': q[(q.method == 'binary') & (q.dataset == 'quora') & q.rec]['exact_overlap@100'].mean(), **hq.to_dict()}
mb = tq.groupby('k').index_bytes.median() / 2**20
rows_ = [('float32', 'float32 flat (exact)'), ('int8', 'int8 flat (SQ8)'), ('binary', 'binary flat (Hamming)'), ('hnsw_M16_ef1024', 'HNSW $M{=}16$, ef=1024'),
         ('hnsw_M32_ef1024', 'HNSW $M{=}32$, ef=1024'), ('hnsw_M32_ef4096', 'HNSW $M{=}32$, ef=4096')]
lines = []; cols_ = [(1, 1), (1, 8), (128, 1), (128, 4), (128, 8)]; best_ = {c: min(piv.loc[k, c] for k, _ in rows_) for c in cols_}
for k, name in rows_:
    if k == 'hnsw_M16_ef1024': lines.append('\\midrule')
    lines.append(f'{name} & ' + ' & '.join(bf(f'{piv.loc[k, c]:.2f}', piv.loc[k, c] == best_[c]) for c in cols_) + f' & {ov[k]:.3f} & {mb[k]:,.0f} \\\\')
wtab('rev1_latency.tex', lines)
NUM['latency_quora_ms'] = {k: {f'b{b}_t{t}': round(float(piv.loc[k, (b, t)]), 3) for b in (1, 32, 128) for t in (1, 4, 8)} for k in piv.index}
NUM['latency_all'] = {ds: {k: {f'b{b}_t{t}': round(float(v), 3) for (b, t), v in s.items()} for k, s in tm[tm.dataset == ds].pivot_table(index='k', columns=['batch_size', 'threads'], values='ms', aggfunc='median').iterrows()} for ds in tm.dataset.unique()}
NUM['quora_overlap100'] = {k: round(float(v), 4) for k, v in ov.items()}; NUM['quora_index_mb'] = mb.round(0).to_dict()
NUM['hnsw_build_s_quora'] = tq[tq.method == 'hnsw'].groupby('k').build_s.median().round(0).to_dict()
# HNSW quality
h = xr[xr.method == 'hnsw']
hg = h.groupby(['M', 'efSearch', 'dataset']).agg(n=(RN, 'mean'), r=(RR, 'mean'), o=('exact_overlap@100', 'mean'), nmin=(RN, 'min')).round(4)
lines = []
for M in (16, 32):
    if M == 32: lines.append('\\midrule')
    for ef in (1024, 2048, 4096):
        cells = []
        for ds in ('nfcorpus', 'cqadupstack-android', 'quora', 'miracl-sw'):
            t = hg.loc[(M, ef, ds)]; cells.append(' & '.join(bf(f'{x:.3f}', x < 0.99) for x in (t.n, t.r, t.o)))
        lines.append(f'{M} & {ef} & ' + ' & '.join(cells) + ' \\\\')
wtab('rev1_hnsw.tex', lines)
NUM['hnsw'] = {f'M{int(M)}_ef{int(ef)}_{ds}': hg.loc[(M, ef, ds)].to_dict() for (M, ef, ds) in hg.index}

# ---------------------------------------------------------------- Table: additional corpora
def cfg(df):
    return {'int8 scalar': df[df.method == 'int8'], 'binary sign': df[df.method == 'binary'], 'centered binary': df[df.method == 'center_binary'],
            'mean-centering only': df[df.method == 'center'], 'PCA 95\\% variance': df[(df.method == 'pca') & (df.variance == 0.95)],
            'PCA 99\\% variance': df[(df.method == 'pca') & (df.variance == 0.99)],
            'truncation + renorm., $d{=}d^{*}_{95}$': df[(df.method == 'trunc') & (df.match_variance == 0.95)]}
lines = []; NUM['new_corpora'] = {}
bnew = WN[WN.method == 'float32'].groupby('dataset')[MET].mean()
lines.append('float32 baseline (absolute) & ' + ' & '.join(f'{bnew.loc[d, "ndcg@10"]:.3f} & {bnew.loc[d, "recall@100"]:.3f}' for d in NEW) + f' & {base["ndcg@10"].mean():.3f} & {base["recall@100"].mean():.3f} \\\\'); lines.append('\\midrule')
NUM['new_corpora']['baseline'] = bnew.round(4).T.to_dict()
for name, df in cfg(WN).items():
    o = cfg(WO)[name]; cells = []
    for d in NEW:
        s = df[df.dataset == d]; hb = ('centering only' in name or name.startswith('PCA'))
        cells.append(f'{bf(f"{s[RN].mean():.3f}", hb and s[RN].mean() >= 1.005)} & {bf(f"{s[RR].mean():.3f}", hb and s[RR].mean() >= 1.005)}')
        NUM['new_corpora'][f'{name}|{d}'] = dict(n=s[RN].mean(), r=s[RR].mean(), nmin=s[RN].min(), nmax=s[RN].max())
    lines.append(f'{name} & ' + ' & '.join(cells) + f' & {o[RN].mean():.3f} & {o[RR].mean():.3f} \\\\')
wtab('rev1_newcorpora.tex', lines)
NUM['new_binary_by_model'] = WN[WN.method == 'binary'].pivot_table(index='short', columns='dataset', values=RN).round(3).to_dict()
NUM['new_centerbinary_by_model'] = WN[WN.method == 'center_binary'].pivot_table(index='short', columns='dataset', values=RN).round(3).to_dict()
NUM['new_pca_frac'] = WN[WN.method == 'pca'].assign(f=lambda d: d.dcomp / d.D).pivot_table(index='variance', columns='dataset', values='f').round(3).to_dict()
NUM['new_int8_min'] = {m: float(WN[WN.method == 'int8'][m].min()) for m in (RN, RR)}

# ---------------------------------------------------------------- Table: PCA transfer
t = xr[xr.experiment == 'transfer']
tf = W[W.method == 'pca'][['model', 'dataset', 'variance', RN, RR]].rename(columns={RN: 'tf_n', RR: 'tf_r'})
t = t.merge(tf, on=['model', 'dataset', 'variance'])
t['lang'] = np.where(t.dataset.str.startswith('miracl'), 'MIRACL (sw, id)', 'English')
lines = []
SRC = {'nfcorpus': 'NFCorpus', 'scifact': 'SciFact', 'fiqa': 'FiQA-2018'}
for src in ('nfcorpus', 'scifact', 'fiqa'):
    if src != 'nfcorpus': lines.append('\\midrule')
    for v in (0.9, 0.95, 0.99):
        s = t[(t.source_dataset == src) & (t.variance == v)]
        lines.append(f'{SRC[src]} & {int(round(v*100))}\\% & {s[RN].mean():.3f} & {s.tf_n.mean():.3f} & {s[RR].mean():.3f} & {s.tf_r.mean():.3f} & {s[RN].min():.3f} \\\\')
lines.append('\\midrule')
for v in (0.9, 0.95, 0.99):
    s = t[t.variance == v]
    lines.append(f'All sources & {int(round(v*100))}\\% & {bf(f"{s[RN].mean():.3f}")} & {bf(f"{s.tf_n.mean():.3f}")} & {bf(f"{s[RR].mean():.3f}")} & {bf(f"{s.tf_r.mean():.3f}")} & {s[RN].min():.3f} \\\\')
wtab('rev1_transfer.tex', lines)
NUM['transfer_overall'] = t.groupby('variance').agg(n=(RN, 'mean'), tf_n=('tf_n', 'mean'), r=(RR, 'mean'), tf_r=('tf_r', 'mean'), nmin=(RN, 'min'), cells=(RN, 'size')).round(4).T.to_dict()
NUM['transfer_by_lang'] = {f'{l}_{v}': dict(n=s[RN].mean(), tf_n=s.tf_n.mean(), r=s[RR].mean(), tf_r=s.tf_r.mean()) for (l, v), s in t.groupby(['lang', 'variance'])}
NUM['transfer_by_target95'] = {d: dict(n=s[RN].mean(), tf_n=s.tf_n.mean()) for d, s in t[t.variance == 0.95].groupby('dataset')}
NUM['transfer_by_model95'] = {d: dict(n=round(s[RN].mean(), 3), tf_n=round(s.tf_n.mean(), 3)) for d, s in t[t.variance == 0.95].groupby('short')}
NUM['transfer_frac_cells_below_targetfit95'] = float((t[t.variance == 0.95][RN] < t[t.variance == 0.95].tf_n).mean())

# ---------------------------------------------------------------- Table: drift
d = q[q.experiment == 'drift']
db = d[d.method == 'float32'][['model', 'dataset', 'drift_fraction'] + MET].rename(columns={m: 'b_' + m for m in MET})
dd = d[d.method == 'pca'].merge(db, on=['model', 'dataset', 'drift_fraction'])
dd['n'] = dd['ndcg@10'] / dd['b_ndcg@10']; dd['r'] = dd['recall@100'] / dd['b_recall@100']
b0 = base[['model', 'dataset'] + MET].rename(columns={m: 'o_' + m for m in MET}); db = db.merge(b0, on=['model', 'dataset'])
ndocs = {'nfcorpus': 3633, 'fiqa': 57638}; donor = 5183
lines = []; NUM['drift'] = {}
for ds, nm in (('nfcorpus', 'NFCorpus'), ('fiqa', 'FiQA-2018')):
    if ds == 'fiqa': lines.append('\\midrule')
    for fr in (0.25, 0.5, 1.0):
        added = int(donor * fr); share = added / (ndocs[ds] + added)
        bb = db[(db.dataset == ds) & (db.drift_fraction == fr)]; bch = (bb['b_ndcg@10'] / bb['o_ndcg@10']).mean()
        c = []
        for v in (0.95,):
            for mode in ('fixed', 'refit'):
                s = dd[(dd.dataset == ds) & (dd.drift_fraction == fr) & (dd.variance == v) & (dd.drift_mode == mode)]
                c += [f'{s.n.mean():.3f}', f'{s.r.mean():.3f}']; NUM['drift'][f'{ds}_{fr}_{v}_{mode}'] = dict(n=s.n.mean(), r=s.r.mean(), nmin=s.n.min())
        for mode in ('fixed', 'refit'):
            s = dd[(dd.dataset == ds) & (dd.drift_fraction == fr) & (dd.variance == 0.99) & (dd.drift_mode == mode)]; NUM['drift'][f'{ds}_{fr}_0.99_{mode}'] = dict(n=s.n.mean(), r=s.r.mean())
        NUM['drift'][f'{ds}_{fr}_baseline_change'] = bch; NUM['drift'][f'{ds}_{fr}_share'] = share
        lines.append(f'{nm} & {added:,} ({100*share:.0f}\\%) & {bch:.3f} & {c[0]} & {c[2]} & {c[1]} & {c[3]} \\\\')
wtab('rev1_drift.tex', lines)

# ---------------------------------------------------------------- Table: raw protocol (Section 5)
def per(df, method, var=None):
    s = df[df.method == method]
    if var: s = s[s.variance == var]
    return s.groupby('short')[[RN, RR]].mean()
braw = RO[RO.method == 'float32'].groupby('short')[MET].mean(); brec = base.groupby('short')[MET].mean()
lines = []; NUM['raw'] = {}
for s in PD6:
    if s in ('mxbai-embed-large-v1', 'arctic-embed-m-v1.5'): lines.append('\\midrule')
    vals = [braw.loc[s, 'ndcg@10'], brec.loc[s, 'ndcg@10'], braw.loc[s, 'recall@100'], brec.loc[s, 'recall@100'],
            per(RO, 'pca', 0.95).loc[s, RN], per(WO, 'pca', 0.95).loc[s, RN], per(RO, 'binary').loc[s, RN], per(WO, 'binary').loc[s, RN], per(RO, 'int8').loc[s, RN]]
    NUM['raw'][s] = dict(zip(['raw_n', 'rec_n', 'raw_r', 'rec_r', 'raw_pca95', 'rec_pca95', 'raw_bin', 'rec_bin', 'raw_int8'], [round(float(v), 4) for v in vals]))
    lines.append(f'{s} & ' + ' & '.join(bf(f'{v:.3f}', j >= 4 and v > 1.0) for j, v in enumerate(vals[:8])) + ' \\\\')
wtab('rev1_rawprotocol.tex', lines)
ratio = (base.set_index(['short', 'dataset'])['ndcg@10'] / RO[RO.method == 'float32'].set_index(['short', 'dataset'])['ndcg@10']).unstack().loc[PD6]
NUM['raw_rec_over_raw_by_dataset'] = ratio.round(2).T.to_dict()
NUM['raw_overall'] = {'pca': RO[RO.method == 'pca'].groupby('variance')[[RN, RR]].mean().round(4).T.to_dict(), 'int8': [RO[RO.method == 'int8'][RN].mean(), RO[RO.method == 'int8'][RN].min()],
                      'binary': RO[RO.method == 'binary'][RN].mean(), 'group_means_ex_arctic': RO[(RO.method == 'float32') & ~RO.short.str.contains('arctic')].groupby('short')['ndcg@10'].mean().groupby(Dn).mean().round(4).to_dict()}
arc = RO[(RO.method == 'pca') & (RO.variance == 0.95) & RO.short.str.contains('arctic')]
NUM['raw_arctic_pca95'] = arc.pivot_table(index='dataset', columns='short', values=['base_ndcg@10', 'ndcg@10', RN]).round(3).to_dict()
arc2 = pca[(pca.variance == 0.95) & pca.short.str.contains('arctic')]; NUM['rec_arctic_pca95'] = arc2.pivot_table(index='dataset', columns='short', values=RN).round(3).to_dict()
NUM['raw_legacy_maxabs_diff'] = float((RO[RO.method == 'float32']['ndcg@10'] - RO[RO.method == 'float32']['legacy_ndcg@10']).abs().max())

# ---------------------------------------------------------------- geometry
G = pd.read_csv(R + 'geometry_by_configuration.csv').merge(q[['task_id', 'raw', 'rec', 'short']], on='task_id')
Gf = G[(G.method == 'float32') & (G.experiment == 'within_corpus')]
geo = Gf[Gf.rec & Gf.dataset.isin(ORIG)].groupby('short')[['mean_pairwise_cosine', 'sign_entropy_mean']].mean().reindex(SM)
geo_raw = Gf[Gf.raw & Gf.dataset.isin(ORIG)].groupby('short')[['mean_pairwise_cosine', 'sign_entropy_mean']].mean().reindex(SM)
from scipy.stats import spearmanr
cell = Gf[Gf.rec].merge(W[W.method == 'binary'][['model', 'dataset', RN, RR]], on=['model', 'dataset'])
c8 = cell[cell.dataset.isin(ORIG)]
NUM['geometry'] = {'rec': geo.round(3).T.to_dict(), 'raw_PD6': geo_raw.loc[PD6].round(3).T.to_dict(),
                   'spearman_entropy_binary_cells96': list(map(float, spearmanr(c8.sign_entropy_mean, c8[RN]))), 'spearman_cosine_binary_cells96': list(map(float, spearmanr(c8.mean_pairwise_cosine, c8[RN]))),
                   'spearman_entropy_binary_cells132': list(map(float, spearmanr(cell.sign_entropy_mean, cell[RN]))),
                   'by_dataset': Gf[Gf.rec].groupby('dataset')[['mean_pairwise_cosine', 'sign_entropy_mean']].mean().round(3).T.to_dict()}

# ---------------------------------------------------------------- Pareto
def label(r):
    v = f"{int(round(r.variance*100))}" if pd.notna(r.variance) else ''
    return {'float32': 'float32', 'int8': 'int8', 'binary': 'binary', 'pca': f'PCA-{v}', 'pca_int8': f'PCA-{v} + int8', 'pca_binary': f'PCA-{v} + binary',
            'pq': f'PQ m={int(r.m) if pd.notna(r.m) else 0}', 'opq': f'OPQ m={int(r.m) if pd.notna(r.m) else 0}', 'trunc': 'trunc'}.get(r.method, r.method)
pmth = ['float32', 'int8', 'binary', 'pca', 'pca_int8', 'pca_binary', 'pq', 'opq', 'fp16', 'sq4', 'sq6', 'center_binary']
pt = WO[WO.method.isin(pmth) | ((WO.method == 'trunc') & (WO.normalize == True) & WO.d.notna() & (WO.d < WO.D))]
pt = pt.groupby(['short', 'method', 'parameters'], dropna=False).agg(bytes=('bytes_per_vector', 'mean'), ndcg=('ndcg@10', 'mean'), rec=('recall@100', 'mean'), k=('dataset', 'nunique'),
                                                                   variance=('variance', 'first'), m=('m', 'first'), d=('d', 'first')).reset_index()
pt = pt[pt.k == 8]; pt['label'] = pt.apply(label, axis=1)
pt.loc[pt.method == 'trunc', 'label'] = 'trunc.+renorm. d=' + pt[pt.method == 'trunc'].d.astype(int).astype(str)
pt.loc[pt.method.isin(['fp16', 'sq4', 'sq6', 'center_binary']), 'label'] = pt.method.map({'fp16': 'float16', 'sq4': 'SQ4', 'sq6': 'SQ6', 'center_binary': 'centered binary'})
s = pt.sort_values(['bytes', 'ndcg'], ascending=[True, False]); best = -1; keep = []
for i, r in s.iterrows():
    if r.ndcg > best + 1e-12: keep.append(i); best = r.ndcg
fr = pt.loc[keep].reset_index(drop=True); top = pt.ndcg.max()
lines = []
for i, r in fr.iterrows():
    hb = (i + 1) in (7, 9, 12)
    lines.append(' & '.join(bf(c, hb) for c in (str(i + 1), r.short, r.label.replace("m=", "$m{=}$").replace("d=", "$d{=}$"), f'{r.bytes:,.0f}', f'{r.ndcg:.3f}', f'{100*r.ndcg/top:.1f}', f'{r.rec:.3f}')) + ' \\\\')
wtab('rev1_pareto.tex', lines)
NUM['pareto_frontier'] = fr[['short', 'label', 'bytes', 'ndcg', 'rec']].round(4).to_dict('records')
NUM['pareto_float32_on_frontier'] = fr[fr.method == 'float32'].short.tolist()
sel = pt[pt.method.isin(['float32', 'int8', 'binary', 'center_binary', 'sq4'])]
NUM['pareto_selected'] = {f'{r.short}|{r.label}': dict(bytes=round(r.bytes, 1), ndcg=round(r.ndcg, 4), rec=round(r.rec, 4)) for r in sel.itertuples()}

def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return float(o)
    return o
json.dump(_clean(NUM), open(TAB + 'rev1_numbers.json', 'w'), indent=1, default=str)

# ================================================================ FIGURES
# ---- Fig 1: baseline vs native dimensionality (recommended protocol)
fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.5), sharex='row')
for row_, (vals, lab_) in enumerate(((mean_n, 'Mean NDCG@10 over the eight core corpora'), (mean_r, 'Mean Recall@100 over the eight core corpora'))):
    for col, D in enumerate((384, 768, 1024)):
        ax = axes[row_, col]; ms = [s for s in SM if Dn[s] == D]; ms = sorted(ms, key=lambda s: mean_n[s])
        gmv = vals[ms].mean(); ax.axvline(gmv, color=C['ink'], ls='--', lw=0.9, zorder=1)
        for y, s in enumerate(ms):
            pre = PREFIX[s] != ''
            ax.scatter(vals[s], y, s=46, marker='s' if pre else 'o', color=C['orange'] if pre else C['blue'], edgecolor='white', linewidth=0.8, zorder=3)
            ax.annotate(f'{vals[s]:.3f}', (1.0, y), xycoords=('axes fraction', 'data'), xytext=(4, 0), textcoords='offset points', va='center', ha='left', fontsize=7, color=C['sub'], annotation_clip=False)
        ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=7); ax.set_ylim(-0.5, len(ms) - 0.3); ax.grid(axis='x')
        if row_ == 0: ax.set_xlim(0.42, 0.54); ax.set_xticks([0.44, 0.50])
        else: ax.set_xlim(0.56, 0.628); ax.set_xticks([0.57, 0.61])
        ax.set_title((f'$D$ = {D}\n' if row_ == 0 else '') + f'group mean = {gmv:.3f}', fontsize=8.5)
        ax.tick_params(axis='y', length=0)
    axes[row_, 1].set_xlabel(lab_)
hd = [Line2D([], [], marker='o', ls='', color=C['blue'], markersize=6, label='model card prescribes no prefix'),
      Line2D([], [], marker='s', ls='', color=C['orange'], markersize=6, label='prefix-dependent model (prescribed prefix applied)'),
      Line2D([], [], ls='--', color=C['ink'], lw=0.9, label='mean of the four models in the panel')]
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.6, h_pad=1.4); fig.legend(handles=hd, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
save(fig, 'rev1_fig1_baseline.png')

# ---- Fig 2: intrinsic dimensionality
fig, ax = plt.subplots(figsize=(4.6, 2.9)); gg = pca.groupby(['D', 'variance']).frac.agg(['mean', 'std'])
shade = {0.9: '#9cc2ee', 0.95: '#2a78d6', 0.99: '#14407a'}
for j, v in enumerate((0.9, 0.95, 0.99)):
    xs = np.arange(3) + (j - 1) * 0.26; mu = [gg.loc[(D, v), 'mean'] for D in (384, 768, 1024)]; sd = [gg.loc[(D, v), 'std'] for D in (384, 768, 1024)]
    ax.bar(xs, mu, 0.24, color=shade[v], label=f'{int(round(v*100))}% variance', yerr=sd, error_kw=dict(lw=0.8, capsize=2, ecolor=C['sub']))
    for x_, m_ in zip(xs, mu): ax.annotate(f'{m_:.2f}', (x_, 0.02), ha='center', fontsize=6.8, color='white' if v > 0.9 else C['ink'])
ax.set_xticks(range(3)); ax.set_xticklabels(['$D$ = 384', '$D$ = 768', '$D$ = 1024']); ax.set_ylabel('Fraction of dimensions needed, $d^{*}/D$'); ax.set_ylim(0, 1); ax.grid(axis='y')
ax.legend(title='Explained-variance budget', loc='center left', bbox_to_anchor=(1.01, 0.5)); save(fig, 'rev1_fig2_intrinsic_dim.png')

# ---- Fig 3: truncation vs PCA
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
mk = {0.9: 'o', 0.95: 's', 0.99: '^'}
for ax, D in zip(axes, (384, 768, 1024)):
    for norm, col, ls, mkr in ((False, C['orange'], '--', 'x'), (True, C['aqua'], '-', '.')):
        s = tr[(tr.D == D) & (tr.normalize == norm)].groupby('frac')[RN].agg(['mean', 'std'])
        ax.fill_between(s.index, s['mean'] - s['std'], np.minimum(s['mean'] + s['std'], 1.08), color=col, alpha=0.10, lw=0)
        ax.plot(s.index, s['mean'], ls=ls, marker=mkr, color=col, lw=1.6, ms=5)
    for v in (0.9, 0.95, 0.99):
        s = pca[(pca.D == D) & (pca.variance == v)]
        ax.errorbar(s.frac.mean(), s[RN].mean(), yerr=s[RN].std(), fmt=mk[v], color=C['violet'], ms=7, mec='white', mew=0.9, elinewidth=0.9, capsize=2, zorder=5)
        ax.annotate(f'{int(round(v*100))}%', (s.frac.mean(), s[RN].mean() + s[RN].std()), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=6.8, color=C['sub'])
    ax.axhline(1.0, color=C['sub'], ls=':', lw=0.8); ax.set_title(f'$D$ = {D}'); ax.set_xlabel('Fraction of dimensions kept, $d/D$'); ax.grid(True); ax.set_xlim(0, 0.9); ax.set_ylim(0, 1.15)
axes[0].set_ylabel('NDCG@10 retention')
hd = [Line2D([], [], marker='o', ls='', color=C['violet'], ms=6, label='PCA, 90% variance'), Line2D([], [], marker='s', ls='', color=C['violet'], ms=6, label='PCA, 95% variance'),
      Line2D([], [], marker='^', ls='', color=C['violet'], ms=6, label='PCA, 99% variance'),
      Line2D([], [], marker='.', ls='-', color=C['aqua'], ms=6, label='truncation, re-normalized'), Line2D([], [], marker='x', ls='--', color=C['orange'], ms=5, label='truncation, not re-normalized')]
fig.legend(handles=hd, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.07), columnspacing=1.2, handletextpad=0.4); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'rev1_fig3_trunc_vs_pca.png')

# ---- Fig 4: search cost on Quora
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
order = [('float32', 'float32\nflat'), ('int8', 'int8\nflat'), ('binary', 'binary\nflat'), ('hnsw_M16_ef1024', 'HNSW\nM=16\nef=1024'), ('hnsw_M32_ef1024', 'HNSW\nM=32\nef=1024'), ('hnsw_M32_ef4096', 'HNSW\nM=32\nef=4096')]
tsh = {1: '#9cc2ee', 4: '#2a78d6', 8: '#14407a'}
for ax, b, ttl in zip(axes, (1, 128), ('(a) one query at a time', '(b) batches of 128 queries')):
    for j, th in enumerate((1, 4, 8)):
        ax.bar(np.arange(len(order)) + (j - 1) * 0.27, [piv.loc[k, (b, th)] for k, _ in order], 0.25, color=tsh[th], label=f'{th} thread' + ('s' if th > 1 else ''))
    ax.set_yscale('log'); ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, l in order], fontsize=6.8); ax.set_title(ttl); ax.grid(axis='y'); ax.tick_params(axis='x', length=0)
axes[0].set_ylabel('Per-query search time (ms, log scale)')
hl, ll = axes[0].get_legend_handles_labels(); fig.legend(hl, ll, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'rev1_fig4_search_cost.png')

# ---- Fig 5: Pareto
fig, ax = plt.subplots(figsize=(7.6, 4.7))
pt['cat'] = pt.method.map({'trunc': 'trunc', 'pq': 'pq', 'opq': 'pq', 'pca': 'pca', 'pca_int8': 'pca_int8', 'pca_binary': 'pca_binary', 'binary': 'binary', 'center_binary': 'binary',
                          'int8': 'scalar', 'fp16': 'scalar', 'sq4': 'scalar', 'sq6': 'scalar', 'float32': 'float32'})
style = [('trunc', 'truncation, re-normalized', 'x', C['grey'], 14), ('pq', 'PQ / OPQ', 'P', C['green'], 22), ('pca', 'PCA (float32)', 's', C['violet'], 20),
         ('pca_int8', 'PCA + int8', 'h', C['yellow'], 26), ('pca_binary', 'PCA + binary', '*', C['magenta'], 40), ('binary', 'binary (plain or centered)', 'v', C['aqua'], 30),
         ('scalar', 'scalar quantization\n(float16, int8, SQ6, SQ4)', 'D', C['orange'], 22), ('float32', 'float32', 'o', C['blue'], 28)]
for m_, lb, mkr, col, sz in style:
    s = pt[pt.cat == m_]; ax.scatter(s.bytes, s.ndcg, marker=mkr, s=sz, color=col, alpha=0.6 if m_ != 'trunc' else 0.45, linewidth=0.7 if mkr == 'x' else 0.3, edgecolor='white' if mkr != 'x' else None, label=lb, zorder=2)
f2 = fr.sort_values('bytes'); ax.step(list(f2.bytes) + [f2.bytes.max() * 1.25], list(f2.ndcg) + [f2.ndcg.max()], where='post', color=C['ink'], lw=1.1, ls='--', zorder=3, label='Pareto frontier')
off = {}
for i, r in fr.iterrows():
    ax.scatter(r.bytes, r.ndcg, s=58, facecolor='none', edgecolor=C['ink'], linewidth=0.9, zorder=4)
    ox, oy = {5: (-3, 9), 6: (5, -13), 1: (-7, 4), 0: (-8, -2)}.get(i, (-5, 6))
    ax.annotate(str(i + 1), (r.bytes, r.ndcg), xytext=(ox, oy), textcoords='offset points', ha='right' if ox < 0 else 'left', fontsize=7.5, fontweight='bold', color=C['ink'], zorder=5)
ax.set_xscale('log'); ax.set_xlabel('Index bytes per vector (log scale)'); ax.set_ylabel('Mean NDCG@10 over the eight core corpora'); ax.grid(True, which='major'); ax.set_ylim(0.15, 0.56)
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), title='Configuration type', borderaxespad=0, fontsize=7.2, title_fontsize=7.6, labelspacing=0.35)
txt = 'Frontier points\n' + '\n'.join(f'{i+1:>2}  {r.short.replace("-embed", "").replace("-en-v1.5", "").replace("-v1.5","").replace("-v1","").replace("-v2","")}: {r.label}' for i, r in fr.iterrows())
fig.text(0.725, 0.47, txt, fontsize=7.2, va='top', ha='left', color=C['ink'], linespacing=1.35)
fig.subplots_adjust(right=0.71); save(fig, 'rev1_fig5_pareto.png')

# ---- Fig 6: binary retention by model, plain vs centered
fig, ax = plt.subplots(figsize=(7.2, 3.0)); bm = bfam.pivot_table(index='short', columns='method', values=RN)
order = sorted(SM, key=lambda s: (['SBERT', 'mxbai', 'BGE', 'Arctic', 'E5'].index(FAMILY[s]), Dn[s])); x_ = np.arange(len(order))
ax.bar(x_ - 0.2, bm.loc[order, 'binary'], 0.38, color=C['blue'], label='sign of raw coordinates (binary)')
ax.bar(x_ + 0.2, bm.loc[order, 'center_binary'], 0.38, color=C['orange'], label='sign after subtracting the corpus mean (centered binary)')
for xi, s in zip(x_, order):
    ax.annotate(f'{bm.loc[s, "binary"]:.2f}', (xi - 0.2, bm.loc[s, 'binary'] + 0.012), ha='center', fontsize=5.8, color=C['sub']); ax.annotate(f'{bm.loc[s, "center_binary"]:.2f}', (xi + 0.2, bm.loc[s, 'center_binary'] + 0.012), ha='center', fontsize=5.8, color=C['sub'])
ax.axhline(1.0, color=C['sub'], ls=':', lw=0.8); ax.set_xticks(x_); ax.set_xticklabels([f'{s}\n({FAMILY[s]}, {Dn[s]})' for s in order], rotation=40, ha='right', fontsize=6.8); ax.set_ylabel('NDCG@10 retention'); ax.set_ylim(0, 1.08); ax.grid(axis='y'); ax.tick_params(axis='x', length=0)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2); save(fig, 'rev1_fig6_binary_by_model.png')

# ---- Fig 7: sign entropy vs binary retention
fig, ax = plt.subplots(figsize=(6.2, 3.7)); fm = {'SBERT': ('o', C['blue']), 'mxbai': ('s', C['aqua']), 'BGE': ('^', C['violet']), 'Arctic': ('D', C['yellow']), 'E5': ('X', C['orange'])}
bmean = bm['binary']
for s in SM:
    mkr, col = fm[FAMILY[s]]; ax.scatter(geo.loc[s, 'sign_entropy_mean'], bmean[s], marker=mkr, color=col, s=52, edgecolor='white', linewidth=0.8, zorder=3)
    dx, dy, ha = {'e5-small-v2': (7, -2, 'left'), 'e5-base-v2': (7, -3, 'left'), 'e5-large-v2': (7, 2, 'left'), 'bge-base-en-v1.5': (-7, -6, 'right'), 'bge-large-en-v1.5': (-7, 3, 'right'), 'mxbai-embed-large-v1': (0, 7, 'center'),
                  'arctic-embed-l': (0, -13, 'center'), 'bge-small-en-v1.5': (6, -14, 'center'), 'arctic-embed-m-v1.5': (0, 8, 'center'), 'all-mpnet-base-v2': (7, 2, 'left'), 'all-MiniLM-L6-v2': (7, -9, 'left'), 'mxbai-embed-xsmall-v1': (7, 5, 'left')}[s]
    ax.annotate(s, (geo.loc[s, 'sign_entropy_mean'], bmean[s]), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=6.5, color=C['sub'])
ax.set_xlabel('Mean per-dimension sign entropy of document embeddings (bits)'); ax.set_ylabel('NDCG@10 retention, binary quantization'); ax.grid(True); ax.set_xlim(0.33, 1.06); ax.set_ylim(0.35, 1.0)
ax.legend(handles=[Line2D([], [], marker=m_, ls='', color=c_, ms=6, label=f) for f, (m_, c_) in fm.items()], title='Model family', loc='center left', bbox_to_anchor=(1.01, 0.5)); save(fig, 'rev1_fig7_sign_entropy.png')

# ---- Fig 8: raw vs recommended protocol (six prefix-dependent models)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True); y_ = np.arange(len(PD6))[::-1]
panels = [(braw['ndcg@10'], brec['ndcg@10'], '(a) Mean NDCG@10, full precision'), (per(RO, 'pca', 0.95)[RN], per(WO, 'pca', 0.95)[RN], '(b) PCA-95 NDCG@10 retention'), (per(RO, 'binary')[RN], per(WO, 'binary')[RN], '(c) Binary NDCG@10 retention')]
for ax, (a, b, ttl) in zip(axes, panels):
    for yy, s in zip(y_, PD6):
        ax.plot([a[s], b[s]], [yy, yy], color=C['grey'], lw=1.2, zorder=1)
        ax.scatter(a[s], yy, marker='D', s=34, color=C['orange'], edgecolor='white', linewidth=0.8, zorder=3); ax.scatter(b[s], yy, marker='o', s=40, color=C['blue'], edgecolor='white', linewidth=0.8, zorder=3)
    if 'retention' in ttl: ax.axvline(1.0, color=C['sub'], ls=':', lw=0.8)
    ax.set_title(ttl, fontsize=8); ax.grid(axis='x'); ax.set_yticks(y_); ax.set_yticklabels(PD6); ax.tick_params(axis='y', length=0)
fig.legend(handles=[Line2D([], [], marker='D', ls='', color=C['orange'], ms=6, label='raw protocol (prescribed prefixes omitted)'), Line2D([], [], marker='o', ls='', color=C['blue'], ms=6, label='recommended protocol (prescribed prefixes applied)')],
           loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'rev1_fig8_raw_vs_recommended.png')
print('done', len(NUM), 'number groups;', len(fr), 'frontier points')
