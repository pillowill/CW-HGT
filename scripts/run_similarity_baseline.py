"""Evaluate the existing, unmodified similarity baseline on the frozen split."""
from pathlib import Path
import os,sys,json,csv,hashlib,shutil,copy,time,inspect
H=Path(__file__).resolve().parent;ROOT=H.parent
REPO=ROOT/'repos/CW-HGT';ASSET=ROOT/'results_cw_mechanisms_811_20261102';MAIN=ROOT/'results_seed_repeats_811'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):
    p=H/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
def dump(p,v):write(p,json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def table(p,rows):
    with (H/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

sources=[p for p in (REPO/'code').rglob('*.py') if '__pycache__' not in p.parts]
sources += [p for directory in ['dataset','split'] for p in (ASSET/directory).rglob('*') if p.is_file()]
sources += [MAIN/'seed_repeats.jsonl',MAIN/'aggregate.csv',MAIN/'verification.json',
            MAIN/'seed3047/CW-HGT_feature_views.npz',ASSET/'seed3047/Conditional/structure.npz']
sources += list(MAIN.glob('seed*/*_predictions.npz'))
manifest={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
saved=H/'source_sha256.json'
if saved.exists():assert json.loads(saved.read_text(encoding='utf-8'))==manifest
else:dump('source_sha256.json',manifest)
for p in sources:
    if p.is_relative_to(REPO/'code'):dest=H/'code'/p.relative_to(REPO/'code')
    elif p.is_relative_to(ASSET/'dataset'):dest=H/'dataset'/p.relative_to(ASSET/'dataset')
    elif p.is_relative_to(ASSET/'split'):dest=H/'split'/p.relative_to(ASSET/'split')
    else:dest=H/'reference'/p.relative_to(ROOT)
    if dest.exists():assert sha(dest)==sha(p),dest
    else:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
protocol={'method':'existing run_e3.similarity_baseline, no method changes',
 'split':'fixed_8_1_1_seed1000','positive_counts':[202,25,25],'negative_ratio':'1:1',
 'negative_samples':'same frozen pool prefixes as the primary HGT comparisons',
 'features':'original unperturbed 192-dimensional lncRNA features; existing cosine top15 L-L graph',
 'association_matrix':'202 training-positive L-S pairs only',
 'formula':'score(l,s)=sum_j W(l,j) A_train(j,s) / sum_j W(l,j)',
 'weights':'float64 cosine similarities masked by the existing directed L-L adjacency',
 'zero_weight_sum':'replace denominator with 1, as in existing implementation',
 'threshold':'maximum validation F1; ties choose first ascending unique validation score',
 'secondary_threshold':'mean test score, descriptive only; score is not a calibrated HGT probability',
 'new_training_runs':0,'deterministic_evaluations':1,'early_stopping':'not applicable; no learned parameters',
 'parameter_search':False,'new_similarity_variants':False}
dump('protocol.json',protocol)

os.chdir(H);sys.path.insert(0,str(H/'code'));sys.argv=['similarity_811']
import numpy as np
import torch,dgl,sklearn
torch.set_num_threads(2)
from experiments.data import load_dataset,LS,SL
from experiments import splits
from experiments.runner import build_task_graph
from experiments import run_e3 as legacy
ds=load_dataset();_,parts=splits.load(str(H/'split'),'fixed_8_1_1_seed1000');sp=parts[0]
pos={k:ds.ls_pairs[sp[k]] for k in ['train','val','test']}
neg={k:sp[k+'_neg'][:len(pos[k])] for k in pos}
assert [len(pos[k]) for k in pos]==[202,25,25]
assert [len(neg[k]) for k in pos]==[202,25,25]
sets=[set(map(tuple,a)) for a in [*pos.values(),*neg.values()]]
for i,a in enumerate(sets):
    for b in sets[i+1:]:assert not a&b
for k in neg:assert not set(map(tuple,neg[k]))&ds.ls_set
task=copy.copy(ds);task.hg=build_task_graph(ds,pos['train']);task.adj=ds.data.get_adj(task.hg)
assert task.hg.num_edges(LS)==task.hg.num_edges(SL)==202
ref=np.load(H/'reference/results_cw_mechanisms_811_20261102/seed3047/Conditional/structure.npz')
block_diff={}
for sn,(sa,sb) in ds.block.items():
    for tn,(ta,tb) in ds.block.items():
        block_diff[sn+'_'+tn]=int(np.count_nonzero(task.adj[sa:sb,ta:tb]!=ref['adj'][sa:sb,ta:tb]))
dump('local_graph_preflight.json',{'mismatched_entries_by_block':block_diff})
print('[graph preflight]',block_diff,flush=True)
# Similarity consumes L-L only; also verify the training target/reverse blocks.
# The unused M-M block can differ when rebuilt on another platform.
for key in ['lnc_lnc','lnc_stress','stress_lnc']:assert block_diff[key]==0,key
assert all(task.adj[l,675+s]==task.adj[675+s,l]==0 for a in [pos['val'],pos['test']] for l,s in a)
fv=np.load(H/'reference/results_seed_repeats_811/seed3047/CW-HGT_feature_views.npz')
np.testing.assert_array_equal(ds.features['lnc'].numpy(),fv['lnc_eval'])

# Capture returned evaluation inputs without editing the old function body.
capture={};old_metrics=legacy.metrics_at;old_threshold=legacy.best_threshold
def capture_metrics(y,s,t):
    capture.update(test_labels=np.asarray(y).copy(),test_scores=np.asarray(s).copy(),threshold=float(t))
    return old_metrics(y,s,t)
def capture_threshold(y,s):
    capture.update(val_labels=np.asarray(y).copy(),val_scores=np.asarray(s).copy())
    return old_threshold(y,s)
legacy.metrics_at=capture_metrics;legacy.best_threshold=capture_threshold
started=time.perf_counter()
metrics,threshold,val_f1=legacy.similarity_baseline(task,pos['train'],pos['val'],neg['val'],pos['test'],neg['test'])
seconds=time.perf_counter()-started
legacy.metrics_at=old_metrics;legacy.best_threshold=old_threshold
write('original_similarity_function.py',inspect.getsource(legacy.similarity_baseline))
assert sha(H/'code/experiments/run_e3.py')==manifest['repos/CW-HGT/code/experiments/run_e3.py']

# Independently reconstruct scores as weighted averages and verify every pair.
x=ds.features['lnc'].numpy().astype(np.float64)
norm=np.linalg.norm(x,axis=1,keepdims=True);norm[norm==0]=1.;x=x/norm
cos=x@x.T;support=task.adj[:175,:175]!=0;w=np.where(support,cos,0.)
a=np.zeros((175,50));a[tuple(pos['train'].T)]=1
den=w.sum(axis=1,keepdims=True);den[den==0]=1.
score=(w@a)/den
for k in ['val','test']:
    pairs=np.concatenate([pos[k],neg[k]])
    np.testing.assert_array_equal(score[tuple(pairs.T)],capture[k+'_scores'])
    for l,s in pairs:
        independent=sum(float(w[l,j])*float(a[j,s]) for j in np.flatnonzero(support[l]))/float(den[l,0])
        assert np.isclose(independent,score[l,s],rtol=0,atol=1e-14)
    for p in (H/'reference/results_seed_repeats_811').glob('seed*/*_predictions.npz'):
        z=np.load(p);np.testing.assert_array_equal(z[k+'_pairs'],pairs);np.testing.assert_array_equal(z[k+'_labels'],capture[k+'_labels'])
np.savez_compressed(H/'Similarity_predictions.npz',
    val_pairs=np.concatenate([pos['val'],neg['val']]),val_labels=capture['val_labels'],val_scores=capture['val_scores'],
    test_pairs=np.concatenate([pos['test'],neg['test']]),test_labels=capture['test_labels'],test_scores=capture['test_scores'])
np.savez_compressed(H/'Similarity_structure_scores.npz',lnc_features=ds.features['lnc'].numpy(),
    l_l_adjacency=support,weights=w,training_associations=a,full_score_matrix=score,training_adj=task.adj)
mean_threshold=float(capture['test_scores'].mean(dtype=np.float64))
mean_metrics=old_metrics(capture['test_labels'],capture['test_scores'],mean_threshold)
record={'model':'Similarity','split':{'protocol':'fixed_8_1_1','partition_seed':1000},
 'counts':{k+suffix:len(v[k]) for k in pos for suffix,v in [('_pos',pos),('_neg',neg)]},
 'threshold':threshold,'validation_f1':val_f1,'test':metrics,
 'test_score_mean_threshold':mean_threshold,'test_score_mean':mean_metrics,
 'deterministic':True,'n_evaluations':1,'trained_parameters':0,'seconds':seconds,
 'score_range':{'min':float(score.min()),'max':float(score.max())},
 'graph':{'lnc_nodes':175,'stress_nodes':50,'lnc_neighbors_k':15,'l_l_edges':int(support.sum()),
          'self_loops':int(np.diag(support).sum()),'negative_neighbor_weights':int((w<0).sum())},
 'feature_perturbation':'not applicable to a training-free score; original feature view retained',
 'used_relations':'L-L similarity plus training-positive L-S; no miRNA or S-S propagation'}
dump('result.json',record)
main=[json.loads(s) for s in (MAIN/'seed_repeats.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[];differences=[]
for model in ['HGT','RW-HGT','N2VRW-HGT','CW-HGT']:
    rs=[r for r in main if r['config']['tag']==model];assert len(rs)==3
    row={'model':model,'n_runs':3,'deterministic':False}
    for k in ['auc','aupr','f1','precision','recall','accuracy']:
        ar=np.array([r['test'][k] for r in rs]);row[k+'_mean']=float(ar.mean());row[k+'_std']=float(ar.std(ddof=1))
        d=ar-metrics[k];differences.append({'model':model,'metric':k,'mean_model_minus_similarity':float(d.mean()),
                                          'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),'losses':int((d< -1e-12).sum())})
    rows.append(row)
row={'model':'Similarity','n_runs':1,'deterministic':True}
for k in ['auc','aupr','f1','precision','recall','accuracy']:row[k+'_mean']=metrics[k];row[k+'_std']=''
rows.append(row);table('comparison.csv',rows);table('model_minus_similarity.csv',differences)
ids=ds.id_maps();pred_rows=[]
for k in ['val','test']:
    for (l,s),y,v in zip(np.concatenate([pos[k],neg[k]]),capture[k+'_labels'],capture[k+'_scores']):
        pred_rows.append({'partition':k,'lnc_id':int(l),'lnc_name':ids[0][int(l)],'stress_id':int(s),
                         'stress_name':ids[1][int(s)],'label':int(y),'score':float(v),'prediction':int(v>=threshold)})
table('predictions.csv',pred_rows)
dump('environment.json',{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,
     'dgl':dgl.__version__,'sklearn':sklearn.__version__,'device':'CPU; no HGT training'})
assert all(sha(ROOT/p)==v for p,v in manifest.items())
dump('verification.json',{'status':'passed','original_source_files_unchanged':len(manifest),
 'legacy_similarity_function_unmodified':True,'same_used_l_l_and_training_target_blocks_as_primary':True,
 'unused_local_m_m_block_difference_entries':block_diff['mi_mi'],
 'same_validation_and_test_samples_as_all_12_primary_models':True,'same_original_lnc_features':True,
 'training_target_edges_only':True,'independent_score_reconstruction':True,
 'threshold_selected_on_validation_only':True,'new_training_runs':0,'deterministic_evaluations':1})
print(json.dumps(record,ensure_ascii=False,indent=2))
