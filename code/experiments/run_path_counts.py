"""Per-start path-count sensitivity; original CW greedy rule is preserved."""
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from experiments.cli import take_argv
REAL_ARGV=take_argv()
import argparse, copy, csv, json, shutil
from collections import Counter
import numpy as np
import torch
import dgl
from dgl.sampling import random_walk,node2vec_random_walk
from CausalWalk import RandomWalk,N2V_RandomWalk,_clip_negative,_traces_to_array
from causal_core import _iter_paths,make_contexts
from CW_GNN import CW_GNN
from experiments.data import load_dataset
from experiments import splits as split_lib
from experiments.run_fixed_811 import run_one
from experiments.runner import (RunConfig,apply_config,build_task_graph,DEVICE,
    score_pairs,metrics_at,best_threshold)

SEEDS=(3047,3048,3049)
COUNTS=(1,2,5,10)
MODELS=('CW-HGT','RW-HGT','N2VRW-HGT')
SUFFIXES=('_best.pt','_predictions.npz','_history.csv','_feature_views.npz')

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paths_report(model,folder):
    paths=list(_iter_paths(model.causal_walks_list));r=model.multi_n
    assert len(paths)==725*r
    assert Counter(p[0] for p in paths)==Counter({i:r for i in range(725)})
    assert all(1<=len(p)<=5 for p in paths)
    a=np.full((len(paths),5),-1,dtype=np.int64)
    for i,p in enumerate(paths):a[i,:len(p)]=p
    assert not np.any((model.cus_adj!=0)&(model.adj==0))
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'walks.npz',paths=a,walk_adjacency=model.cus_adj)
    return {'paths_per_start':r,'total_paths':len(paths),
        'unique_paths':len(set(map(tuple,paths))),
        'unique_traversed_edges':int(np.count_nonzero(model.cus_adj))}

def make_model(ds,adj,contexts,seed,count):
    cfg=RunConfig(tag='CW-HGT',walk_type='CW',causal_mode='perturb',
        perturb_mode='dropout',perturb_drop_rate=.3,walk_start_type='all',
        selection='greedy',multi_walk=count,seed_offset=seed-3047)
    apply_config(cfg);dgl.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    node_dict={t:i for i,t in enumerate(ds.hg.ntypes)}
    edge_dict={t:i for i,t in enumerate(ds.hg.etypes)}
    model=CW_GNN([ds.features[t].shape[1] for t in ['lnc','mi','stress']],
        cfg.hid_dim,cfg.out_dim,adj,contexts,cfg.p,cfg.q,cfg.walk_length,2,
        node_dict,edge_dict,cfg.n_layers,cfg.n_headers,True,multi_n=count).to(DEVICE)
    return model

def smoke():
    adj=np.array([[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,0,0]])
    for kind in ['RW','N2VRW']:
        make=lambda n:(RandomWalk(adj,4,5,multi_n=n) if kind=='RW'
                       else N2V_RandomWalk(adj,4,4,3,5,multi_n=n))
        call=lambda w:w.random_walks() if kind=='RW' else w.node2vec_random_walks()
        dgl.seed(3047);w=make(1)
        raw=(random_walk(w.g,list(range(4)),length=4) if kind=='RW'
             else node2vec_random_walk(w.g,list(range(4)),4,3,4))
        expected=_clip_negative(_traces_to_array(raw))
        dgl.seed(3047);actual,by_start=call(make(1))
        assert actual==expected and by_start==dict(enumerate(expected))
        for n in COUNTS[1:]:
            dgl.seed(3047);paths,groups=call(make(n))
            assert len(paths)==4*n and all(len(v)==n for v in groups.values())
            assert all(len(p)<=5 and all(adj[u,v] for u,v in zip(p[:-1],p[1:])) for p in paths)
    print('[smoke] single-path compatibility and multi-path counts passed',flush=True)

def cw_proof(ds,split,seed,reference,out):
    adj=ds.data.get_adj(build_task_graph(ds,ds.ls_pairs[split['train']]))
    contexts,_=make_contexts(adj,mode='perturb',seed=seed,buckets=3)
    saved=np.load(reference/'CW-HGT_feature_views.npz')
    np.testing.assert_array_equal(contexts,saved['contexts'])
    z=np.load(reference/'CW-HGT_predictions.npz')
    checkpoint=torch.load(reference/'CW-HGT_best.pt',map_location='cpu',weights_only=True)
    original_graph=None;original_init=None;original_rng=None;reports={}
    for count in COUNTS:
        model=make_model(ds,adj,contexts,seed,count)
        initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        rng=torch.get_rng_state().clone()
        model._custom_g=model.build_custom_graph(model.causal_walks_list,True).to(DEVICE)
        report=paths_report(model,out/f'path{count}'/f'seed{seed}'/'CW-HGT')
        if original_graph is None:
            original_graph=model.cus_adj.copy();original_init=initial;original_rng=rng
        else:
            np.testing.assert_array_equal(original_graph,model.cus_adj)
            assert all(torch.equal(initial[k],original_init[k]) for k in initial)
            assert torch.equal(rng,original_rng)
        assert report['unique_paths']==725
        model.load_state_dict(checkpoint['state_dict']);model.eval()
        bundle={'model':model,'adj':adj,'feats':{t:ds.features[t].to(DEVICE) for t in ds.features}}
        maxdiff=0.
        for subset in ['val','test']:
            scores=score_pairs(ds,bundle,z[subset+'_pairs'])
            np.testing.assert_allclose(scores,z[subset+'_scores'],rtol=0,atol=1e-7)
            maxdiff=max(maxdiff,float(np.max(np.abs(scores-z[subset+'_scores']))))
            if subset=='test':
                for k,v in metrics_at(z['test_labels'],scores,checkpoint['threshold']).items():
                    assert np.isclose(v,metrics_at(z['test_labels'],z['test_scores'],checkpoint['threshold'])[k])
        reports[count]={**report,'same_graph_and_initial_weights_as_single_path':True,
                        'replay_max_abs_difference':maxdiff}
        del model;torch.cuda.empty_cache()
    print(f'[CW equivalence] seed={seed} all counts passed',flush=True)
    return reports

def save(records,out):
    (out/'path_counts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    rows=[]
    for r in records:
        rows.append({'seed':r['seed'],'model':r['config']['tag'],'paths_per_start':r['paths_per_start'],
            'result_source':r['result_source'],'best_epoch':r['selection']['best_epoch'],
            'stop_epoch':r['selection']['trained_epochs'],**{k:r['test'][k] for k in ['auc','aupr','f1','precision','recall','accuracy']},
            'mean_f1':r['test_probability_mean']['f1'],
            'unique_paths':r.get('path_diagnostics',{}).get('unique_paths','')})
    write_csv(out/'path_counts.csv',rows)
    agg=[]
    for count in COUNTS:
        for model in MODELS:
            group=[r for r in rows if r['paths_per_start']==count and r['model']==model]
            if not group:continue
            a={'paths_per_start':count,'model':model,'n_seeds':len(group)}
            for metric in ['auc','aupr','f1','mean_f1','precision','recall','accuracy']:
                a[metric+'_mean']=float(np.mean([r[metric] for r in group]))
                a[metric+'_std']=float(np.std([r[metric] for r in group],ddof=1)) if len(group)>1 else 0.
            agg.append(a)
    write_csv(out/'aggregate.csv',agg)
    lines=['# Paths per starting node','','Fixed 8:1:1 split; seeds 3047/3048/3049; mean ± sample SD.','CW greedy duplicate-path rows reuse a graph-equivalent single-path checkpoint, verified by replay.','']
    for metric,title in [('auc','AUC'),('aupr','AP'),('f1','F1 validation threshold'),('mean_f1','F1 probability-mean threshold')]:
        lines+=['## '+title,'','| Paths/start | CW | RW | N2VRW |','| --- | --- | --- | --- |']
        for count in COUNTS:
            cells=[]
            for model in MODELS:
                a=next((x for x in agg if x['paths_per_start']==count and x['model']==model),None)
                cells.append(f"{a[metric+'_mean']:.4f} ± {a[metric+'_std']:.4f}" if a else 'pending')
            lines.append(f'| {count} | '+' | '.join(cells)+' |')
        lines.append('')
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def verify(records,ds,split,out):
    assert len(records)==36
    assert Counter(r['result_source'] for r in records)=={'single_path_reference':9,'deterministic_CW_graph_reuse':9,'new_training':18}
    for r in records:
        folder=out/r['artifact_folder'];name=r['config']['tag']
        z=np.load(folder/f'{name}_predictions.npz')
        for subset in ['val','test']:
            np.testing.assert_array_equal(z[subset+'_pairs'],np.concatenate([ds.ls_pairs[split[subset]],split[subset+'_neg'][:25]]))
        assert best_threshold(z['val_labels'],z['val_scores'])[0]==r['threshold']
        for threshold,key in [(r['threshold'],'test'),(r['test_probability_mean_threshold'],'test_probability_mean')]:
            for k,v in metrics_at(z['test_labels'],z['test_scores'],threshold).items():assert np.isclose(v,r[key][k])
        views=np.load(folder/f'{name}_feature_views.npz')
        ref=np.load(out/f"path1/seed{r['seed']}/CW-HGT_feature_views.npz")
        for k in ref.files:np.testing.assert_array_equal(ref[k],views[k])
        history=list(csv.DictReader((folder/f'{name}_history.csv').open()))
        losses=np.array([float(h['validation_loss']) for h in history])
        assert np.argmin(losses)+1==r['selection']['best_epoch']
        assert len(losses)==r['selection']['trained_epochs']
        assert r['selection']['patience']==20
        assert r['leakage']['test_pairs_present_as_edge']==0
    (out/'verification.json').write_text(json.dumps({'status':'passed','rows':36,
        'new_training_runs':18,'single_path_reference_runs':9,'cw_graph_equivalence_rows':9,
        'same_split_and_features':True,'both_threshold_rules_recomputed':True,
        'best_validation_loss_restored':True,'smoke_single_path_backward_compatibility':True},indent=2))
    print('[verification] passed',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--splits',required=True);p.add_argument('--out',required=True)
    p.add_argument('--reference',required=True);p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args(REAL_ARGV[1:]);args.epochs=200;args.patience=20
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);reference=Path(args.reference)
    smoke();ds=load_dataset();_,splits=split_lib.load(args.splits,'fixed_8_1_1_seed1000');split=splits[0]
    baselines=[r for r in map(json.loads,(reference/'seed_repeats.jsonl').read_text().splitlines()) if r['config']['tag'] in MODELS]
    records=[];proof=[]
    for seed in SEEDS:
        folder=out/f'path1/seed{seed}';folder.mkdir(exist_ok=True,parents=True)
        for model in MODELS:
            for suffix in SUFFIXES:shutil.copy2(reference/f'seed{seed}'/(model+suffix),folder/(model+suffix))
            r=copy.deepcopy(next(r for r in baselines if r['seed']==seed and r['config']['tag']==model))
            r.update(paths_per_start=1,result_source='single_path_reference',artifact_folder=str(folder.relative_to(out)))
            records.append(r)
        reports=cw_proof(ds,split,seed,folder,out)
        for count,diag in reports.items():proof.append({'seed':seed,**diag})
        next(r for r in records if r['seed']==seed and r['config']['tag']=='CW-HGT')['path_diagnostics']=reports[1]
        for count in COUNTS[1:]:
            r=copy.deepcopy(next(r for r in records if r['seed']==seed and r['config']['tag']=='CW-HGT' and r['paths_per_start']==1))
            r.update(paths_per_start=count,result_source='deterministic_CW_graph_reuse',path_diagnostics=reports[count])
            records.append(r)
    write_csv(out/'cw_equivalence.csv',proof);save(records,out)
    (out/'protocol.json').write_text(json.dumps({'seeds':SEEDS,'paths_per_start':COUNTS,'models':MODELS,
        'split':'fixed_8_1_1_seed1000','train_val_test_positives':[202,25,25],
        'neg_ratio':1,'walk_length_nodes':5,'all_725_start_nodes':True,'epochs':200,'patience':20,
        'cw_selection':'greedy','CW_extra_counts':'verified graph and initial-state equality; checkpoint replay; reuse single-path metrics',
        'reference':str(reference)},indent=2))
    if args.prepare_only:return
    for count in COUNTS[1:]:
        args.multi_walk=count
        for seed in SEEDS:
            args.seed=seed
            folder=out/f'path{count}/seed{seed}';folder.mkdir(exist_ok=True,parents=True)
            for model in MODELS[1:]:
                print(f'[start] paths={count} seed={seed} model={model}',flush=True)
                r=run_one(ds,split,model,args,folder,
                    inspect_bundle=lambda b:paths_report(b['model'],folder/model))
                z=np.load(folder/f'{model}_predictions.npz');threshold=float(np.mean(z['test_scores'],dtype=np.float64))
                r.update(seed=seed,paths_per_start=count,result_source='new_training',artifact_folder=str(folder.relative_to(out)),
                    path_diagnostics=r.pop('network_verification'),test_probability_mean_threshold=threshold,
                    test_probability_mean=metrics_at(z['test_labels'],z['test_scores'],threshold))
                records.append(r);save(records,out);torch.cuda.empty_cache()
    verify(records,ds,split,out)
    print((out/'SUMMARY.md').read_text(),flush=True)

if __name__=='__main__':main()
