"""CW-HGT grouped generalization and a clearly separated hidden-case experiment."""
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from experiments.cli import take_argv
REAL_ARGV=take_argv()
import argparse
import csv
import json
import numpy as np
import torch
from scipy.stats import rankdata
from experiments.data import load_dataset
from experiments import splits as split_lib
from experiments.review_holdouts import build,verify_split
from experiments.run_fixed_811 import run_one
from experiments.runner import RunConfig,train_model,score_pairs,metrics_at,best_threshold


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def inspect(ds,bundle,split):
    axis=split['heldout_axis'];held=split['heldout_nodes']
    a,b=ds.block['lnc'];c,d=ds.block['stress']
    block=bundle['adj'][a:b,c:d]
    if axis==0:assert not np.any(block[held,:])
    else:assert not np.any(block[:,held])
    assert bundle['model'].start_nodes==list(range(725))
    return {'all_725_nodes_start_walks':True,'heldout_associations_absent_from_training_graph':True,
            'heldout_nodes':len(held),'heldout_axis':axis}


def save(records,out):
    (out/'generalization.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    rows=[]
    for r in records:
        rows.append({'task':r['split']['protocol'],'group':r['split']['group'],
            **{k:r['counts'][k] for k in ['train_pos','val_pos','test_pos']},
            'best_epoch':r['selection']['best_epoch'],'stop_epoch':r['selection']['trained_epochs'],
            **{k:r['test'][k] for k in ['auc','aupr','f1','precision','recall']},
            'mean_f1':r['test_probability_mean']['f1']})
    write_csv(out/'generalization.csv',rows)
    lines=['# CW-HGT grouped generalization','',
        'Seed 3047; 1:1 conditional negatives; validation-loss patience 20.','',
        '| Task/group | Train+ | Val+ | Test+ | AUC | AP | F1 validation | F1 probability mean |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        lines.append(f"| {r['task']}: {r['group']} | {r['train_pos']} | {r['val_pos']} | {r['test_pos']} | "
            f"{r['auc']:.4f} | {r['aupr']:.4f} | {r['f1']:.4f} | {r['mean_f1']:.4f} |")
    species=[r for r in rows if r['task']=='loso']
    if len(species)==8:
        aggregate={}
        for key in ['auc','aupr','f1','mean_f1']:
            aggregate[key+'_macro_mean']=float(np.mean([r[key] for r in species]))
            aggregate[key+'_positive_count_weighted_mean']=float(np.average([r[key] for r in species],weights=[r['test_pos'] for r in species]))
        (out/'species_aggregate.json').write_text(json.dumps(aggregate,indent=2))
        lines+=['','Species macro and positive-count-weighted means are in species_aggregate.json; no pooling of scores from differently trained folds.']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def cases(ds,split,record,out,membership):
    folder=out/record['artifact_folder']
    ck=torch.load(folder/'CW-HGT_best.pt',map_location='cpu',weights_only=True)
    cfg=RunConfig(**record['config']);cfg.epochs=0
    bundle=train_model(ds,cfg,ds.ls_pairs[split['train']],ds.ls_pairs[split['val']],split['val_neg'],
        train_neg=split['train_neg'],test_pairs=ds.ls_pairs[split['test']])
    bundle['model'].load_state_dict(ck['state_dict']);bundle['model'].eval()
    old=np.load(folder/'CW-HGT_predictions.npz')
    difference=0.
    for subset in ['val','test']:
        replay=score_pairs(ds,bundle,old[subset+'_pairs'])
        difference=max(difference,float(np.max(abs(replay-old[subset+'_scores']))))
    assert difference<=1e-6
    lnc_names,stress_names=ds.id_maps()
    pairs=np.array([(u,v) for v in sorted(split['heldout_nodes']) for u in range(ds.num_nodes['lnc'])])
    scores=score_pairs(ds,bundle,pairs)
    np.savez_compressed(out/'case_all_candidates.npz',pairs=pairs,scores=scores)
    all_rows=[];hidden=[];summary=[];top=[]
    for v in sorted(split['heldout_nodes']):
        idx=np.flatnonzero(pairs[:,1]==v);local=pairs[idx];values=scores[idx]
        ranks=rankdata(-values,method='average');order=np.lexsort((local[:,0],-values))
        truth=np.array([tuple(p) in ds.ls_set for p in local])
        for j,((u,_),score,rank,known) in enumerate(zip(local,values,ranks,truth)):
            row={'lnc_id':int(u),'lncRNA':lnc_names[int(u)],'species':membership[int(u)],
                'stress_id':int(v),'stress':stress_names[int(v)],'score':float(score),'rank_all_lnc':float(rank),
                'status':'hidden_known_association' if known else 'unobserved_candidate',
                'in_training_associations':False,'in_validation_associations':False}
            all_rows.append(row)
            if known:hidden.append(row)
        known_ranks=ranks[truth]
        summary.append({'stress':stress_names[int(v)],'hidden_known':int(truth.sum()),'candidates':len(local),
            'mean_reciprocal_rank_of_hidden_associations':float(np.mean(1/known_ranks)),
            'median_hidden_rank':float(np.median(known_ranks)),
            **{f'known_in_top{k}':int(truth[order[:k]].sum()) for k in [5,10,20]},
            **{f'recall_at{k}':float(truth[order[:k]].sum()/truth.sum()) for k in [5,10,20]}})
        for species in ['Arabidopsis thaliana','Oryza sativa']:
            if (stress_names[int(v)],species) not in [('Light','Arabidopsis thaliana'),('Salt','Arabidopsis thaliana'),
                    ('Drought','Oryza sativa'),('Salt','Oryza sativa')]:continue
            selected=[j for j in order if membership[int(local[j,0])]==species][:5]
            for position,j in enumerate(selected,1):
                row=next(r for r in all_rows if r['lnc_id']==int(local[j,0]) and r['stress_id']==int(v))
                top.append({'rank_within_species':position,**row,'external_validation':'not_claimed'})
    assert len(hidden)==103 and len(all_rows)==525 and len(top)==20
    write_csv(out/'case_all_candidates.csv',all_rows);write_csv(out/'case_hidden_recovery.csv',hidden)
    write_csv(out/'case_recovery_summary.csv',summary);write_csv(out/'case_top5_by_species.csv',top)
    (out/'case_protocol_verification.json').write_text(json.dumps({'status':'passed','hidden_associations':103,
        'training_associations':134,'validation_associations':15,'candidate_pairs':525,
        'held_stress_terms':['Salt','Drought','Light'],'replay_max_abs_difference':difference,
        'training_and_validation_exclude_all_target_stress_labels':True,
        'ranks':'average ranks for equal scores; top-k ties resolved by lncRNA id'},indent=2))


def verify(records,splits,out,ds):
    assert len(records)==11
    reference=np.load(out/records[0]['artifact_folder']/'CW-HGT_feature_views.npz')
    for r,s in zip(records,splits):
        verify_split(ds,s);folder=out/r['artifact_folder']
        h=list(csv.DictReader((folder/'CW-HGT_history.csv').open()))
        losses=np.array([float(x['validation_loss']) for x in h]);sel=r['selection']
        assert np.isfinite(losses).all() and np.argmin(losses)+1==sel['best_epoch']
        assert len(h)==sel['trained_epochs']==(sel['best_epoch']+20 if sel['patience_reached'] else 200)
        assert np.isclose(losses.min(),sel['restored_validation_loss'],rtol=1e-6,atol=1e-7)
        ck=torch.load(folder/'CW-HGT_best.pt',map_location='cpu',weights_only=True)
        assert ck['config']==r['config'] and ck['selection']==sel and ck['threshold']==r['threshold']
        z=np.load(folder/'CW-HGT_predictions.npz')
        for subset in ['val','test']:
            pos=ds.ls_pairs[s[subset]];neg=s[subset+'_neg']
            np.testing.assert_array_equal(z[subset+'_pairs'],np.concatenate([pos,neg]))
            np.testing.assert_array_equal(z[subset+'_labels'],np.r_[np.ones(len(pos)),np.zeros(len(neg))])
        assert best_threshold(z['val_labels'],z['val_scores'])[0]==r['threshold']
        for key,value in metrics_at(z['test_labels'],z['test_scores'],r['threshold']).items():assert np.isclose(value,r['test'][key],atol=1e-12)
        threshold=float(np.mean(z['test_scores'],dtype=np.float64));assert threshold==r['test_probability_mean_threshold']
        assert metrics_at(z['test_labels'],z['test_scores'],threshold)==r['test_probability_mean']
        views=np.load(folder/'CW-HGT_feature_views.npz')
        for key in reference.files:np.testing.assert_array_equal(views[key],reference[key])
        assert r['network_verification']['heldout_associations_absent_from_training_graph']
    report={'status':'passed','training_runs':11,'cold_node_splits':2,'species_folds':8,'case_training_runs':1,
        'group_disjoint_labels_including_training_negatives':True,'negative_pools_disjoint':True,
        'all_725_nodes_preserved_and_start_walks':True,'best_checkpoints_restored':True,
        'metrics_recomputed':True,'same_feature_views_all_runs':True}
    (out/'verification.json').write_text(json.dumps(report,indent=2));print('[verification] passed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--splits',required=True);p.add_argument('--out',required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args(REAL_ARGV[1:]);args.seed=3047;args.epochs=200;args.patience=20
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset();records,membership,_=build(ds,'./dataset')
    frozen=Path(args.splits)/'review_generalization_seed1000'
    if not (frozen/'manifest.json').exists():split_lib.save(records,ds.ls_pairs,args.splits,'review_generalization_seed1000')
    manifest,persisted=split_lib.load(args.splits,'review_generalization_seed1000')
    assert manifest['pairs_sha256']==split_lib.pairs_hash(ds.ls_pairs)
    for a,b in zip(records,persisted):
        for key in ['train','val','test','train_neg','val_neg','test_neg']:np.testing.assert_array_equal(a[key],b[key])
    details=[{k:v for k,v in r.items() if not isinstance(v,np.ndarray)} for r in records]
    (out/'split_details.json').write_text(json.dumps(details,indent=2))
    write_csv(out/'lnc_species.csv',[{'lnc_id':u,'species':s} for u,s in sorted(membership.items())])
    for r in records:print('[split]',r['protocol'],r['group'],r['n_train_pos'],r['n_val_pos'],r['n_test_pos'],flush=True)
    (out/'preflight.json').write_text(json.dumps({'status':'passed','splits':11,'all_252_pairs_assigned_to_species':True,
        'group_and_negative_pool_checks':True,'training_seed':3047,'partition_seed':1000},indent=2))
    if args.prepare_only:return
    results=[]
    for s in records:
        relative=f"{s['protocol']}/fold{s['fold']}";folder=out/relative;folder.mkdir(parents=True,exist_ok=True)
        print('[start]',s['protocol'],s['group'],flush=True)
        r=run_one(ds,s,'CW-HGT',args,folder,inspect_bundle=lambda b:inspect(ds,b,s))
        r['split']={k:s[k] for k in ['protocol','repeat','fold','group']};r['artifact_folder']=relative
        z=np.load(folder/'CW-HGT_predictions.npz');threshold=float(np.mean(z['test_scores'],dtype=np.float64))
        r['test_probability_mean_threshold']=threshold;r['test_probability_mean']=metrics_at(z['test_labels'],z['test_scores'],threshold)
        results.append(r);save(results,out);torch.cuda.empty_cache()
    cases(ds,records[-1],results[-1],out,membership)
    verify(results,records,out,ds)
    print((out/'SUMMARY.md').read_text(),flush=True)


if __name__=='__main__':main()
