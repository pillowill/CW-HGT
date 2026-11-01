"""Requested walk-model negative-ratio analysis on the frozen 8:1:1 split."""
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from experiments.cli import take_argv
REAL_ARGV=take_argv()
import argparse
import csv
import json
import shutil
import numpy as np
import torch
from experiments.data import load_dataset
from experiments import splits as split_lib
from experiments.run_fixed_811 import run_one
from experiments.runner import RunConfig,train_model,score_pairs,metrics_at,best_threshold

SEEDS=(3047,3048,3049)
RATIOS=(1,5,10)
SUFFIXES=('_best.pt','_predictions.npz','_history.csv','_feature_views.npz')


def mean_metrics(y,scores):
    threshold=float(np.mean(scores,dtype=np.float64))
    return threshold,metrics_at(y,scores,threshold)


def save(records,out):
    (out/'ratio_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    rows=[]
    for r in records:
        rows.append({'analysis':r['analysis'],'seed':r['seed'],'train_ratio':r['train_ratio'],
            'test_ratio':r['test_ratio'],'reused':r['reused'],
            **{k:r['test'][k] for k in ['auc','aupr','f1','precision','recall','accuracy']},
            'validation_threshold':r['threshold'],
            'mean_threshold':r['test_probability_mean_threshold'],
            'mean_f1':r['test_probability_mean']['f1'],
            'best_epoch':r['selection']['best_epoch'],'stop_epoch':r['selection']['trained_epochs']})
    with (out/'ratio_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if len(records)!=18:return
    aggregates=[];lines=['# '+records[0]['config']['tag']+': negative-ratio sensitivity','',
        'Fixed 8:1:1 split, seeds 3047/3048/3049. Mean ± sample SD (ddof=1).','']
    for analysis,title in [('training','Training ratio; validation/test fixed at 1:1'),
                           ('evaluation','Test ratio; training/validation fixed at 1:1')]:
        lines += ['## '+title,'','| Ratio | AUC | AP | F1 validation threshold | F1 probability mean threshold |',
                  '| --- | --- | --- | --- | --- |']
        for ratio in RATIOS:
            group=[r for r in rows if r['analysis']==analysis and r['train_ratio' if analysis=='training' else 'test_ratio']==ratio]
            assert len(group)==3
            a={'analysis':analysis,'ratio':ratio,'n_seeds':3}
            cells=[]
            for metric in ['auc','aupr','f1','mean_f1']:
                values=[r[metric] for r in group]
                a[metric+'_mean']=float(np.mean(values));a[metric+'_std']=float(np.std(values,ddof=1))
                cells.append(f"{a[metric+'_mean']:.4f} ± {a[metric+'_std']:.4f}")
            aggregates.append(a)
            lines.append('| 1:'+str(ratio)+' | '+' | '.join(cells)+' |')
        lines.append('')
    with (out/'aggregate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregates[0]));w.writeheader();w.writerows(aggregates)
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def verify(records,out,ds,split,source,model='CW-HGT'):
    train=[r for r in records if r['analysis']=='training']
    evals=[r for r in records if r['analysis']=='evaluation']
    assert len(train)==9 and len(evals)==9 and sum(not r['reused'] for r in train)==6
    original={r['seed']:r for r in map(json.loads,(source/'seed_repeats.jsonl').read_text().splitlines()) if r['config']['tag']==model}
    checks=[]
    for r in train:
        seed,ratio=r['seed'],r['train_ratio'];folder=out/f'train{ratio}'/f'seed{seed}'
        expected=dict(original[seed]['config']);expected['neg_ratio']=ratio
        assert r['config']==expected
        assert r['counts']['train_neg']==202*ratio and r['counts']['train_pos']==202
        s=r['selection'];assert s['patience']==20 and s['min_delta']==0
        with (folder/f'{model}_history.csv').open() as f:h=list(csv.DictReader(f))
        losses=np.array([float(x['validation_loss']) for x in h])
        assert np.isfinite(losses).all() and len(losses)==s['trained_epochs']
        assert int(np.argmin(losses))+1==s['best_epoch']
        assert s['trained_epochs']==(s['best_epoch']+20 if s['patience_reached'] else 200)
        assert np.isclose(losses.min(),s['restored_validation_loss'],rtol=1e-6,atol=1e-7)
        ck=torch.load(folder/f'{model}_best.pt',map_location='cpu',weights_only=True)
        assert ck['config']==r['config'] and ck['selection']==s and ck['threshold']==r['threshold']
        z=np.load(folder/f'{model}_predictions.npz')
        for subset in ['val','test']:
            np.testing.assert_array_equal(z[subset+'_pairs'],np.concatenate([ds.ls_pairs[split[subset]],split[subset+'_neg'][:25]]))
            np.testing.assert_array_equal(z[subset+'_labels'],np.r_[np.ones(25),np.zeros(25)])
        assert best_threshold(z['val_labels'],z['val_scores'])[0]==r['threshold']
        for key,value in metrics_at(z['test_labels'],z['test_scores'],r['threshold']).items():
            assert np.isclose(value,r['test'][key],atol=1e-12)
        t,m=mean_metrics(z['test_labels'],z['test_scores'])
        assert t==r['test_probability_mean_threshold'] and m==r['test_probability_mean']
        reference=np.load(source/f'seed{seed}'/f'{model}_feature_views.npz')
        views=np.load(folder/f'{model}_feature_views.npz')
        for key in reference.files:np.testing.assert_array_equal(views[key],reference[key])
        assert r['leakage']['test_pairs_present_as_edge']==0 and r['walk_protocol']['n_starts']==725
        if ratio==1:
            for suffix in SUFFIXES:assert (folder/(model+suffix)).read_bytes()==(source/f'seed{seed}'/(model+suffix)).read_bytes()
        checks.append({'seed':seed,'train_ratio':ratio,'best_epoch':s['best_epoch'],'stop_epoch':s['trained_epochs']})
    for r in evals:
        z=np.load(out/'evaluation'/f"seed{r['seed']}_scores.npz")
        n=25*(1+r['test_ratio']);y=np.r_[np.ones(25),np.zeros(25*r['test_ratio'])]
        np.testing.assert_array_equal(z['pairs'][:n],np.concatenate([ds.ls_pairs[split['test']],split['test_neg'][:25*r['test_ratio']]]))
        for key,value in metrics_at(y,z['scores'][:n],r['threshold']).items():assert np.isclose(value,r['test'][key],atol=1e-12)
        t,m=mean_metrics(y,z['scores'][:n]);assert t==r['test_probability_mean_threshold'] and m==r['test_probability_mean']
        assert r['replay_max_abs_difference']<=1e-6
    report={'status':'passed','model':model,'new_training_runs':6,'reused_training_runs':3,
        'evaluation_forward_only_replays':3,'table_rows':18,'fixed_nested_negative_pools':True,
        'same_positive_split':True,'same_features_within_seed':True,
        'only_training_negative_ratio_changes':True,'validation_threshold_frozen_across_test_ratios':True,
        'best_checkpoints_and_both_threshold_metrics_checked':True,'checks':checks}
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print('[verification] passed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--splits',required=True)
    p.add_argument('--out',required=True);p.add_argument('--source-results',required=True)
    p.add_argument('--model',choices=['CW-HGT','RW-HGT','N2VRW-HGT'],default='CW-HGT')
    args=p.parse_args(REAL_ARGV[1:]);args.epochs=200;args.patience=20
    model=args.model
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);source=Path(args.source_results)
    (out/'protocol.json').write_text(json.dumps({'seeds':SEEDS,'ratios':RATIOS,'model':model,
        'split':'fixed_8_1_1_seed1000','training_sweep':'validation/test 1:1',
        'evaluation_sweep':'training/validation 1:1; restore saved checkpoints; zero updates',
        'epochs':200,'patience':20,'std_ddof':1},indent=2))
    ds=load_dataset();_,frozen=split_lib.load(args.splits,'fixed_8_1_1_seed1000');split=frozen[0]
    pools=[set(map(tuple,ds.ls_pairs[split[k]])) for k in ['train','val','test']]
    pools += [set(map(tuple,split[k+'_neg'])) for k in ['train','val','test']]
    assert all(not a&b for i,a in enumerate(pools) for b in pools[i+1:])
    assert len(pools[3])==2020 and len(pools[4])==25 and len(pools[5])==250
    originals={r['seed']:r for r in map(json.loads,(source/'seed_repeats.jsonl').read_text().splitlines()) if r['config']['tag']==model}
    records=[]
    for seed in SEEDS:
        args.seed=seed
        for ratio in RATIOS:
            args.train_neg_ratio=ratio;folder=out/f'train{ratio}'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
            if ratio==1:
                r=dict(originals[seed])
                for suffix in SUFFIXES:shutil.copy2(source/f'seed{seed}'/(model+suffix),folder/(model+suffix))
            else:
                print(f'[start] model={model} seed={seed} training_ratio=1:{ratio}',flush=True)
                r=run_one(ds,split,model,args,folder)
            z=np.load(folder/f'{model}_predictions.npz')
            t,m=mean_metrics(z['test_labels'],z['test_scores'])
            r.update(analysis='training',seed=seed,train_ratio=ratio,test_ratio=1,reused=ratio==1,
                     test_probability_mean_threshold=t,test_probability_mean=m)
            records.append(r);save(records,out);torch.cuda.empty_cache()
    evaluation=out/'evaluation';evaluation.mkdir(exist_ok=True)
    for seed in SEEDS:
        origin=originals[seed]
        checkpoint=torch.load(source/f'seed{seed}'/f'{model}_best.pt',map_location='cpu',weights_only=True)
        cfg=RunConfig(**origin['config']);cfg.epochs=0
        bundle=train_model(ds,cfg,ds.ls_pairs[split['train']],ds.ls_pairs[split['val']],split['val_neg'],
            train_neg=split['train_neg'][:202],test_pairs=ds.ls_pairs[split['test']])
        bundle['model'].load_state_dict(checkpoint['state_dict']);bundle['model'].eval()
        pairs=np.concatenate([ds.ls_pairs[split['test']],split['test_neg']])
        scores=score_pairs(ds,bundle,pairs)
        old=np.load(source/f'seed{seed}'/f'{model}_predictions.npz')
        val_scores=score_pairs(ds,bundle,old['val_pairs'])
        np.testing.assert_allclose(scores[:50],old['test_scores'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(val_scores,old['val_scores'],rtol=0,atol=1e-6)
        difference=float(max(np.max(abs(scores[:50]-old['test_scores'])),np.max(abs(val_scores-old['val_scores']))))
        np.savez_compressed(evaluation/f'seed{seed}_scores.npz',pairs=pairs,scores=scores,val_scores=val_scores)
        for ratio in RATIOS:
            n=25*(1+ratio);y=np.r_[np.ones(25),np.zeros(25*ratio)];t,m=mean_metrics(y,scores[:n])
            r={'analysis':'evaluation','seed':seed,'train_ratio':1,'test_ratio':ratio,'reused':True,
                'config':origin['config'],'selection':origin['selection'],'threshold':origin['threshold'],
                'test':metrics_at(y,scores[:n],origin['threshold']),
                'test_probability_mean_threshold':t,'test_probability_mean':m,
                'replay_max_abs_difference':difference,'test_pos':25,'test_neg':25*ratio}
            records.append(r);save(records,out)
        del bundle;torch.cuda.empty_cache()
        print(f'[evaluation] seed={seed} max_replay_difference={difference}',flush=True)
    verify(records,out,ds,split,source,model)
    print((out/'SUMMARY.md').read_text(),flush=True)


if __name__=='__main__':main()
