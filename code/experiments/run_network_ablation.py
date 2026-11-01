"""Original five LMS ablations crossed with CW/RW/Node2Vec on frozen 8:1:1."""
from pathlib import Path
import sys
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from experiments.cli import take_argv
REAL_ARGV = take_argv()
import argparse
import csv
import hashlib
import json
import shutil
import numpy as np
import torch
from experiments.data import load_dataset
from experiments import splits as split_lib
from experiments.run_fixed_811 import run_one, VARIANTS
from experiments.runner import RunConfig,train_model,metrics_at
from experiments.network_ablation import REMOVED,remove_relation,inspect_graphs

MODELS = ['CW-HGT','RW-HGT','N2VRW-HGT']
CONDITIONS = ['wo_LL','wo_LM','wo_MS','wo_MM','wo_SS']


def save_tables(records,out):
    (out/'network_ablation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    rows=[]
    for r in records:
        rows.append({'network':r['network_condition'],'model':r['config']['tag'],
                     'reused':r.get('reused',False),'best_epoch':r['selection']['best_epoch'],
                     'stop_epoch':r['selection']['trained_epochs'],
                     **{k:r['test'][k] for k in ['auc','aupr','f1','precision','recall','accuracy']},
                     'validation_f1_threshold':r['threshold'],
                     'mean_threshold':r['test_probability_mean_threshold'],
                     'mean_f1':r['test_probability_mean']['f1'],
                     'mean_precision':r['test_probability_mean']['precision'],
                     'mean_recall':r['test_probability_mean']['recall']})
    with (out/'network_ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# LMS relation ablation x walk strategy','',
           'One frozen 8:1:1 split, seed 3047; validation-loss patience 20. '
           'Full-LMS rows are reused, all other rows are new training runs.','']
    for label,key in [('AUC','auc'),('AP','aupr'),('F1: validation-selected threshold','f1'),
                      ('F1: test probability mean threshold','mean_f1')]:
        lines += ['## '+label,'','| Network | CW | RW | Node2Vec |',
                  '| --- | --- | --- | --- |']
        for cond in ['full',*CONDITIONS]:
            lookup={r['model']:r for r in rows if r['network']==cond}
            cells=[f"{lookup[m][key]:.4f}" if m in lookup else '-' for m in MODELS]
            lines.append('| '+cond+' | '+' | '.join(cells)+' |')
        lines.append('')
    (out/'SUMMARY.md').write_text('\n'.join(lines))


def with_mean_metrics(record,prediction_file):
    z=np.load(prediction_file)
    t=float(np.mean(z['test_scores'],dtype=np.float64))
    record['test_probability_mean_threshold']=t
    record['test_probability_mean']=metrics_at(z['test_labels'],z['test_scores'],t)
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--splits',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--full-results',required=True)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--patience',type=int,default=20)
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args(REAL_ARGV[1:])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset()
    _,frozen=split_lib.load(args.splits,'fixed_8_1_1_seed1000')
    split=frozen[0]
    sources={str(f.relative_to(CODE)):hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(CODE.rglob('*.py')) if '__pycache__' not in f.parts}
    (out/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    if args.preflight:
        checks=[]
        for condition in CONDITIONS:
            graph=remove_relation(ds.hg,condition)
            for name in MODELS:
                cfg=RunConfig(tag=name,walk_type=VARIANTS[name],epochs=0,
                              causal_mode='perturb',perturb_mode='dropout',
                              perturb_drop_rate=.3,walk_start_type='all')
                bundle=train_model(ds,cfg,ds.ls_pairs[split['train']],ds.ls_pairs[split['val']],
                                   split['val_neg'][:25],train_neg=split['train_neg'][:202],
                                   test_pairs=ds.ls_pairs[split['test']],base_hg=graph)
                assert bundle['losses']==[]
                checks.append({'model':name,**inspect_graphs(ds,bundle,condition)})
                del bundle
                torch.cuda.empty_cache()
        (out/'preflight.json').write_text(json.dumps({'optimizer_steps':0,'checks':checks},indent=2))
        print('[preflight] 15 zero-update forward/graph checks passed',flush=True)
        return
    full=Path(args.full_results)
    records=[]
    for r in map(json.loads,(full/'core_models.jsonl').read_text().splitlines()):
        name=r['config']['tag']
        if name not in MODELS:continue
        assert r['selection']['patience']==args.patience and r['config']['epochs']==args.epochs
        z=np.load(full/f'{name}_predictions.npz')
        for subset in ['val','test']:
            np.testing.assert_array_equal(z[subset+'_pairs'],np.concatenate([
                ds.ls_pairs[split[subset]],split[subset+'_neg'][:25]]))
        r['network_condition']='full';r['reused']=True;r['reused_source']=str(full)
        folder=out/'full';folder.mkdir(exist_ok=True)
        for suffix in ['_best.pt','_predictions.npz','_history.csv','_feature_views.npz']:
            shutil.copy2(full/(name+suffix),folder/(name+suffix))
        records.append(with_mean_metrics(r,folder/f'{name}_predictions.npz'))
    assert len(records)==3
    save_tables(records,out)
    for condition in CONDITIONS:
        graph=remove_relation(ds.hg,condition)
        folder=out/condition;folder.mkdir(exist_ok=True)
        for name in MODELS:
            print(f'[start] {condition} {name}',flush=True)
            r=run_one(ds,split,name,args,folder,base_hg=graph,
                      inspect_bundle=lambda b:inspect_graphs(ds,b,condition,folder/f'{name}_walks.npz'))
            r['network_condition']=condition;r['reused']=False
            records.append(with_mean_metrics(r,folder/f'{name}_predictions.npz'))
            save_tables(records,out)
            torch.cuda.empty_cache()
    print((out/'SUMMARY.md').read_text(),flush=True)


if __name__=='__main__':main()
