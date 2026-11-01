"""Three prespecified seeds for the four core models on one frozen split."""
from pathlib import Path
import sys
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from experiments.cli import take_argv
REAL_ARGV = take_argv()
import argparse
import csv
import json
import shutil
import numpy as np
import torch
from experiments.data import load_dataset
from experiments import splits as split_lib
from experiments.run_fixed_811 import run_one, VARIANTS
from experiments.runner import metrics_at, best_threshold

SEEDS = (3047, 3048, 3049)
MODELS = tuple(VARIANTS)
SUFFIXES = ('_best.pt', '_predictions.npz', '_history.csv', '_feature_views.npz')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def save_tables(records, out):
    (out/'seed_repeats.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    rows = []
    for r in records:
        s, t = r['selection'], r['test']
        rows.append({'seed': r['seed'], 'model': r['config']['tag'], 'reused': r['reused'],
                     'best_epoch': s['best_epoch'], 'stop_epoch': s['trained_epochs'],
                     **{k: t[k] for k in ['auc','aupr','f1','precision','recall','accuracy']},
                     'validation_threshold': r['threshold'],
                     'mean_threshold': r['test_probability_mean_threshold'],
                     'mean_f1': r['test_probability_mean']['f1']})
    write_csv(out/'seed_repeats.csv', rows)
    aggregates = []
    for name in MODELS:
        group = [r for r in rows if r['model'] == name]
        if not group:
            continue
        a = {'model': name, 'n_seeds': len(group)}
        for metric in ['auc','aupr','f1','mean_f1']:
            values = [r[metric] for r in group]
            a[metric+'_mean'] = float(np.mean(values))
            a[metric+'_std'] = float(np.std(values, ddof=1)) if len(values)>1 else None
            a[metric+'_min'] = float(np.min(values))
            a[metric+'_max'] = float(np.max(values))
        aggregates.append(a)
    write_csv(out/'aggregate.csv', aggregates)
    if len(records) != 12:
        return
    index = {(r['seed'],r['model']):r for r in rows}
    paired = []
    for name in MODELS[1:]:
        a = {'comparison': 'CW-HGT minus '+name, 'n_seeds': 3}
        for metric in ['auc','aupr','f1','mean_f1']:
            delta = np.array([index[s,'CW-HGT'][metric]-index[s,name][metric] for s in SEEDS])
            a[metric+'_mean_difference'] = float(np.mean(delta))
            a[metric+'_std_difference'] = float(np.std(delta, ddof=1))
            a[metric+'_wins'] = int((delta>1e-12).sum())
            a[metric+'_ties'] = int((abs(delta)<=1e-12).sum())
            a[metric+'_losses'] = int((delta< -1e-12).sum())
            for seed, value in zip(SEEDS,delta): a[f'{metric}_difference_seed{seed}'] = float(value)
        paired.append(a)
    write_csv(out/'paired_differences.csv', paired)
    lines = ['# Core models: seeds 3047, 3048, 3049', '',
             'One frozen 8:1:1 split; sample standard deviation (ddof=1).', '',
             '| Model | AUC mean ± SD | AP mean ± SD | F1 validation threshold | F1 probability mean threshold |',
             '| --- | --- | --- | --- | --- |']
    for a in aggregates:
        cells = [f"{a[k+'_mean']:.4f} ± {a[k+'_std']:.4f}" for k in ['auc','aupr','f1','mean_f1']]
        lines.append('| '+a['model']+' | '+' | '.join(cells)+' |')
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def verify(records, out, ds, split, full):
    assert len(records)==12
    assert {(r['seed'],r['config']['tag']) for r in records} == {(s,m) for s in SEEDS for m in MODELS}
    assert sum(r['reused'] for r in records)==4
    originals = {r['config']['tag']:r for r in map(json.loads,(full/'core_models.jsonl').read_text().splitlines())}
    for seed in SEEDS:
        reference = None
        for r in [r for r in records if r['seed']==seed]:
            name = r['config']['tag']; folder=out/f'seed{seed}'
            expected = dict(originals[name]['config']); expected['seed_offset']=seed-3047
            assert r['config']==expected
            s=r['selection']; assert s['patience']==20 and s['min_delta']==0
            assert s['criterion']=='validation_composite_loss'
            with (folder/f'{name}_history.csv').open() as f: history=list(csv.DictReader(f))
            losses=np.array([float(x['validation_loss']) for x in history])
            assert np.isfinite(losses).all() and len(losses)==s['trained_epochs']
            assert int(np.argmin(losses))+1==s['best_epoch']
            assert np.isclose(losses.min(),s['restored_validation_loss'],rtol=1e-6,atol=1e-7)
            assert s['trained_epochs']==(s['best_epoch']+20 if s['patience_reached'] else 200)
            checkpoint=torch.load(folder/f'{name}_best.pt',map_location='cpu',weights_only=True)
            assert checkpoint['config']==r['config'] and checkpoint['selection']==s
            assert checkpoint['threshold']==r['threshold']
            z=np.load(folder/f'{name}_predictions.npz')
            for subset in ['val','test']:
                np.testing.assert_array_equal(z[subset+'_pairs'],np.concatenate([ds.ls_pairs[split[subset]],split[subset+'_neg'][:25]]))
                np.testing.assert_array_equal(z[subset+'_labels'],np.r_[np.ones(25),np.zeros(25)])
            assert best_threshold(z['val_labels'],z['val_scores'])[0]==r['threshold']
            for threshold, metric in [(r['threshold'],r['test']),
                    (r['test_probability_mean_threshold'],r['test_probability_mean'])]:
                for key,value in metrics_at(z['test_labels'],z['test_scores'],threshold).items():
                    assert np.isclose(value,metric[key],atol=1e-12)
            assert float(np.mean(z['test_scores'],dtype=np.float64))==r['test_probability_mean_threshold']
            views=np.load(folder/f'{name}_feature_views.npz')
            flags=np.random.RandomState(seed).randint(1,3,len(ds.adj))
            np.testing.assert_array_equal(views['contexts'],flags)
            np.testing.assert_array_equal(views['perturb_mask'],flags==1)
            for ntype,original in ds.features.items():
                np.testing.assert_array_equal(views[ntype+'_eval'],original.numpy())
            if reference is None: reference={k:views[k] for k in views.files}
            else:
                for key,value in reference.items():np.testing.assert_array_equal(views[key],value)
            assert r['leakage']['test_pairs_present_as_edge']==0
            if name!='HGT': assert r['walk_protocol']['n_starts']==725
            if r['reused']:
                for suffix in SUFFIXES:
                    assert (folder/(name+suffix)).read_bytes()==(full/(name+suffix)).read_bytes()
    report={'status':'passed','cells':12,'new_training_runs':8,'reused_runs':4,
            'seeds':list(SEEDS),'fixed_samples':True,'only_seed_offset_changes_in_config':True,
            'same_feature_views_within_seed':True,'u_generated_from_each_seed':True,
            'best_validation_checkpoint_restored':True,'both_threshold_metrics_recomputed':True,
            'reused_files_identical':True}
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print('[verification] '+json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--splits',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--full-results',required=True)
    args=p.parse_args(REAL_ARGV[1:]);args.epochs=200;args.patience=20
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    full=Path(args.full_results)
    (out/'protocol.json').write_text(json.dumps({'seeds':list(SEEDS),'split':'fixed_8_1_1_seed1000',
        'models':list(MODELS),'epochs':200,'patience':20,'std_ddof':1,
        'randomness':'existing seed_offset controls initialization, sampling, U and feature masking; shared within seed',
        'reused_seed':3047,'new_seeds':[3048,3049]},indent=2))
    ds=load_dataset();_,frozen=split_lib.load(args.splits,'fixed_8_1_1_seed1000');split=frozen[0]
    records=[]
    for seed in SEEDS:
        args.seed=seed
        folder=out/f'seed{seed}';folder.mkdir(exist_ok=True)
        if seed==3047:
            group=list(map(json.loads,(full/'core_models.jsonl').read_text().splitlines()))
            assert {r['config']['tag'] for r in group}==set(MODELS)
        else: group=[None]*len(MODELS)
        for name,r in zip(MODELS,group):
            if seed==3047:
                # Lookup by name rather than depending on source record order.
                r=next(item for item in group if item['config']['tag']==name)
                for suffix in SUFFIXES: shutil.copy2(full/(name+suffix),folder/(name+suffix))
            else:
                print(f'[start] seed={seed} model={name}',flush=True)
                r=run_one(ds,split,name,args,folder)
            r['seed']=seed;r['reused']=seed==3047
            z=np.load(folder/f'{name}_predictions.npz')
            threshold=float(np.mean(z['test_scores'],dtype=np.float64))
            r['test_probability_mean_threshold']=threshold
            r['test_probability_mean']=metrics_at(z['test_labels'],z['test_scores'],threshold)
            records.append(r);save_tables(records,out);torch.cuda.empty_cache()
    verify(records,out,ds,split,full)
    print((out/'SUMMARY.md').read_text(),flush=True)


if __name__=='__main__': main()
