"""Core four-model comparison on the frozen 8:1:1 split, with actual stopping."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from experiments.cli import take_argv
REAL_ARGV = take_argv()

import numpy as np
import torch
from experiments import splits as split_lib
from experiments.data import load_dataset, LS
from experiments.early_stopping import EarlyStopping
from experiments.runner import (RunConfig, DEVICE, train_model, pairs_graph,
                                score_pairs, metrics_at, best_threshold,
                                subgraph_report, write_records)
from new_main import compute_loss

VARIANTS = {'CW-HGT': 'CW', 'HGT': None, 'RW-HGT': 'RW', 'N2VRW-HGT': 'N2VRW'}


class StoppingObserver:
    def __init__(self, ds, positive, negative, patience):
        self.pos = pairs_graph(ds, positive).to(DEVICE)
        self.neg = pairs_graph(ds, negative).to(DEVICE)
        self.rule = EarlyStopping(patience)
        self.best_state = None
        self.history = []

    def __call__(self, model, epoch, adj, feats):
        was_training = model.training
        model.eval()
        with torch.no_grad():
            pos, neg, _ = model(adj, adj, feats, self.pos, self.neg, LS)
            loss = float(compute_loss(pos, neg).item())
        if self.rule.update(epoch, loss):
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
        self.history.append({'epoch': epoch, 'validation_loss': loss,
                             'best_epoch': self.rule.best_epoch})
        model.train(was_training)
        if epoch == 1 or epoch % 10 == 0 or self.rule.stopped_epoch:
            print(f'[epoch] {epoch} val_loss={loss:.6f} '
                  f'best={self.rule.best_epoch} stop={self.rule.stopped_epoch}', flush=True)
        return not bool(self.rule.stopped_epoch)


def run_one(ds, split, name, args, out, base_hg=None, inspect_bundle=None):
    train, val, test = [ds.ls_pairs[split[k]] for k in ['train', 'val', 'test']]
    train_ratio = getattr(args, 'train_neg_ratio', 1)
    train_neg = split['train_neg'][:len(train) * train_ratio]
    if len(train_neg) != len(train) * train_ratio:
        raise ValueError('Frozen training negative pool is too small')
    val_neg = split['val_neg'][:len(val)]
    test_neg = split['test_neg'][:len(test)]
    cfg = RunConfig(tag=name, walk_type=VARIANTS[name], epochs=args.epochs,
                    causal_mode='perturb', perturb_mode='dropout',
                    perturb_drop_rate=0.3,
                    walk_start_type='all', selection='greedy',
                    multi_walk=getattr(args, 'multi_walk', 1), subgraph_budget=0, edge_weight_mode='none',
                    seed_offset=getattr(args, 'seed', 3047) - 3047,
                    neg_ratio=train_ratio)
    observer = StoppingObserver(ds, val, val_neg, args.patience)
    bundle = train_model(ds, cfg, train, val, val_neg, train_neg=train_neg,
                         test_pairs=test, epoch_observer=observer, base_hg=base_hg)
    if observer.best_state is None:
        raise RuntimeError('No finite validation checkpoint')
    model = bundle['model']
    model.load_state_dict(observer.best_state)
    model.eval()
    with torch.no_grad():
        vp, vn, _ = model(bundle['adj'], bundle['adj'], bundle['feats'],
                          observer.pos, observer.neg, LS)
        restored_loss = float(compute_loss(vp, vn).item())
    if not np.isclose(restored_loss, observer.rule.best_loss, rtol=1e-6, atol=1e-7):
        raise AssertionError('Restored model does not reproduce its best validation loss')
    if name != 'HGT':
        assert model.start_nodes == list(range(ds.adj.shape[0]))
    val_scores = score_pairs(ds, bundle, np.concatenate([val, val_neg]))
    val_labels = np.r_[np.ones(len(val)), np.zeros(len(val_neg))]
    threshold, val_f1 = best_threshold(val_labels, val_scores)
    test_scores = score_pairs(ds, bundle, np.concatenate([test, test_neg]))
    test_labels = np.r_[np.ones(len(test)), np.zeros(len(test_neg))]
    metrics = metrics_at(test_labels, test_scores, threshold)
    graph = subgraph_report(model, ds, test, train, adj=bundle['adj'])
    feature_arrays = {'contexts': bundle['contexts'],
                      'perturb_mask': bundle['perturb_mask']}
    feature_protocol = {'context': 'binary_perturbation_indicator',
                        'u1_nodes': int((bundle['contexts'] == 1).sum()),
                        'u2_nodes': int((bundle['contexts'] == 2).sum()),
                        'training': 'fixed_30_percent_feature_mask_on_u1',
                        'validation_and_test': 'original_features', 'by_type': {}}
    for ntype, original in ds.features.items():
        begin, end = ds.block[ntype]
        mask = bundle['perturb_mask'][begin:end]
        train_x, eval_x = bundle['train_feats'][ntype], bundle['feats'][ntype]
        assert torch.equal(eval_x, original), 'Evaluation features were perturbed'
        assert torch.equal(train_x[~mask], original[~mask]), 'U=2 features were changed'
        changed = train_x != original
        assert not bool(changed[~mask].any())
        feature_protocol['by_type'][ntype] = {
            'u1_nodes': int(mask.sum()),
            'changed_nodes': int(changed.any(dim=1).sum()),
            'changed_entries': int(changed.sum()),
            'evaluation_matches_original': True, 'u2_unchanged': True}
        feature_arrays[ntype+'_train'] = train_x.numpy()
        feature_arrays[ntype+'_eval'] = eval_x.numpy()
    np.savez_compressed(out/f'{name}_feature_views.npz', **feature_arrays)
    selection = {'criterion': 'validation_composite_loss', 'patience': args.patience,
                 'min_delta': 0.0, 'best_epoch': observer.rule.best_epoch,
                 'trained_epochs': len(bundle['losses']),
                 'patience_reached': bool(observer.rule.stopped_epoch),
                 'best_validation_loss': observer.rule.best_loss,
                 'restored_validation_loss': restored_loss}
    record = {'config': cfg.as_dict(), 'split': {'protocol': 'fixed_8_1_1',
              'repeat': 0, 'fold': 0}, 'counts': {**bundle['counts'],
              'test_pos': len(test), 'test_neg': len(test_neg)},
              'threshold': threshold, 'val_f1_at_threshold': val_f1, 'test': metrics,
              'selection': selection, 'leakage': bundle['leak'], 'subgraph': graph,
              'feature_protocol': feature_protocol,
              'walk_protocol': {'start_type': 'all', 'n_nodes': int(ds.adj.shape[0]),
                                'n_starts': len(model.start_nodes) if name != 'HGT' else 0},
              'seconds': round(time.time() - bundle['started'], 2)}
    if inspect_bundle is not None:
        record['network_verification'] = inspect_bundle(bundle)
    torch.save({'state_dict': observer.best_state, 'config': cfg.as_dict(),
                'selection': selection, 'threshold': threshold,
                'feature_protocol': feature_protocol}, out/f'{name}_best.pt')
    np.savez_compressed(out/f'{name}_predictions.npz',
                        val_pairs=np.concatenate([val, val_neg]), val_labels=val_labels,
                        val_scores=val_scores, test_pairs=np.concatenate([test, test_neg]),
                        test_labels=test_labels, test_scores=test_scores)
    with (out/f'{name}_history.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(observer.history[0]))
        w.writeheader(); w.writerows(observer.history)
    print(f'[result] {name} best={selection["best_epoch"]} '
          f'stopped={selection["trained_epochs"]} AUC={metrics["auc"]:.4f} '
          f'AUPR={metrics["aupr"]:.4f} F1={metrics["f1"]:.4f}', flush=True)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--models', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=3047)
    p.add_argument('--train-neg-ratio', type=int, choices=[1, 5, 10], default=1)
    args = p.parse_args(REAL_ARGV[1:])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset()
    split = split_lib.ensure(args.splits, 'fixed_8_1_1_seed1000', ds.ls_pairs,
                             split_lib.build_fixed_811, n_lnc=ds.num_nodes['lnc'],
                             n_stress=ds.num_nodes['stress'], seed=1000)[0]
    all_sets = []
    for k in ['train', 'val', 'test']:
        all_sets.append(set(map(tuple, ds.ls_pairs[split[k]].tolist())))
        all_sets.append(set(map(tuple, split[k+'_neg'].tolist())))
    for i, a in enumerate(all_sets):
        for b in all_sets[i+1:]:
            assert not a & b, 'Sample pools overlap'
    sources = {}
    for f in sorted(CODE_DIR.rglob('*.py')):
        if '__pycache__' not in f.parts:
            sources[str(f.relative_to(CODE_DIR))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(sources, indent=2))
    records = []
    for name in args.models:
        records.append(run_one(ds, split, name, args, out))
        write_records(records, str(out), 'core_models')
    lines = ['# Fixed 8:1:1 split with validation-loss early stopping', '',
             '202/25/25 positive pairs and equal numbers of sampled negatives. '
             'Patience 20, maximum 200 epochs, restore best validation checkpoint. '
             'Binary perturbation U; fixed 30% feature masking on U=1 during '
             'training only; original features for validation and test. '
             'One fixed split and one training seed per model; no error bars.', '',
             '| Model | Best epoch | Stop epoch | AUC | AUPR | F1 | Precision | Recall |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in records:
        t,s=r['test'],r['selection']
        lines.append(f"| {r['config']['tag']} | {s['best_epoch']} | {s['trained_epochs']} | "
                     f"{t['auc']:.4f} | {t['aupr']:.4f} | {t['f1']:.4f} | "
                     f"{t['precision']:.4f} | {t['recall']:.4f} |")
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
