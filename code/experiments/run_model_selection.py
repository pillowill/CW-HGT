"""Paired last-epoch versus validation-loss early stopping, patience 20.

Train one trajectory per fold. Freeze the early-stopping checkpoint at its
first stopping event, then continue to the fixed final epoch. Test data are
scored only after training, once for each predeclared selection policy.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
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


class ValidationObserver:
    def __init__(self, ds, positive, negative, patience):
        self.pos = pairs_graph(ds, positive).to(DEVICE)
        self.neg = pairs_graph(ds, negative).to(DEVICE)
        self.rule = EarlyStopping(patience)
        self.best_state = None
        self.history = []

    def __call__(self, model, epoch, adj, feats):
        training = model.training
        model.eval()
        with torch.no_grad():
            pos, neg, _ = model(adj, adj, feats, self.pos, self.neg, LS)
            loss = float(compute_loss(pos, neg).item())
        if self.rule.update(epoch, loss):
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
        self.history.append({'epoch': epoch, 'validation_loss': loss,
                             'best_epoch_before_stop': self.rule.best_epoch,
                             'stopped_epoch': self.rule.stopped_epoch})
        model.train(training)
        if epoch == 1 or epoch % 50 == 0:
            print(f'[epoch] {epoch} val_loss={loss:.6f} '
                  f'early_best={self.rule.best_epoch} stop={self.rule.stopped_epoch}', flush=True)


def evaluate_checkpoint(ds, bundle, val_pairs, val_neg, test_pairs, test_neg):
    model = bundle['model']
    model.eval()
    val_y = np.r_[np.ones(len(val_pairs)), np.zeros(len(val_neg))]
    val_scores = score_pairs(ds, bundle, np.concatenate([val_pairs, val_neg]))
    threshold, val_f1 = best_threshold(val_y, val_scores)
    test_y = np.r_[np.ones(len(test_pairs)), np.zeros(len(test_neg))]
    scores = score_pairs(ds, bundle, np.concatenate([test_pairs, test_neg]))
    return metrics_at(test_y, scores, threshold), threshold, val_f1, scores


def run_pair(ds, split, args, out):
    train, val, test = [ds.ls_pairs[split[k]] for k in ('train', 'val', 'test')]
    train_neg = split['train_neg'][:len(train)]
    val_neg = split['val_neg'][:len(val)]
    test_neg = split['test_neg'][:len(test)]
    cfg = RunConfig(tag='CW-HGT_selection', epochs=args.epochs,
                    walk_start_type='all', selection='greedy',
                    causal_mode='structural', subgraph_budget=0,
                    edge_weight_mode='none', multi_walk=1)
    observer = ValidationObserver(ds, val, val_neg, args.patience)
    bundle = train_model(ds, cfg, train, val, val_neg, train_neg=train_neg,
                         test_pairs=test, epoch_observer=observer)
    if observer.best_state is None:
        raise RuntimeError('No finite validation loss: early checkpoint unavailable')
    model = bundle['model']
    actual_starts = list(model.start_nodes)
    if actual_starts != list(range(ds.adj.shape[0])):
        raise AssertionError('Expected one walk starting at every graph node')
    graph = subgraph_report(model, ds, test, train, adj=bundle['adj'])
    label = f"{split['protocol']}_r{split['repeat']}_f{split['fold']}"
    records, predictions = [], {}
    for policy in ['last', 'early_stop20']:
        if policy == 'early_stop20':
            model.load_state_dict(observer.best_state)
        metrics, threshold, val_f1, scores = evaluate_checkpoint(
            ds, bundle, val, val_neg, test, test_neg)
        selected_epoch = args.epochs if policy == 'last' else observer.rule.best_epoch
        record = {
            'config': {**cfg.as_dict(), 'tag': f'CW-HGT_{policy}'},
            'split': {k: split[k] for k in ('protocol', 'repeat', 'fold')},
            'counts': {**bundle['counts'], 'test_pos': len(test), 'test_neg': len(test_neg)},
            'threshold': threshold, 'val_f1_at_threshold': val_f1,
            'test': metrics, 'leakage': bundle['leak'], 'subgraph': graph,
            'selection': {'policy': policy, 'criterion': 'validation_composite_loss',
                          'patience': args.patience, 'min_delta': 0.0,
                          'selected_epoch': selected_epoch,
                          'stopped_epoch': observer.rule.stopped_epoch or args.epochs,
                          'patience_reached': bool(observer.rule.stopped_epoch),
                          'early_best_loss': observer.rule.best_loss},
            'walk_protocol': {'start_type': 'all', 'n_starts': len(actual_starts),
                              'n_nodes': int(ds.adj.shape[0]),
                              'node_counts': ds.num_nodes},
            'seconds': round(time.time() - bundle['started'], 2),
        }
        records.append(record)
        predictions[policy] = scores
        print(f"[selection] {label} {policy} epoch={selected_epoch} "
              f"AUC={metrics['auc']:.4f} AUPR={metrics['aupr']:.4f} "
              f"F1={metrics['f1']:.4f}", flush=True)
    with (out / f'history_{label}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(observer.history[0]))
        writer.writeheader()
        writer.writerows(observer.history)
    np.savez_compressed(out / f'predictions_{label}.npz',
                        pairs=np.concatenate([test, test_neg]),
                        labels=np.r_[np.ones(len(test)), np.zeros(len(test_neg))],
                        **predictions)
    return records


def collect(out):
    records = []
    for f in sorted(out.glob('selection_*.jsonl')):
        records.extend(json.loads(line) for line in f.read_text(encoding='utf-8').splitlines()
                       if line.strip())
    keys = [(r['split']['protocol'], r['split']['repeat'], r['split']['fold'],
             r['selection']['policy']) for r in records]
    if len(keys) != len(set(keys)):
        raise RuntimeError('Duplicate fold/policy records; do not merge overlapping runs')
    lines = ['# Last epoch versus early stopping', '',
             'All graph nodes are walk starts; maximum 200 epochs; patience 20; '
             'strictly lower validation composite loss selects the early checkpoint. '
             'The early checkpoint is frozen at the first stopping event. '
             'Thresholds are selected separately on each checkpoint\'s validation scores.', '',
             '| Protocol | Policy | n | AUC mean ± SD | AUPR mean ± SD | F1 mean ± SD |',
             '| --- | --- | --- | --- | --- | --- |']
    for protocol in sorted({r['split']['protocol'] for r in records}):
        if protocol != sorted({r['split']['protocol'] for r in records})[0]:
            lines += ['', '| Protocol | Policy | n | AUC mean ± SD | AUPR mean ± SD | F1 mean ± SD |',
                      '| --- | --- | --- | --- | --- | --- |']
        for policy in ['last', 'early_stop20']:
            rs = [r for r in records if r['split']['protocol'] == protocol
                  and r['selection']['policy'] == policy]
            cells = []
            for metric in ['auc', 'aupr', 'f1']:
                values = np.array([r['test'][metric] for r in rs])
                cells.append(f'{values.mean():.4f} ± {values.std(ddof=1):.4f}'
                             if len(values) > 1 else f'{values[0]:.4f}')
            lines.append(f'| {protocol} | {policy} | {len(rs)} | ' + ' | '.join(cells) + ' |')
        mapping = {(r['split']['repeat'], r['split']['fold'], r['selection']['policy']): r
                   for r in records if r['split']['protocol'] == protocol}
        indices = sorted({(k[0], k[1]) for k in mapping})
        lines += ['', f'## {protocol}: paired early minus last', '']
        for metric in ['auc', 'aupr', 'f1']:
            differences = [mapping[(rep, fold, 'early_stop20')]['test'][metric]
                           - mapping[(rep, fold, 'last')]['test'][metric] for rep, fold in indices]
            lines.append(f'- {metric}: mean delta {np.mean(differences):+.4f}; '
                         f'early higher in {sum(d > 0 for d in differences)}/{len(differences)} folds.')
        early = [mapping[(rep, fold, 'early_stop20')]['selection'] for rep, fold in indices]
        lines.append('- Selected epochs: ' + ', '.join(str(r['selected_epoch']) for r in early))
        lines.append('- Stopping epochs: ' + ', '.join(str(r['stopped_epoch']) for r in early))
        lines.append('')
    lines += ['## Fold details', '',
              '| Protocol | Fold | Policy | Epoch | AUC | AUPR | F1 |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for r in sorted(records, key=lambda r: (r['split']['protocol'], r['split']['fold'],
                                           r['selection']['policy'])):
        s, t = r['selection'], r['test']
        lines.append(f"| {r['split']['protocol']} | {r['split']['fold']} | {s['policy']} | "
                     f"{s['selected_epoch']} | {t['auc']:.4f} | {t['aupr']:.4f} | {t['f1']:.4f} |")
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_records(records, str(out), 'model_selection_combined')
    print('\n'.join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--protocols', nargs='+', default=['A', 'B'])
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--fold-start', type=int, default=0)
    p.add_argument('--fold-stop', type=int, default=10)
    p.add_argument('--collect', action='store_true')
    args = p.parse_args(REAL_ARGV[1:])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect(out)
        return
    ds = load_dataset()
    print('[protocol] all-node starts; dataset node counts:', ds.num_nodes, flush=True)
    snapshot = {'dataset': ds.summary(), 'epochs': args.epochs, 'patience': args.patience,
                'selection_metric': 'validation_composite_loss', 'source_sha256': {}}
    snapshot['dataset']['edge_counts'] = {
        '/'.join(k): v for k, v in snapshot['dataset']['edge_counts'].items()}
    for name in ['CW_GNN.py', 'CausalWalk.py', 'causal_core.py', 'GNNs.py',
                 'experiments/runner.py', 'experiments/splits.py',
                 'experiments/run_model_selection.py']:
        snapshot['source_sha256'][name] = hashlib.sha256((CODE_DIR / name).read_bytes()).hexdigest()
    (out / 'protocol.json').write_text(json.dumps(snapshot, indent=2), encoding='utf-8')
    for protocol in args.protocols:
        if protocol == 'A':
            folds = split_lib.ensure(args.splits, 'A_1x10fold', ds.ls_pairs,
                                     split_lib.build_protocol_a,
                                     n_lnc=ds.num_nodes['lnc'], n_stress=ds.num_nodes['stress'],
                                     n_repeats=1, k_folds=10)
            folds = [f for f in folds if args.fold_start <= f['fold'] < args.fold_stop]
        elif protocol == 'B':
            folds = split_lib.ensure(args.splits, 'B_independent_final', ds.ls_pairs,
                                     split_lib.build_protocol_b_final,
                                     n_lnc=ds.num_nodes['lnc'], n_stress=ds.num_nodes['stress'])
        else:
            raise ValueError(protocol)
        records = []
        for split in folds:
            records.extend(run_pair(ds, split, args, out))
            write_records(records, str(out),
                          f'selection_{protocol}_{args.fold_start}_{args.fold_stop}')


if __name__ == '__main__':
    main()
