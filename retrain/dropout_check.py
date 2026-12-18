"""Paired CW-HGT sensitivity check; never write to the paper prediction folders."""
import argparse
from functools import partial
from runner import root, setup, run, tr, seeds, ProcessPoolExecutor, torch, json
from extended_report import standard, metrics, groups, sp, np, pd, signed_rank

out = root/'dropout01'
folders = {.1:out, .3:root/'dropout03', .5:root}
splits = ['primary'] + [f'cv/{i:02}' for i in range(1,11)]
jobs = [('CW', seed, split) for split in splits for seed in seeds]


def variant(arm, seed, split, *, rate=.1):
    m, data, z, features, init = setup(arm, seed, split)
    layers = m.hgts.gcs
    assert len(layers)==5 and all(layer.drop.p==.5 for layer in layers)
    for layer in layers:
        layer.drop.p = rate
    assert [x.p for x in m.modules() if isinstance(x,torch.nn.Dropout)] == [rate]*5+[.1]
    neg = 'A0' if split=='primary' else 'A2'
    return m,data,z,features,init,neg,tr.loss


def fit(job, *, rate):
    if rate not in (.1,.3):
        raise ValueError('The baseline folder is read-only')
    run(job,partial(variant,rate=rate),output_root=folders[rate])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rate',type=float,choices=[.1,.3],default=.1)
    rate=parser.parse_args().rate
    variant(*jobs[0],rate=rate)
    with ProcessPoolExecutor(max_workers=11) as pool:
        list(pool.map(partial(fit,rate=rate),jobs))
