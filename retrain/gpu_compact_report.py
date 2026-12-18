"""Check hardware, initialization, masks, labels, checkpoints and all reported metrics."""
import json
from gpu_compact import variants,make,out,root,seeds,splits
from compact_report import replay,pd,np,signed_rank
from itertools import combinations

sizes=pd.read_csv(root/'compact/parameters.csv').set_index('model')
params=pd.DataFrame([dict(model=k,base=b,dropout=p,**sizes.loc[b].to_dict()) for k,(b,p) in variants.items()]).set_index('model')

def verify(split,seed,selected=params):
    for key in selected.index:
        b,p=variants[key]
        r=json.loads((out/split/f'{key}_{seed}/run.json').read_text())
        ref=json.loads(((root if b=='CW' else root/'compact')/split/f'{b}_{seed}/run.json').read_text())
        for k in ('init','edge_counts','neg','seed','split'): assert r[k]==ref[k]
        assert r['dropout']==[p]*int(selected.at[key,'layers'])
    return list(replay(seed,split,selected,gpu_dir=out,make=make))

if __name__=='__main__':
    rows=[]
    for split in splits:
        for seed in seeds:rows.extend(verify(split,seed))
        print('verified',split,len(rows),flush=True)
    raw=pd.DataFrame(rows)
    assert len(raw)==330 and not raw.duplicated(['split','model','seed']).any() and not raw.isna().any().any()
    raw.to_csv(out/'runs.csv',index=False)
    folds=raw.query('split!="primary"').drop(columns='seed').groupby(['split','model']).mean()
    folds.to_csv(out/'folds.csv')
    tables=[];pairs=[]
    for group,df in [('primary',raw.query('split=="primary"').drop(columns='split').set_index(['seed','model'])),('cv',folds)]:
        means=df.groupby('model').mean();sd=df.groupby('model').std().add_suffix('_sd')
        table=params.join(means).join(sd);table.insert(0,'group',group);tables.append(table)
        print(group,table[['parameters','validation_loss','best_epoch','auc','ap','f1','fixed','fixed_ap','species','degree']].round(5).to_string())
        for metric in df.columns:
            values=df[metric].unstack('model')
            for a,b in combinations(variants,2):
                if variants[a][0]!=variants[b][0] and b!='CW_p5':continue
                diff=(values[a]-values[b]).round(12)
                pairs.append(dict(group=group,model=a,reference=b,metric=metric,delta=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),ties=(diff==0).sum(),p=signed_rank(diff) if group=='cv' else np.nan))
    pd.concat(tables).to_csv(out/'summary.csv')
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
