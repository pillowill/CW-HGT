"""Verify every conditional score by direct comparison, then export a compact replay bundle."""
from pathlib import Path
import hashlib,zipfile,json
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent;out=root/'cv';graph=root.parent/'graph'

def verify():
    data=pd.read_csv(out/'runs.csv');sp=np.load(graph/'relations.npz')['species'];tested=[];results=[]
    for f in range(1,11):
        rel=f'cv/{f:02}';z=np.load(graph/rel/'split.npz');E=z['E'];N=z['pool'];tested.extend(map(tuple,E));ld=np.bincount(z['T'][:,0],minlength=len(sp));groups={}
        for name,g in [('fixed',np.zeros(len(sp))),('degree',ld),('species',sp)]:
            groups[name]=[(i,s,N[(N[:,1]==s)&(g[N[:,0]]==g[i]),0]) for i,s in E]
        def auc(X,groups):
            values=[]
            for i,s,inds in groups:
                if len(inds):
                    a=X[i,s];b=X[inds,s];values.append(((a>b).sum()+.5*(a==b).sum())/len(b))
            return np.mean(values)
        for t in data[(data.fold==f)&(data.seed!=0)].itertuples():
            d=root/rel/f'{t.arm}_{t.seed}';X=np.load(d/'scores.npy');row=X.mean(1);R=X-row[:,None];R=R-R.mean(0);has=np.isin(np.arange(len(sp)),np.load(d/'intra.npz')['lnc'][1]);corr=np.corrcoef(has,row)[0,1] if has.std() else np.nan
            np.testing.assert_allclose([auc(X,groups[k]) for k in groups]+[auc(R,groups['fixed']),corr],[t.fixed,t.degree,t.species,t.residual,t.corr],atol=1e-12)
            results.append({'fold':f,'arm':t.arm,'seed':t.seed,'sha256':hashlib.sha256((d/'best.pt').read_bytes()).hexdigest()})
    assert len(results)==300 and len(set(tested))==len(tested)==226
    pd.DataFrame(results).to_csv(out/'checkpoints.csv',index=False)
    print('300 conditional and residual AUC checks complete')

def pack():
    archive=root.parent/'cv610.zip'
    with zipfile.ZipFile(archive,'w',8) as z:
        files=[root/k for k in ['runner.py','cv_train.py','cv_report.py','cv_replay.py','cv_verify.py','CV.md']]+[graph/'relations.npz',graph/'loader.py',graph/'index.csv']
        files.extend((graph/'cv').rglob('*.npz'));files.extend(f for f in out.rglob('*') if f.is_file() and f.suffix in ['.csv','.npy','.npz','.json'])
        for f in sorted(files):z.write(f,f.relative_to(root.parent))
    with zipfile.ZipFile(archive) as z:assert not z.testzip();print(len(z.namelist()),'files')
if __name__=='__main__':verify();pack()
