from pathlib import Path
import csv,hashlib,numpy as np
from rebuild import encode
root=Path(__file__).resolve().parent
def rows(file,sep=','):
    with (root/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))
nodes={r['ID']:r for r in rows('nodes.csv')};assert len(nodes)==564
sources=rows('source_map.csv');assert len(sources)==1172
stress={r['胁迫ID']:r['胁迫'] for r in rows('stress.csv')};assert len(stress)==len(set(x.casefold() for x in stress.values()))==46
for f,num,edgecount in [('lnc',157,226),('mi',407,689)]:
    seq=dict(t.strip().splitlines() for t in (root/(f+'.fa')).read_text().split('>')[1:]);tab=rows(f+'.tsv','\t');archive=np.load(root/(f+'.npz'));assert len(seq)==len(tab)==num and list(seq)==list(archive['ids']);assert set(seq)=={k for k in nodes if k.startswith(f[0].upper())}
    masked={};allv=[]
    for i,r in enumerate(tab):
        k=r['id'];q=seq[k];h=r['structure'];assert int(r['index'])==i and archive['ids'][i]==k and q==r['sequence'] and len(h)==len(q) and hashlib.sha256(q.encode()).hexdigest()==nodes[k]['SHA256']
        d=0;mask=[];q0='';h0=''
        for pos,(b,c) in enumerate(zip(q,h),1):
            d+={'(':1,')':-1,'.':0}[c];assert d>=0
            if b=='N':assert c=='.';mask.append(pos)
            else:q0+=b;h0+=c
        assert not d and ','.join(map(str,mask))==r['masked_positions_1based']
        if mask:masked[k]=len(mask)
        allv.append(encode(q0,h0))
    assert masked==({'L0118':2,'L0136':56,'L0155':27} if f=='lnc' else {})
    np.testing.assert_array_equal(allv,archive['features']);np.testing.assert_allclose(np.corrcoef(allv),archive['pearson'],atol=1e-12)
    edges=rows(f+'_stress.csv');assert len(edges)==edgecount and all(stress[r['胁迫ID']]==r['胁迫'] for r in edges);pairs={(r['ID'],r['胁迫']) for r in edges};assert len(pairs)==edgecount and pairs=={(r['序列ID'],r['胁迫']) for r in sources if r['序列层保留']=='True' and r['序列ID'] in seq};assert len({nodes[k]['物种'] for k,s in pairs})==8
    print(f,num,edgecount,masked,'OK')
