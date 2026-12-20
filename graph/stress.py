from pathlib import Path
import os,sys,csv,json,numpy as np
import fasttext,fasttext.util
root=Path(__file__).resolve().parent
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
model=Path(sys.argv[1]).resolve();labels=list(csv.DictReader((root.parent/'pnc_input/stress.csv').open(encoding='utf-8-sig')))
assert len(labels)==46 and len(set(r['胁迫'] for r in labels))==46
print('loading',flush=True);os.chdir(model.parent);ft=fasttext.load_model(model.name);assert ft.get_dimension()==300
print('reducing',flush=True);fasttext.util.reduce_model(ft,100)
x=np.stack([ft.get_word_vector(r['胁迫'].strip()) for r in labels]).astype('float64');assert x.shape==(46,100) and np.isfinite(x).all() and np.all(np.linalg.norm(x,axis=1)>0)
np.savez(out/'stress.npz',ids=[r['胁迫ID'] for r in labels],names=[r['胁迫'] for r in labels],features=x)
(out/'fasttext.json').write_text(json.dumps(dict(model=model.name,dimension=100),indent=2));print(x.shape)
