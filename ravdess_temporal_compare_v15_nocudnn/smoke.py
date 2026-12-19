import copy,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import runner as R
B=R.B;torch.set_num_threads(1);dev=torch.device('cpu');R.T.selftest(dev)
# Historical split identity, all classes, actor separation, coverage.
history=json.loads((Path(__file__).parent/'historical_splits.json').read_text());ids=np.empty(1440,dtype='<U100');outer=np.empty(1440,int)
for f,e in enumerate(history):
 for k,v in e.items():ids[v['indices']]=v['clip_ids']
 outer[e['test']['indices']]=f
actor=np.array([int(x.split('-')[-1]) for x in ids]);y=np.array([int(x.split('-')[2])-1 for x in ids]);splits=R.validate_splits(ids,actor,y,outer,history);assert len(splits)==5
bad=actor.copy();bad[splits[0]['validation'][0]]=actor[splits[0]['train'][0]]
try:R.validate_splits(ids,bad,y,outer,history)
except RuntimeError:pass
else:raise AssertionError('Actor corruption accepted')
for seed in range(3):
 torch.manual_seed(seed);full=R.Model8('av','full');rng=torch.get_rng_state();torch.manual_seed(seed);ab=R.Model8('av','no_conv');assert torch.equal(rng,torch.get_rng_state())
 for k,p in ab.state_dict().items():assert torch.equal(p,full.state_dict()[k])
 assert full.audio_head[-1].out_features==full.face_head[-1].out_features==full.delta[-1].out_features==8
# Balanced exact metrics, including class7 (guards accidental four-class reuse).
p=np.eye(8,dtype=np.float32);m=R.metric8(np.arange(8),p);assert m['WA']==m['UAR']==m['macro_F1']==1 and np.array(m['confusion']).shape==(8,8)
class Data:
 def __init__(self):
  torch.manual_seed(9);self.ids=np.array([f'id{i}' for i in range(40)]);self.y=np.arange(40)%8;self.actor=np.repeat(np.arange(5),8);self.available=np.ones(40,bool);self.mid=torch.randn(40,6,1024);self.late=torch.randn_like(self.mid);self.am=torch.ones(40,6,dtype=torch.bool);self.am[::2,-2:]=False;self.face=torch.randn(40,4,512);self.fm=torch.ones(40,4,dtype=torch.bool);self.folds=[]
  for f in range(5):
   te=np.arange(f*8,(f+1)*8);v=(f+1)%5;va=np.arange(v*8,(v+1)*8);tr=np.setdiff1d(np.arange(40),np.r_[te,va]);self.folds.append(dict(train=tr,validation=va,test=te))
 def batch(self,ix,device,mode):return tuple(x[ix].to(device) for x in [self.mid,self.late,self.am,self.face,self.fm]),torch.tensor(self.y[ix],device=device)
d=Data();args=SimpleNamespace(epochs=2,patience=10,batch_size=8,lr=.0003)
with tempfile.TemporaryDirectory() as td:
 out=Path(td)/'out';out.mkdir();hashes={v:v+'fixture' for v in R.VARIANTS}
 for v in R.VARIANTS:
  R.C.Model=lambda mode,variant=v:R.Model8(mode,variant)
  for seed in range(3):
   for fold in range(5):R.C.train_run(d,fold,seed,'av',args,out/v,hashes[v],dev)
  resume=Path(td)/('resume_'+v);one=SimpleNamespace(**vars(args));one.epochs=1;R.C.train_run(d,0,1,'av',one,resume,hashes[v],dev);q=resume/'fold_0/av_seed1/last.pt';st=B.load_pt(q);st['finished']=False;B.save_pt(q,st);(q.parent/'last.sha256').write_text(B.sha(q));R.C.train_run(d,0,1,'av',args,resume,hashes[v],dev)
  aa=B.load_pt(out/v/'fold_0/av_seed1/last.pt');bb=B.load_pt(q)
  for k in aa['model']:torch.testing.assert_close(aa['model'][k],bb['model'][k],rtol=0,atol=0)
  R.C.train_run(d,0,1,'av',args,resume,hashes[v],dev)
 R.finish(d,args,out,hashes,dev);s=json.loads((out/'summary.json').read_text());assert len(s['runs'])==30;assert (out/'review.zip').exists()
 for v in R.VARIANTS:assert s['results'][v]['ensemble_pooled']['n']==40 and len(s['results'][v]['ensemble_pooled']['confusion'])==8
print('PASS: historical1440 actor splits; corruption rejection; eight-class heads/metrics; matched initialization/RNG;30 synthetic runs; replay/report; exact resume and skip')
