#!/usr/bin/env python3
import argparse,csv,fcntl,json,os,shutil,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import train as T
import train8 as C
from component import AblatedAudio
B=T.B
VARIANTS=('full','no_conv');KEYS=('WA','UAR','macro_F1','NLL')

class Model8(T.TemporalModel):
    def __init__(self,mode,variant):
        B.need(mode=='av' and variant in VARIANTS,'Invalid model');super().__init__('av')
        # Same deterministic eight-class adaptation in both arms, before removal.
        self.audio_head[-1]=nn.Linear(192,8);self.face_head[-1]=nn.Linear(192,8);self.delta[-1]=nn.Linear(128,8)
        if variant=='no_conv':self.audio=AblatedAudio(self.audio,'no_conv')

def metric8(y,p):
    y=np.asarray(y,dtype=np.int64);B.need(p.shape==(len(y),8) and len(y)>0 and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5),'Invalid predictions')
    cm=np.bincount(y*8+p.argmax(1),minlength=64).reshape(8,8);tp=cm.diagonal();sup=cm.sum(1);rec=np.divide(tp,sup,out=np.zeros(8,float),where=sup>0);den=sup+cm.sum(0);f1=np.divide(2*tp,den,out=np.zeros(8,float),where=den>0)
    return dict(n=len(y),WA=float(tp.sum()/len(y)),UAR=float(rec.mean()),macro_F1=float(f1.mean()),NLL=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),confusion=cm.tolist(),recall=rec.tolist(),support=sup.tolist(),UAR_convention='Fixed eight classes; absent-class recall zero')
B.metric=metric8

def validate_splits(ids,actor,y,outer,history):
    n=len(ids)
    folds=[];testseen=np.zeros(n,int)
    for fold,entry in enumerate(history):
        parts={k:np.array(entry[k]['indices'],dtype=np.int64) for k in ['train','validation','test']};groups=[]
        for k,ix in parts.items():
            B.need(len(ix)==len(set(ix)) and (ix>=0).all() and (ix<n).all(),'Invalid indices')
            B.need(np.array_equal(ids[ix],np.array(entry[k]['clip_ids'])),'Historical row alignment')
            B.need(sorted(set(actor[ix].tolist()))==entry[k]['actors'],'Historical actor record mismatch');groups.append(set(actor[ix]))
            B.need(set(y[ix])==set(range(8)),'Class absent from '+k)
        B.need(not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2],'Actor leakage')
        B.need(np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(n)),'Not a partition')
        B.need(np.array_equal(parts['test'],np.flatnonzero(outer==fold)),'Outer-fold mismatch');testseen[parts['test']]+=1;folds.append(parts)
    B.need((testseen==1).all(),'Test inventory not once across folds')
    return folds

class Data:
    def __init__(self,root,pkg):
        res=root/'results';expected=json.loads((pkg/'expected_inputs.json').read_text());self.fingerprints={}
        for n,h in expected.items():
            B.need((res/n).is_file(),'Missing legacy input: '+str(res/n));actual=B.sha(res/n);B.need(actual==h,'Legacy input changed: '+n);self.fingerprints[n]=actual;print('INPUT VERIFIED',n,flush=True)
        with (res/'ravdess_folds_8class.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        self.ids=np.array([r['clip_id'] for r in rows]);self.actor=np.array([int(r['actor']) for r in rows]);self.y=np.load(res/'labels.npy',allow_pickle=False);outer=np.array([int(r['fold_lj']) for r in rows]);n=len(rows)
        B.need(n==1440 and len(set(self.ids))==n and len(set(self.actor))==24,'Unexpected RAVDESS inventory')
        B.need(np.array_equal(self.y,np.array([int(r['label']) for r in rows])) and set(self.y)==set(range(8)),'Label/order mismatch')
        B.need(np.array_equal(self.actor,np.array([int(cid.split('-')[-1]) for cid in self.ids])) and np.array_equal(self.y,np.array([int(cid.split('-')[2])-1 for cid in self.ids])),'Filename actor/emotion mapping mismatch')
        self.mid=np.load(res/'audio_mid.npy',mmap_mode='r');self.late=np.load(res/'audio_late.npy',mmap_mode='r');self.face=np.load(res/'face_seq_frozen_backup.npy',mmap_mode='r');raw=np.load(res/'audio_mask.npy',allow_pickle=False)
        B.need(self.mid.shape==self.late.shape==(n,200,1024) and self.face.shape==(n,16,512),'Feature shapes')
        B.need(raw.shape==(n,200) and np.isin(raw,[0,1]).all() and (raw.sum(1)>0).all(),'Audio mask');self.am=raw.astype(bool)
        B.need(not (np.diff(self.am.astype(int),axis=1)>0).any(),'Non-prefix audio mask')
        for name,a in [('mid',self.mid),('late',self.late),('face',self.face)]:
            for start in range(0,n,64):B.need(np.isfinite(a[start:start+64]).all(),'Nonfinite '+name)
        # Legacy extractor embedded every cached slot; no detection-validity mask existed.
        self.fm=np.ones((n,16),bool);self.available=np.ones(n,bool)
        self.folds=validate_splits(self.ids,self.actor,self.y,outer,json.loads((pkg/'historical_splits.json').read_text()))
    def batch(self,ix,device,mode):
        B.need(mode=='av','AV only')
        def tensor(a,dtype):return torch.from_numpy(np.array(a[ix],copy=True)).to(device=device,dtype=dtype)
        return (tensor(self.mid,torch.float32),tensor(self.late,torch.float32),tensor(self.am,torch.bool),tensor(self.face,torch.float32),tensor(self.fm,torch.bool)),tensor(self.y,torch.long)

def selected(folder,ch,variant,device):
    p=folder/'last.pt';digest=B.sha(p);B.need(digest==(folder/'last.sha256').read_text().strip(),'Checkpoint checksum');s=B.load_pt(p);B.need(s['finished'] and s['config_hash']==ch,'Checkpoint incomplete/config mismatch')
    best=max(s['history'],key=lambda r:(r['validation']['UAR'],-r['validation']['loss']));B.need(best['epoch']==s['best_epoch'],'Selection mismatch');net=Model8('av',variant).to(device);net.load_state_dict(s['best_model'],strict=True);return net,s,digest

def aggregate(y,folds,stack):
    seeds=[metric8(y,p) for p in stack];ensemble=stack.mean(0);ef=[metric8(y[ix],ensemble[ix]) for ix in folds];sf=[]
    for seed in range(3):
        mm=[metric8(y[ix],stack[seed,ix]) for ix in folds];sf.append({k:float(np.mean([m[k] for m in mm])) for k in KEYS})
    return dict(per_seed_pooled=seeds,seed_mean_pooled={k:float(np.mean([m[k] for m in seeds])) for k in KEYS},seed_std_population_pooled={k:float(np.std([m[k] for m in seeds])) for k in KEYS},ensemble_pooled=metric8(y,ensemble),ensemble_per_fold=ef,ensemble_fold_mean={k:float(np.mean([m[k] for m in ef])) for k in KEYS},per_seed_fold_mean=sf,seed_mean_fold_mean={k:float(np.mean([m[k] for m in sf])) for k in KEYS})

def finish(data,args,out,hashes,device):
    selected_runs=[]
    # Complete and seal all30 validation selections before ANY test scoring.
    for v in VARIANTS:
        for seed in range(3):
            for fold in range(5):
                net,s,h=selected(out/v/f'fold_{fold}/av_seed{seed}',hashes[v],v,device);selected_runs.append(dict(variant=v,fold=fold,seed=seed,best_epoch=s['best_epoch'],checkpoint_sha256=h));del net,s
    B.write_json(out/'selection_manifest.json',selected_runs);arrays={v:np.full((3,len(data.y),8),np.nan,np.float32) for v in VARIANTS};seen={v:np.zeros((3,len(data.y)),int) for v in VARIANTS};runs=[]
    for r in selected_runs:
        v=r['variant'];seed=r['seed'];f=r['fold'];folder=out/v/f'fold_{f}/av_seed{seed}';net,s,h=selected(folder,hashes[v],v,device);B.need(h==r['checkpoint_sha256'],'Checkpoint changed');vi=data.folds[f]['validation'];vm,vp=B.evaluate(net,data,vi,device,args.batch_size);old=s['history'][s['best_epoch']-1]['validation'];B.need(abs(vm['UAR']-old['UAR'])<1e-9 and abs(vm['loss']-old['loss'])<1e-5,'Validation replay mismatch')
        ix=data.folds[f]['test'];tm,tp=B.evaluate(net,data,ix,device,args.batch_size);arrays[v][seed,ix]=tp;seen[v][seed,ix]+=1
        B.save_npz(folder/'predictions.npz',test_indices=ix,test_ids=data.ids[ix],test_labels=data.y[ix],test_actors=data.actor[ix],test_probs=tp,validation_indices=vi,validation_ids=data.ids[vi],validation_labels=data.y[vi],validation_probs=vp)
        row=dict(**r,validation=vm,test=tm,prediction_sha256=B.sha(folder/'predictions.npz'));B.write_json(folder/'metrics.json',row);runs.append(row);print('EVALUATED',v,'seed',seed,'fold',f,flush=True);del net,s;torch.cuda.empty_cache()
    for v in VARIANTS:B.need((seen[v]==1).all(),'Test coverage '+v)
    results={v:aggregate(data.y,[f['test'] for f in data.folds],arr) for v,arr in arrays.items()};delta={method:{k:100*(results['no_conv'][method][k]-results['full'][method][k]) for k in KEYS[:3]} for method in ['seed_mean_pooled','ensemble_pooled','ensemble_fold_mean']}
    report=dict(dataset='RAVDESS eight-class legacy frozen-feature comparison',population=len(data.y),results=results,no_conv_minus_full_pp=delta,runs=runs,selection='Same fixed settings; validation UAR then lower CE; equal three-seed ensemble; no test-based selection',limitations=['Prior RAVDESS test exposure: exploratory replication on a second dataset, not untouched confirmation.','Legacy audio first200frames (~4s) differs from full-utterance IEMOCAP pooling.','Legacy face cache has no detection-validity mask; all16 embedded slots used, including any upstream repeated/fallback crops.','Historical cache hashes fix inputs; original pretrained checkpoint loading and face identity were not recertified by this run.','Eight-class heads adapted identically; all other shared settings fixed.','No-convolution has fewer parameters; not parameter matched.'])
    for v,arr in arrays.items():B.save_npz(out/(v+'_oof.npz'),ids=data.ids,labels=data.y,actors=data.actor,per_seed_probabilities=arr,ensemble_probabilities=arr.mean(0))
    B.write_json(out/'summary.json',report)
    with zipfile.ZipFile(out/'review.zip.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ['.json','.npz','.py','.md']:z.write(p,p.relative_to(out))
    os.replace(out/'review.zip.tmp',out/'review.zip');print('FINAL RAVDESS',json.dumps({v:r['ensemble_pooled'] for v,r in results.items()},indent=2),flush=True);print('NO_CONV MINUS FULL',delta,flush=True);print('DONE',out/'review.zip',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root.resolve();pkg=Path(__file__).parent;torch.set_num_threads(4);B.need(torch.cuda.is_available(),'CUDA required');device=torch.device('cuda');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.enabled=False;print('CUDA fallback: cuDNN disabled', flush=True)
    out=root/'ravdess_temporal_compare_v15_nocudnn_results';out.mkdir(exist_ok=True);lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);data=Data(root,pkg);args=SimpleNamespace(epochs=50,patience=10,batch_size=32,lr=.0003)
    counts={v:sum(p.numel() for p in Model8('av',v).parameters()) for v in VARIANTS}
    config=dict(cudnn_enabled=False,sources={p.name:B.sha(p) for p in sorted(pkg.iterdir()) if p.suffix=='.py'},input_hashes=data.fingerprints,splits_sha256=B.sha(pkg/'historical_splits.json'),settings=vars(args),seeds=[0,1,2],variants=list(VARIANTS),parameter_counts=counts,loss='Train-only inverse-frequency 8-class CE fused + .2 audio + .2 undropped face; face dropout.2; AdamWwd.001 clip5',protocol='Historical actor-disjoint fold_lj; legacy frozen caches; no feature re-extraction')
    cp=out/'config.json'
    if cp.exists():B.need(json.loads(cp.read_text())==config,'Resume config mismatch')
    else:B.write_json(cp,config)
    hashes={}
    for v in VARIANTS:
        fd=out/v;fd.mkdir(exist_ok=True);vc=dict(parent_sha256=B.sha(cp),variant=v);q=fd/'config.json'
        if q.exists():B.need(json.loads(q.read_text())==vc,'Variant resume mismatch')
        else:B.write_json(q,vc)
        hashes[v]=B.sha(q)
    for p in pkg.iterdir():
        if p.is_file() and p.suffix in ['.py','.md','.json']:shutil.copyfile(p,out/('source_'+p.name))
    for f,split in enumerate(data.folds):B.write_json(out/f'split_{f}.json',{k:dict(indices=ix.tolist(),ids=data.ids[ix].tolist(),actors=sorted(set(data.actor[ix].tolist()))) for k,ix in split.items()})
    print('PREFLIGHT PASSED: 1440 clips, 24 actors, historical five disjoint folds; 30 runs; counts',counts,flush=True)
    for v in VARIANTS:
        print('START VARIANT',v,flush=True);C.Model=lambda mode,variant=v:Model8(mode,variant)
        for seed in range(3):
            for fold in range(5):C.train_run(data,fold,seed,'av',args,out/v,hashes[v],device)
    finish(data,args,out,hashes,device)
if __name__=='__main__':main()
