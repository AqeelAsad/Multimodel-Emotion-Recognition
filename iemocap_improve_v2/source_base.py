#!/usr/bin/env python3
"""Frozen-feature baselines. Common face-available training/validation subset.
Five preserved session folds, three seeds; select by validation UAR.
All test evaluation deferred until ALL runs finish checkpoint selection.
No claim of novel architecture or SOTA. See README for protocol.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, hashlib, json, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def need(x,msg):
    if not x: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(p,obj):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(q,p)

def save_pt(p,obj):
    q=p.with_suffix('.tmp');torch.save(obj,q);os.replace(q,p)

def save_npz(p,**kw):
    q=p.with_suffix('.tmp')
    with q.open('wb') as f:np.savez_compressed(f,**kw)
    os.replace(q,p)

def load_pt(p):
    # Only this run's self-created checkpoint, bound to config and receipt hashes.
    return torch.load(p,map_location='cpu',weights_only=True)

def metric(y,p):
    y=np.asarray(y,dtype=np.int64);pred=np.asarray(p).argmax(1)
    cm=np.bincount(y*4+pred,minlength=16).reshape(4,4)
    support=cm.sum(1);tp=np.diag(cm);rec=np.divide(tp,support,out=np.zeros(4,float),where=support>0)
    f1=np.divide(2*tp,cm.sum(0)+support,out=np.zeros(4,float),where=(cm.sum(0)+support)>0)
    return {'n':len(y),'WA':float(tp.sum()/len(y)) if len(y) else None,
            'UAR':float(rec.mean()) if len(y) else None,'macro_F1':float(f1.mean()) if len(y) else None,
            'support':support.tolist(),'recall':rec.tolist(),'confusion':cm.tolist(),
            'UAR_convention':'fixed four classes; absent-class recall is zero; inspect support for small subsets'}

class Sequence(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU(),nn.Dropout(.2))
        self.rnn=nn.GRU(129,96,batch_first=True,bidirectional=True)
        self.attn=nn.Linear(192,1)
    def forward(self,x,mask):
        # Compact valid observations BEFORE normalization, projection and BiGRU.
        # Original normalized sample position preserves information about gaps.
        lengths=mask.sum(1); present=lengths>0
        out=x.new_zeros((len(x),192))
        if not bool(present.any()):return out
        select=torch.where(present)[0]; xs=x[select];ms=mask[select];ls=lengths[select]
        b,t,d=xs.shape;maxlen=int(ls.max())
        compact=xs.new_zeros((b,maxlen,129))
        r,c=ms.nonzero(as_tuple=True); dest=ms.long().cumsum(1)[r,c]-1
        z=self.project(xs[r,c]);pos=(c.to(x.dtype)/max(t-1,1)).unsqueeze(1)
        compact[r,dest]=torch.cat([z,pos],1)
        packed=pack_padded_sequence(compact,ls.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.rnn(packed)
        h,_=pad_packed_sequence(encoded,batch_first=True,total_length=maxlen)
        good=torch.arange(maxlen,device=x.device)[None,:]<ls[:,None]
        scores=self.attn(h).squeeze(-1).masked_fill(~good,float('-inf'))
        pooled=(h*scores.softmax(1).unsqueeze(-1)).sum(1)
        return out.index_copy(0,select,pooled)

class Model(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        if mode!='face':
            self.audio=Sequence(1024);self.mix=nn.Parameter(torch.zeros(2))
            self.audio_head=nn.Sequential(nn.Dropout(.3),nn.Linear(192,4))
        if mode!='audio':
            self.face=Sequence(512);self.face_head=nn.Sequential(nn.Dropout(.3),nn.Linear(192,4))
        if mode=='av':
            self.gate=nn.Linear(384,1)
            self.delta=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,4))
    def forward(self,mid,late,am,face,fm,drop_faces=False):
        al=fl=None
        if self.mode!='face':
            w=self.mix.softmax(0);a=self.audio(mid*w[0]+late*w[1],am);al=self.audio_head(a)
        if self.mode!='audio':
            if drop_faces:
                fm=fm & (torch.rand(len(fm),device=fm.device)>=.2)[:,None]
            available=fm.any(1)
            f=self.face(face,fm);fl=self.face_head(f)
        if self.mode=='audio':return al,al,None
        if self.mode=='face':return fl,None,fl
        joint=torch.cat([a,f],1)
        # Exact audio-head fallback for all-missing faces. No all-masked softmax.
        fused=al+available[:,None].to(al.dtype)*torch.sigmoid(self.gate(joint))*self.delta(joint)
        return fused,al,fl

class Data:
    def __init__(self,root):
        self.ad=root/'iemocap_audio_features_v1';self.fd=root/'iemocap_face_features_v5'
        self.fingerprints={}
        for name,folder in [('audio',self.ad),('face',self.fd)]:
            s=json.loads((folder/'summary.json').read_text())
            for filename,h in s['output_sha256'].items():
                need(sha(folder/filename)==h,'Input hash mismatch: '+str(folder/filename))
            self.fingerprints[name]=sha(folder/'summary.json')
        self.ids=np.load(self.ad/'utterance_ids.npy',allow_pickle=False).astype(str)
        self.y=np.load(self.ad/'labels.npy',allow_pickle=False)
        self.sessions=np.load(self.ad/'sessions.npy',allow_pickle=False)
        need(len(self.ids)==5523 and len(set(self.ids))==5523,'Unexpected candidate inventory')
        need(set(self.y.tolist())==set(range(4)),'Expected four integer labels 0..3')
        need(np.array_equal(self.ids,np.load(self.fd/'utterance_ids.npy',allow_pickle=False).astype(str)),'Audio/face IDs differ')
        need(np.array_equal(self.y,np.load(self.fd/'labels.npy',allow_pickle=False)),'Audio/face labels differ')
        self.mid=np.load(self.ad/'audio_mid.npy',mmap_mode='r',allow_pickle=False)
        self.late=np.load(self.ad/'audio_late.npy',mmap_mode='r',allow_pickle=False)
        self.face=np.load(self.fd/'face_seq.npy',mmap_mode='r',allow_pickle=False)
        self.am=np.load(self.ad/'audio_mask.npy',allow_pickle=False)
        self.fm=np.load(self.fd/'face_mask.npy',allow_pickle=False)
        need(self.mid.shape==self.late.shape==(5523,200,1024),'Audio shape')
        need(self.face.shape==(5523,16,512),'Face shape')
        need(self.am.shape==(5523,200) and self.fm.shape==(5523,16),'Mask shape')
        need(self.am.dtype==self.fm.dtype==np.bool_,'Masks must be Boolean')
        need(self.am.any(1).all(),'All-missing audio')
        need(not np.any(np.diff(self.am.astype(int),axis=1)>0),'Audio mask is not right padded')
        self.available=self.fm.any(1)
        need(self.available.sum()==5468,'Unexpected face availability')
        need(np.array_equal(self.available,np.load(self.ad/'face_available.npy',allow_pickle=False)),'Availability mismatch')
        for start in range(0,5523,128):
            sl=slice(start,start+128)
            for a,m in [(self.mid,self.am),(self.late,self.am),(self.face,self.fm)]:
                part=np.asarray(a[sl]);need(np.isfinite(part).all() and not part[~m[sl]].any(),'Nonfinite/invalid-slot input')
        self.folds=[];test_indices=[]
        for k in range(5):
            p=self.ad/f'fold_{k}.npz'
            need(sha(p)==sha(self.fd/p.name),'Audio/face folds differ')
            with np.load(p,allow_pickle=False) as z:
                need(np.array_equal(z['utterance_ids'].astype(str),self.ids) and np.array_equal(z['labels'],self.y),'Fold IDs/labels mismatch')
                ix={}
                for n in ['train','validation','test']:
                    keys=[n,n+'_idx',n+'_indices']+(['val','val_idx','val_indices'] if n=='validation' else [])
                    key=next((key for key in keys if key in z.files),None)
                    need(key is not None,'Unknown fold schema '+str(z.files))
                    ix[n]=z[key].copy()
                    a=ix[n];need(a.ndim==1 and np.issubdtype(a.dtype,np.integer) and len(a)>0 and a.min()>=0 and a.max()<5523,'Invalid fold indices')
            cat=np.concatenate(list(ix.values()));need(len(cat)==5523 and len(np.unique(cat))==5523,'Fold overlap or incomplete coverage')
            ss=[set(self.sessions[ix[n]]) for n in ['train','validation','test']]
            need(not(ss[0]&ss[1] or ss[0]&ss[2] or ss[1]&ss[2]),'Session leakage')
            for n in ['train','validation']:
                common=ix[n][self.available[ix[n]]]
                need(set(self.y[common].tolist())==set(range(4)),'A class is missing from common '+n)
            self.folds.append(ix);test_indices.extend(ix['test'].tolist())
        need(sorted(test_indices)==list(range(5523)),'Test folds must cover each clip once')
        self.label_names={}
        with (self.ad/'manifest_av_candidates.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        need([r['utterance_id'] for r in rows]==self.ids.tolist(),'Manifest row mismatch')
        for i,r in enumerate(rows):
            need(int(r['session'])==self.sessions[i] and int(r['label'])==self.y[i],'Manifest metadata mismatch')
            self.label_names[str(int(r['label']))]=r['label_name']
    def batch(self,ix,device,mode):
        # Memory maps avoid duplicating the entire audio cache in RAM.
        def tensor(a,dtype):return torch.from_numpy(np.array(a[ix],copy=True)).to(device=device,dtype=dtype)
        mid=late=am=face=fm=None
        if mode!='face':mid=tensor(self.mid,torch.float32);late=tensor(self.late,torch.float32);am=tensor(self.am,torch.bool)
        if mode!='audio':face=tensor(self.face,torch.float32);fm=tensor(self.fm,torch.bool)
        return (mid,late,am,face,fm),tensor(self.y,torch.long)

def evaluate(model,data,ix,device,batch):
    model.eval();probs=[];loss=0.
    with torch.inference_mode():
        for start in range(0,len(ix),batch):
            j=ix[start:start+batch];x,y=data.batch(j,device,model.mode);logits,_,_=model(*x)
            need(torch.isfinite(logits).all().item(),'Nonfinite logits')
            loss+=float(nn.functional.cross_entropy(logits,y,reduction='sum'))
            probs.append(logits.softmax(1).cpu().numpy())
    p=np.concatenate(probs);m=metric(data.y[ix],p);m['loss']=loss/len(ix)
    return m,p

def selftest(device):
    torch.manual_seed(123)
    b=4;am=torch.tensor([[1,1,1,0,0],[1,0,0,0,0],[1,1,1,1,1],[1,1,0,0,0]],device=device,dtype=torch.bool)
    fm=torch.tensor([[1,0,1,0],[0,0,0,0],[0,1,0,0],[1,1,1,1]],device=device,dtype=torch.bool)
    mid=torch.randn(b,5,1024,device=device);late=torch.randn_like(mid);f=torch.randn(b,4,512,device=device)
    for mode in ['audio','face','av']:
        net=Model(mode).to(device).eval()
        x=(mid,late,am,f,fm)
        with torch.no_grad():
            logits,al,_=net(*x)
            corrupt=(mid.masked_fill(~am[:,:,None],float('nan')),late.masked_fill(~am[:,:,None],float('nan')),am,
                     f.masked_fill(~fm[:,:,None],float('nan')),fm)
            other=net(*corrupt)[0]
            need(torch.isfinite(other).all().item() and torch.allclose(logits,other,atol=1e-6,rtol=1e-5),'Mask invariance failed '+mode)
            if mode=='av':need(torch.equal(logits[1],al[1]),'Audio fallback is not exact')
        net.train();out=net(*x,drop_faces=(mode=='av'))[0]
        loss=nn.functional.cross_entropy(out,torch.arange(b,device=device));loss.backward()
        need(all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None),'Nonfinite gradients '+mode)
        torch.optim.AdamW(net.parameters(),lr=3e-4).step()
    del net
    if device.type=='cuda':torch.cuda.empty_cache()
    print('SELF TEST PASSED: internal mask gaps, invalid-slot NaNs ignored, all-missing face fallback, backward and optimizer step.',flush=True)

def train_run(data,fold,seed,mode,args,out,config_hash,device):
    folder=out/f'fold_{fold}'/f'{mode}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt';receipt=folder/'last.sha256'
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=Model(mode).to(device);opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-3)
    tr=data.folds[fold]['train'];tr=tr[data.available[tr]]
    va=data.folds[fold]['validation'];va=va[data.available[va]]
    counts=np.bincount(data.y[tr],minlength=4);weights=len(tr)/(4*counts)
    ce=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device,dtype=torch.float32))
    history=[];best_key=(-1.,float('-inf'));best_state=None;bad=0;start_epoch=1;best_epoch=0
    if last.exists():
        need(receipt.exists() and receipt.read_text().strip()==sha(last),'Checkpoint checksum mismatch: '+str(last))
        state=load_pt(last);need(state['config_hash']==config_hash,'Checkpoint config mismatch')
        if state['finished']:
            print('RESUME SKIP',folder.name,'fold',fold,flush=True);return
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        history=state['history'];best_key=tuple(state['best_key']);best_state=state['best_model'];bad=state['bad'];best_epoch=state['best_epoch']
        start_epoch=state['epoch']+1
        torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state_all(state['rng_cuda'])
    for epoch in range(start_epoch,args.epochs+1):
        tick=time.time();net.train();order=np.random.default_rng(seed*100000+fold*1000+epoch).permutation(tr)
        loss_sum=0.
        for start in range(0,len(order),args.batch_size):
            j=order[start:start+args.batch_size];x,y=data.batch(j,device,mode)
            opt.zero_grad(set_to_none=True);logits,al,fl=net(*x,drop_faces=(mode=='av'))
            loss=ce(logits,y)
            if mode=='av':
                loss=loss+.2*ce(al,y)
                # Auxiliary face loss uses an undropped face pass, valid training clips only.
                # Avoids supervising the zero vector on modality-dropout examples.
                face_vec=net.face(x[3],x[4]);loss=loss+.2*ce(net.face_head(face_vec),y)
            need(torch.isfinite(loss).item(),'Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();loss_sum+=float(loss.detach())*len(j)
        met,_=evaluate(net,data,va,device,args.batch_size)
        key=(met['UAR'],-met['loss'])
        if key>best_key:
            best_key=key;best_epoch=epoch;bad=0;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':loss_sum/len(tr),'validation':met,'seconds':round(time.time()-tick,2)})
        finished=bad>=args.patience or epoch==args.epochs
        state={'config_hash':config_hash,'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best_model':best_state,
               'best_key':list(best_key),'best_epoch':best_epoch,'bad':bad,'history':history,'finished':finished,
               'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
        save_pt(last,state);q=receipt.with_suffix('.tmp');q.write_text(sha(last));os.replace(q,receipt)
        write_json(folder/'history.json',history)
        print(f'fold={fold} seed={seed} {mode} epoch={epoch:02d} val_UAR={met["UAR"]:.4f} val_WA={met["WA"]:.4f} best={best_epoch} patience={bad}/{args.patience} sec={time.time()-tick:.1f}',flush=True)
        if finished:break
    del net,opt
    torch.cuda.empty_cache()

def final_evaluation(data,args,out,config_hash,device):
    report={'protocol':'Common face-available train/validation/test comparison; audio/AV full-candidate test is secondary.',
            'label_names':data.label_names,'selection':'Validation UAR; tie-break unweighted validation CE; no test-based selection',
            'runs':[],'aggregate':{},'limitations':['Frozen external FER provenance qualified; speaker identity not corpus certified.',
                '5523-candidate subset is not a claim of standard full-corpus benchmark coverage.',
                'Audio uses full-utterance chunking and pooling; face sequence uses 16 sampled positions.',
                'Face-available common subset excludes 55 candidates in all models training/validation. Secondary full test includes them for audio and AV.',
                'These are baseline architectures, not demonstrated SOTA results.']}
    allprob={mode:[] for mode in ['audio','face','av']}
    for mode in ['audio','face','av']:
        for seed in args.seeds:
            oof=np.full((5523,4),np.nan,np.float32)
            for fold in range(5):
                folder=out/f'fold_{fold}'/f'{mode}_seed{seed}';last=folder/'last.pt'
                need((folder/'last.sha256').read_text().strip()==sha(last),'Evaluation checkpoint checksum mismatch')
                state=load_pt(last);need(state['finished'] and state['config_hash']==config_hash,'Run not finished')
                net=Model(mode).to(device);net.load_state_dict(state['best_model'])
                ix=data.folds[fold]['test'];ix=ix[data.available[ix]] if mode=='face' else ix
                met,p=evaluate(net,data,ix,device,args.batch_size);oof[ix]=p
                common=data.available[ix]
                vm,vp=evaluate(net,data,data.folds[fold]['validation'][data.available[data.folds[fold]['validation']]],device,args.batch_size)
                vi=data.folds[fold]['validation'];vi=vi[data.available[vi]]
                save_npz(folder/'predictions.npz',test_indices=ix,test_ids=data.ids[ix],test_labels=data.y[ix],test_probs=p,
                         validation_indices=vi,validation_probs=vp,validation_labels=data.y[vi])
                row={'mode':mode,'seed':seed,'fold':fold,'best_epoch':state['best_epoch'],'validation':vm,
                     'test_common':metric(data.y[ix][common],p[common])}
                if mode!='face':row['test_all']=met;row['test_missing_face']=metric(data.y[ix][~common],p[~common])
                report['runs'].append(row);write_json(folder/'metrics.json',row)
                del net,state;torch.cuda.empty_cache()
            need(np.isfinite(oof[data.available]).all(),'Incomplete common OOF predictions')
            if mode!='face':need(np.isfinite(oof).all(),'Incomplete full OOF predictions')
            save_npz(out/f'oof_{mode}_seed{seed}.npz',ids=data.ids,labels=data.y,face_available=data.available,probabilities=oof)
            allprob[mode].append(oof)
        stacked=np.stack(allprob[mode]);ensemble=stacked.mean(0);entry={}
        for subset,mask in [('common',data.available)]+([] if mode=='face' else [('all',np.ones(5523,bool)),('missing_face',~data.available)]):
            individual=[metric(data.y[mask],p[mask]) for p in stacked]
            entry[subset]={'per_seed':individual,'seed_mean':{k:float(np.mean([m[k] for m in individual])) for k in ['WA','UAR','macro_F1']},
                           'seed_std_population':{k:float(np.std([m[k] for m in individual])) for k in ['WA','UAR','macro_F1']},
                           'equal_seed_ensemble':metric(data.y[mask],ensemble[mask])}
        report['aggregate'][mode]=entry
    write_json(out/'summary.json',report)
    with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and (p.suffix in ['.json','.npz'] or p.name=='source_train.py'):
                z.write(p,p.relative_to(out))
    print('FINAL COMMON-SUBSET RESULTS',json.dumps({m:report['aggregate'][m]['common']['seed_mean'] for m in allprob},indent=2),flush=True)
    print('DONE',out/'review.zip',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--output',type=Path);ap.add_argument('--epochs',type=int,default=50);ap.add_argument('--patience',type=int,default=10)
    ap.add_argument('--batch-size',type=int,default=32);ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--self-test-only',action='store_true')
    args=ap.parse_args();torch.set_num_threads(4)
    if args.self_test_only:
        selftest(torch.device('cuda' if torch.cuda.is_available() else 'cpu'));return
    need(torch.cuda.is_available(),'CUDA required for full training')
    need(args.epochs>0 and args.patience>0 and args.batch_size>0 and args.lr>0,'Invalid training options')
    need(len(set(args.seeds))==len(args.seeds) and min(args.seeds)>=0,'Invalid seeds')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda');root=args.root.resolve();out=(args.output or root/'iemocap_baselines_v1').resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        selftest(device)
        print('Verifying frozen features, masks and preserved session folds...',flush=True);data=Data(root)
        config={'script_sha256':sha(Path(__file__)),'inputs':data.fingerprints,'torch':str(torch.__version__),'numpy':str(np.__version__),
                'epochs':args.epochs,'patience':args.patience,'batch_size':args.batch_size,'lr':args.lr,'seeds':args.seeds,
                'train_validation_population':'common face-available subset, identical across all three modes',
                'selection':'validation UAR, then lower validation CE','test_policy':'deferred until every run finishes selection',
                'architecture':'128 projection + position scalar, 96x2 BiGRU, masked attention; AV gated logit residual with audio fallback',
                'loss':'train-only inverse-frequency class weights; AV audio and face auxiliary weights .2 each; face modality dropout .2',
                'normalization':'per-timestep LayerNorm; no dataset-fitted normalization','precision':'float32, TF32 off',
                'determinism':'seeded, cudnn deterministic; exact cross-hardware reproducibility not asserted'}
        cp=out/'config.json'
        if cp.exists():need(json.loads(cp.read_text())==config,'Config/input changed: use new output directory')
        else:write_json(cp,config)
        (out/'source_train.py').write_bytes(Path(__file__).read_bytes());ch=sha(cp)
        audit={str(k):{n:{'original':len(ix),'common':int(data.available[ix].sum()),'sessions':sorted(set(map(int,data.sessions[ix])))} for n,ix in fold.items()} for k,fold in enumerate(data.folds)}
        write_json(out/'split_audit.json',audit)
        print('PREFLIGHT PASSED: 5 folds x 3 modes x',len(args.seeds),'seeds. Test scoring deferred.',flush=True)
        for fold in range(5):
            for seed in args.seeds:
                for mode in ['audio','face','av']:train_run(data,fold,seed,mode,args,out,ch,device)
        print('ALL CHECKPOINTS SELECTED. Starting fixed test evaluation.',flush=True)
        final_evaluation(data,args,out,ch,device);(out/'FAILED.json').unlink(missing_ok=True)
    except Exception as e:
        write_json(out/'FAILED.json',{'error':str(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
