#!/usr/bin/env python3
"""Fixed, validation-selected continuation of the audited IEMOCAP baselines.
Frozen fold-specific audio anchor; warm-started face branch and zero-init
interaction residual. No backbone re-extraction. No test-driven selector.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,hashlib,io,json,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import iemocap_verified_base_v1 as B

BASE_SHA='9435c40c13a92428cb2de57e22460c40c3453c4819e271c200dd4664c08d0a89'
VARIANTS=['warm_av','warm_noaux','audio_residual']
SEEDS=[0,1,2]
WEIGHTS=[.1,.2,.3,.4,.5]

def state_save(path,state):
    buf=io.BytesIO();torch.save(state,buf);body=buf.getvalue()
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(hashlib.sha256(body).hexdigest().encode()+b'\n'+body);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def state_load(path):
    with path.open('rb') as f:head=f.readline().strip();body=f.read()
    B.need(head==hashlib.sha256(body).hexdigest().encode(),'Checkpoint checksum mismatch '+str(path))
    return torch.load(io.BytesIO(body),map_location='cpu',weights_only=True)

def rng_state():
    return {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}

def rng_restore(s):
    torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state_all(s['cuda'])

def common(data,fold,part):
    ix=data.folds[fold][part];return ix[data.available[ix]]

def probability_metrics(y,p):
    B.need(p.shape==(len(y),4) and np.isfinite(p).all() and np.all(p>=0),'Invalid probabilities')
    B.need(np.allclose(p.sum(1),1,atol=1e-5),'Probability normalization')
    m=B.metric(y,p)
    m['NLL']=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()) if len(y) else None
    return m

class Refiner(nn.Module):
    def __init__(self,variant):
        super().__init__();self.variant=variant
        self.face=B.Sequence(512)
        self.face_head=nn.Sequential(nn.Dropout(.3),nn.Linear(192,4))
        self.norm_a=nn.LayerNorm(192);self.norm_f=nn.LayerNorm(192)
        # Cross-modal interaction at utterance embedding level, not temporal cross-attention.
        self.residual=nn.Sequential(nn.Linear(768,192),nn.GELU(),nn.Dropout(.3),nn.Linear(192,4))
        self.gate=nn.Linear(768,1)
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        if variant=='audio_residual':
            self.face.requires_grad_(False);self.face_head.requires_grad_(False)
    def forward(self,a,al,face,fm,augment=False):
        # Control receives no face observations or face-quality features.
        if self.variant=='audio_residual':
            f=a.new_zeros(a.shape);available=torch.ones(len(a),device=a.device,dtype=torch.bool);fl=None
            af=self.norm_a(a);ff=f
        else:
            f=self.face(face,fm);fl=self.face_head(f);available=fm.any(1)
            if augment:
                available=available & (torch.rand(len(a),device=a.device)>=.2)
            af=self.norm_a(a);ff=self.norm_f(f)
            ff=ff*available[:,None].to(ff.dtype)
        joint=torch.cat([af,ff,af*ff,(af-ff).abs()],1)
        delta=torch.sigmoid(self.gate(joint))*self.residual(joint)
        # Missing-face AV logits remain exactly the frozen audio logits.
        return al+available[:,None].to(al.dtype)*delta,fl

def warm_start(net,baseline,fold,seed):
    p=baseline/f'fold_{fold}'/f'face_seed{seed}'/'last.pt'
    s=B.load_pt(p)['best_model'];sd=net.state_dict()
    for k in sd:
        if k.startswith(('face.','face_head.')):sd[k]=s[k]
    net.load_state_dict(sd)

def preflight_baseline(data,baseline):
    cfg=json.loads((baseline/'config.json').read_text())
    B.need(cfg['script_sha256']==BASE_SHA and B.sha(baseline/'source_train.py')==BASE_SHA,'Audited baseline source mismatch')
    B.need(cfg['inputs']==data.fingerprints,'Baseline and current input fingerprints differ')
    B.need(cfg['seeds']==SEEDS and cfg['train_validation_population']=='common face-available subset, identical across all three modes','Baseline protocol mismatch')
    fingerprint={'config':B.sha(baseline/'config.json'),'checkpoints':{},'predictions':{}}
    for fold in range(5):
        vi=common(data,fold,'validation')
        for seed in SEEDS:
            for mode in ['audio','face','av']:
                folder=baseline/f'fold_{fold}'/f'{mode}_seed{seed}';p=folder/'last.pt'
                h=B.sha(p);B.need((folder/'last.sha256').read_text().strip()==h,'Baseline checkpoint checksum '+str(p))
                s=B.load_pt(p);B.need(s['finished'] and s['config_hash']==fingerprint['config'],'Baseline not finished or config mismatch')
                best=max(s['history'],key=lambda v:(v['validation']['UAR'],-v['validation']['loss']))
                B.need(best['epoch']==s['best_epoch'],'Baseline checkpoint selection mismatch')
                q=folder/'predictions.npz'
                with np.load(q,allow_pickle=False) as z:
                    # Only validation arrays are accessed at this stage.
                    B.need(np.array_equal(z['validation_indices'],vi),'Validation IDs differ')
                    B.need(np.array_equal(z['validation_labels'],data.y[vi]),'Validation labels differ')
                    m=probability_metrics(data.y[vi],z['validation_probs'])
                    B.need(abs(m['UAR']-best['validation']['UAR'])<1e-7,'Validation checkpoint metric mismatch')
                key=f'{fold}/{mode}/{seed}';fingerprint['checkpoints'][key]=h;fingerprint['predictions'][key]=B.sha(q)
    return fingerprint

def build_anchor(data,baseline,fold,seed,out,config_hash,device,batch):
    folder=out/'audio_anchors';folder.mkdir(exist_ok=True);p=folder/f'fold{fold}_seed{seed}.ptc'
    if p.exists():
        s=state_load(p);B.need(s['config_hash']==config_hash and s['ids']==data.ids.tolist(),'Anchor cache mismatch')
        return s['embedding'].numpy(),s['logits'].numpy()
    net=B.Model('audio').to(device)
    s=B.load_pt(baseline/f'fold_{fold}'/f'audio_seed{seed}'/'last.pt');net.load_state_dict(s['best_model']);net.eval().requires_grad_(False)
    emb=[];log=[]
    # Inference on all inputs is allowed: no labels or test metrics are used here.
    with torch.inference_mode():
        for start in range(0,len(data.ids),batch):
            ix=np.arange(start,min(start+batch,len(data.ids)))
            mid=torch.from_numpy(np.array(data.mid[ix],copy=True)).to(device,dtype=torch.float32)
            late=torch.from_numpy(np.array(data.late[ix],copy=True)).to(device,dtype=torch.float32)
            mask=torch.from_numpy(np.array(data.am[ix],copy=True)).to(device)
            w=net.mix.softmax(0);a=net.audio(w[0]*mid+w[1]*late,mask);al=net.audio_head(a)
            emb.append(a.cpu());log.append(al.cpu())
    emb=torch.cat(emb);log=torch.cat(log)
    B.need(torch.isfinite(emb).all().item() and torch.isfinite(log).all().item(),'Nonfinite anchor')
    # Ensure reuse reproduces baseline validation probabilities on this server.
    vi=common(data,fold,'validation')
    with np.load(baseline/f'fold_{fold}'/f'audio_seed{seed}'/'predictions.npz',allow_pickle=False) as z:
        B.need(np.allclose(log[vi].softmax(1).numpy(),z['validation_probs'],atol=2e-4,rtol=2e-4),'Audio anchor differs from baseline; check environment')
    state_save(p,{'config_hash':config_hash,'ids':data.ids.tolist(),'embedding':emb,'logits':log})
    del net,s
    if device.type=='cuda':torch.cuda.empty_cache()
    print(f'ANCHOR VERIFIED fold={fold} seed={seed}',flush=True)
    return emb.numpy(),log.numpy()

def batch_inputs(data,anchor,ix,device):
    def t(a,dtype):return torch.from_numpy(np.array(a[ix],copy=True)).to(device,dtype=dtype)
    return (t(anchor[0],torch.float32),t(anchor[1],torch.float32),t(data.face,torch.float32),t(data.fm,torch.bool))

def predict(net,data,anchor,ix,device,batch):
    net.eval();ps=[]
    with torch.inference_mode():
        for start in range(0,len(ix),batch):
            x=batch_inputs(data,anchor,ix[start:start+batch],device);logits,_=net(*x)
            B.need(torch.isfinite(logits).all().item(),'Nonfinite refiner output');ps.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(ps)

def train_variant(data,anchor,baseline,fold,seed,variant,args,out,config_hash,device):
    folder=out/f'fold_{fold}'/f'{variant}_seed{seed}';folder.mkdir(parents=True,exist_ok=True);last=folder/'last.ptc'
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=Refiner(variant).to(device);warm_start(net,baseline,fold,seed)
    face_params=[p for n,p in net.named_parameters() if n.startswith(('face.','face_head.')) and p.requires_grad]
    fusion_params=[p for n,p in net.named_parameters() if not n.startswith(('face.','face_head.')) and p.requires_grad]
    groups=[{'params':fusion_params,'lr':3e-4}]
    if face_params:groups.append({'params':face_params,'lr':1e-4})
    opt=torch.optim.AdamW(groups,weight_decay=1e-3)
    tr=common(data,fold,'train');vi=common(data,fold,'validation')
    cnt=np.bincount(data.y[tr],minlength=4);ce=nn.CrossEntropyLoss(weight=torch.tensor(len(tr)/(4*cnt),device=device,dtype=torch.float32))
    history=[];best=None;best_key=(-1.,float('-inf'));best_epoch=0;bad=0;start=1
    if last.exists():
        s=state_load(last);B.need(s['config_hash']==config_hash and s['variant']==variant,'Resume config mismatch')
        if s['finished']:
            print(f'RESUME SKIP fold={fold} seed={seed} {variant}',flush=True);return
        net.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);history=s['history'];best=s['best_model'];best_key=tuple(s['best_key']);best_epoch=s['best_epoch'];bad=s['bad'];start=s['epoch']+1;rng_restore(s['rng'])
    else:
        # Epoch zero is the verified audio baseline, available as a safe validation option.
        p=predict(net,data,anchor,vi,device,args.batch_size);m=probability_metrics(data.y[vi],p)
        best_key=(m['UAR'],-m['NLL']);best=copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()})
        history=[{'epoch':0,'validation':m,'train_loss':None,'seconds':0.}]
    for epoch in range(start,args.epochs+1):
        tick=time.time();net.train();order=np.random.default_rng(seed*100000+fold*1000+epoch).permutation(tr);loss_sum=0.
        for lo in range(0,len(order),args.batch_size):
            ix=order[lo:lo+args.batch_size];x=batch_inputs(data,anchor,ix,device);y=torch.from_numpy(data.y[ix].copy()).to(device,dtype=torch.long)
            opt.zero_grad(set_to_none=True);logits,fl=net(*x,augment=True);loss=ce(logits,y)
            if variant=='warm_av':loss=loss+.2*ce(fl,y)
            B.need(torch.isfinite(loss).item(),'Nonfinite training loss');loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();loss_sum+=float(loss.detach())*len(ix)
        p=predict(net,data,anchor,vi,device,args.batch_size);m=probability_metrics(data.y[vi],p);key=(m['UAR'],-m['NLL'])
        if key>best_key:
            best_key=key;best_epoch=epoch;bad=0;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':loss_sum/len(tr),'validation':m,'seconds':round(time.time()-tick,3)})
        finished=bad>=args.patience or epoch==args.epochs
        state_save(last,{'config_hash':config_hash,'variant':variant,'epoch':epoch,'model':net.state_dict(),'optimizer':opt.state_dict(),
                        'best_model':best,'best_epoch':best_epoch,'best_key':list(best_key),'history':history,'bad':bad,'finished':finished,'rng':rng_state()})
        B.write_json(folder/'history.json',history)
        print(f'fold={fold} seed={seed} {variant} epoch={epoch:02d} val_UAR={m["UAR"]:.4f} val_WA={m["WA"]:.4f} best={best_epoch} patience={bad}/{args.patience} sec={time.time()-tick:.1f}',flush=True)
        if finished:break
    del net,opt
    if device.type=='cuda':torch.cuda.empty_cache()

def baseline_probs(data,baseline,fold,seed,mode,part):
    p=baseline/f'fold_{fold}'/f'{mode}_seed{seed}'/'predictions.npz'
    expected=common(data,fold,'validation') if part=='validation' else data.folds[fold]['test']
    with np.load(p,allow_pickle=False) as z:
        ix=z[part+'_indices'];probs=z[part+'_probs']
        B.need(len(set(ix.tolist()))==len(ix),'Duplicate baseline indices')
        if mode=='face' and part=='test':
            B.need(np.array_equal(ix,expected[data.available[expected]]),'Face test IDs mismatch')
            # Neutral placeholder only for blending; caller explicitly falls back to audio.
            result=np.full((len(expected),4),.25,np.float32);result[data.available[expected]]=probs;return result
        B.need(np.array_equal(ix,expected),'Baseline prediction row order mismatch')
        return probs

def family_predictions(data,baseline,fold,part,args,out,config_hash,device):
    ix=common(data,fold,'validation') if part=='validation' else data.folds[fold]['test']
    families={n:[] for n in ['baseline_audio','baseline_av','late_fusion']+VARIANTS};face=[]
    for seed in SEEDS:
        families['baseline_audio'].append(baseline_probs(data,baseline,fold,seed,'audio',part))
        families['baseline_av'].append(baseline_probs(data,baseline,fold,seed,'av',part))
        face.append(baseline_probs(data,baseline,fold,seed,'face',part))
        anchor=build_anchor(data,baseline,fold,seed,out,config_hash,device,args.batch_size)
        for variant in VARIANTS:
            folder=out/f'fold_{fold}'/f'{variant}_seed{seed}';s=state_load(folder/'last.ptc')
            B.need(s['finished'] and s['config_hash']==config_hash,'Unfinished candidate')
            net=Refiner(variant).to(device);net.load_state_dict(s['best_model'])
            p=predict(net,data,anchor,ix,device,args.batch_size);families[variant].append(p)
            B.save_npz(folder/(part+'_predictions.npz'),indices=ix,ids=data.ids[ix],labels=data.y[ix],probabilities=p,best_epoch=np.array(s['best_epoch']))
            del net,s
    families={k:np.stack(v) for k,v in families.items() if k!='late_fusion'}
    audio=families['baseline_audio'];face=np.stack(face)
    for w in WEIGHTS:
        p=(1-w)*audio+w*face
        p[:,~data.available[ix],:]=audio[:,~data.available[ix],:]
        families[f'late_face_{w:.1f}']=p
    return ix,families

def select_validation(data,baseline,args,out,config_hash,device):
    selection={'config_hash':config_hash,'criterion':'per-fold three-seed ensemble validation UAR, then lower NLL; candidate-order tie-break',
               'test_scores_used':False,'folds':{}}
    for fold in range(5):
        ix,families=family_predictions(data,baseline,fold,'validation',args,out,config_hash,device)
        table={k:probability_metrics(data.y[ix],p.mean(0)) for k,p in families.items()}
        chosen=max(table,key=lambda k:(table[k]['UAR'],-table[k]['NLL']))
        selection['folds'][str(fold)]={'selected':chosen,'validation':table,'validation_indices':ix.tolist()}
        print('VALIDATION SELECTED',fold,chosen,'UAR',round(table[chosen]['UAR'],4),flush=True)
    p=out/'selection_lock.json'
    if p.exists():
        old=json.loads(p.read_text());B.need(old==selection,'Selection lock changed; stop before test evaluation')
    else:B.write_json(p,selection)
    return selection

def final_test(data,baseline,args,out,config_hash,selection,device):
    # No training, weights, or selection updates occur below this point.
    n=len(data.ids);oof={};perfold=[]
    for fold in range(5):
        ix,families=family_predictions(data,baseline,fold,'test',args,out,config_hash,device)
        families['validation_selected']=families[selection['folds'][str(fold)]['selected']]
        for name,p in families.items():
            if name not in oof:oof[name]=np.full((3,n,4),np.nan,np.float32)
            oof[name][:,ix,:]=p
            mask=data.available[ix]
            perfold.append({'fold':fold,'candidate':name,'common_ensemble':probability_metrics(data.y[ix][mask],p.mean(0)[mask]),
                            'all_ensemble':probability_metrics(data.y[ix],p.mean(0))})
    report={'selection':selection,'fold_results':perfold,'aggregate':{},'label_names':data.label_names,
            'population':'same 5468 face-available primary population; same original session folds',
            'interpretation':'Exploratory continuation after v1 test results were inspected; this is not a fresh untouched confirmatory test.',
            'limitations':['Frozen FER provenance and speaker identity qualifications unchanged.',
                'Four-class 5523 candidate inventory is not asserted to match every published IEMOCAP protocol.',
                'Selected validation scores are optimistic due to candidate/epoch selection.',
                'Missing-face subset has only 55 clips; inspect class supports.',
                'Model family may differ by outer fold; report the validation-selected procedure, not a single universal architecture.']}
    for name,p in oof.items():
        B.need(np.isfinite(p).all(),'Incomplete OOF predictions '+name)
        B.save_npz(out/f'oof_{name}.npz',ids=data.ids,labels=data.y,face_available=data.available,probabilities_by_seed=p)
        entry={}
        for subset,mask in [('common',data.available),('all',np.ones(n,bool)),('missing_face',~data.available)]:
            mm=[probability_metrics(data.y[mask],v[mask]) for v in p]
            entry[subset]={'per_seed':mm,'seed_mean':{k:float(np.mean([m[k] for m in mm])) for k in ['WA','UAR','macro_F1']},
                           'seed_std_population':{k:float(np.std([m[k] for m in mm])) for k in ['WA','UAR','macro_F1']},
                           'ensemble':probability_metrics(data.y[mask],p.mean(0)[mask])}
        report['aggregate'][name]=entry
    base=report['aggregate']['baseline_av']['common']['ensemble'];sel=report['aggregate']['validation_selected']['common']['ensemble']
    report['selected_vs_baseline_AV_percentage_points']={k:100*(sel[k]-base[k]) for k in ['WA','UAR','macro_F1']}
    B.write_json(out/'summary.json',report)
    with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ['.json','.npz','.py']:z.write(p,p.relative_to(out))
    print('FINAL VALIDATION-SELECTED COMMON RESULTS',json.dumps(sel,indent=2),flush=True)
    print('CHANGE VS V1 AV ENSEMBLE (percentage points)',json.dumps(report['selected_vs_baseline_AV_percentage_points']),flush=True)
    print('DONE',out/'review.zip',flush=True)

def selftest(device):
    torch.manual_seed(4);a=torch.randn(4,192,device=device);al=torch.randn(4,4,device=device)
    f=torch.randn(4,5,512,device=device);fm=torch.tensor([[1,0,1,0,1],[0,0,0,0,0],[0,1,0,0,0],[1,1,1,1,1]],device=device,dtype=torch.bool)
    for variant in VARIANTS:
        net=Refiner(variant).to(device).eval()
        with torch.no_grad():
            out,_=net(a,al,f,fm);B.need(torch.equal(out,al),'Zero-init audio anchoring failed')
            net.residual[-1].weight.normal_(0,.01)
            x,_=net(a,al,f,fm);y,_=net(a,al,f.masked_fill(~fm[:,:,None],float('nan')),fm)
            B.need(torch.isfinite(y).all().item() and torch.allclose(x,y,atol=1e-6),'Mask invariance')
            if variant!='audio_residual':B.need(torch.equal(x[1],al[1]),'Missing-face fallback')
            else:
                z,_=net(a,al,f*500,~fm);B.need(torch.equal(x,z),'Face-disabled control depends on faces')
        net.train();p,fl=net(a,al,f,fm,augment=True);loss=nn.functional.cross_entropy(p,torch.arange(4,device=device))
        if variant=='warm_av':loss=loss+.2*nn.functional.cross_entropy(fl,torch.arange(4,device=device))
        loss.backward();B.need(all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None),'Gradient failure')
        torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=3e-4).step()
    print('V2 SELF TEST PASSED: zero-init anchor, masks, fallback, face-disabled control, gradients.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--output',type=Path)
    ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--patience',type=int,default=8);ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--self-test-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.self_test_only:selftest(device);return
    B.need(device.type=='cuda','CUDA required');B.need(min(args.epochs,args.patience,args.batch_size)>0,'Invalid settings')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    B.need(B.sha(Path(B.__file__))==BASE_SHA,'Bundled baseline helper modified')
    root=args.root.resolve();baseline=root/'iemocap_baselines_v1';out=(args.output or root/'iemocap_improve_v2').resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        selftest(device);print('Verifying features and all baseline checkpoints...',flush=True);data=B.Data(root)
        fp=preflight_baseline(data,baseline)
        config={'script_sha256':B.sha(Path(__file__)),'base_source_sha256':BASE_SHA,'inputs':data.fingerprints,'baseline':fp,
                'torch':str(torch.__version__),'numpy':str(np.__version__),'seeds':SEEDS,'variants':VARIANTS,'late_fusion_weights':WEIGHTS,
                'epochs':args.epochs,'patience':args.patience,'batch_size':args.batch_size,'fusion_lr':3e-4,'face_lr':1e-4,
                'optimizer':'AdamW weight_decay=.001, clip=5','warm_av_face_aux':.2,'face_dropout':.2,
                'audio':'frozen same-fold same-seed v1 audio anchor','face':'same-fold same-seed v1 face warm start',
                'train_validation_population':'same common face-available subset as v1','checkpoint_criterion':'UAR then NLL on validation only',
                'selector':'per-fold ensemble validation selection, all seeds retained','test_exposure':'v1 tests already inspected; exploratory continuation'}
        cp=out/'config.json'
        if cp.exists():B.need(json.loads(cp.read_text())==config,'Input/config changed; choose new output directory')
        else:B.write_json(cp,config)
        config_hash=B.sha(cp);(out/'source_train.py').write_bytes(Path(__file__).read_bytes());(out/'source_base.py').write_bytes(Path(B.__file__).read_bytes())
        print('PREFLIGHT PASSED: 45 new small-model runs; existing audio/AV/late-fusion candidates reused.',flush=True)
        for fold in range(5):
            for seed in SEEDS:
                anchor=build_anchor(data,baseline,fold,seed,out,config_hash,device,args.batch_size)
                for variant in VARIANTS:train_variant(data,anchor,baseline,fold,seed,variant,args,out,config_hash,device)
        print('ALL TRAINING FINISHED. Selecting on validation only...',flush=True)
        selection=select_validation(data,baseline,args,out,config_hash,device)
        print('SELECTION LOCKED. Starting fixed test evaluation...',flush=True)
        final_test(data,baseline,args,out,config_hash,selection,device);(out/'FAILED.json').unlink(missing_ok=True)
    except Exception as e:
        B.write_json(out/'FAILED.json',{'error':str(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
