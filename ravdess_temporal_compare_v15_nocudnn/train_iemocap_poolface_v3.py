#!/usr/bin/env python3
"""Single architectural replacement: V1 AV face sequence -> masked mean/std.
All optimizer, loss, fold and checkpoint-selection rules inherited from V1.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time,traceback,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import iemocap_poolface_v3_base as B
BASE_SHA='9435c40c13a92428cb2de57e22460c40c3453c4819e271c200dd4664c08d0a89'
OriginalModel=B.Model

class FacePool(nn.Module):
    def __init__(self):
        super().__init__();self.project=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192),nn.GELU(),nn.Dropout(.2))
    @staticmethod
    def statistics(x,mask):
        count=mask.sum(1,keepdim=True).clamp_min(1).to(x.dtype)
        safe=torch.where(mask[:,:,None],x,torch.zeros_like(x))
        mean=safe.sum(1)/count
        centered=torch.where(mask[:,:,None],safe-mean[:,None,:],torch.zeros_like(safe))
        var=(centered*centered).sum(1)/count
        std=torch.where(var>0,torch.sqrt(var.clamp_min(1e-12)),torch.zeros_like(var))
        return torch.cat([mean,std],1)
    def forward(self,x,mask):
        present=mask.any(1);out=x.new_zeros((len(x),192))
        if not present.any():return out
        ix=present.nonzero(as_tuple=True)[0]
        return out.index_copy(0,ix,self.project(self.statistics(x[ix],mask[ix])))

class PooledModel(OriginalModel):
    def __init__(self,mode):
        super().__init__(mode)
        if mode!='audio':
            # Preserve all original non-face parameter initializations and post-init RNG.
            with torch.random.fork_rng(devices=[]):self.face=FacePool()

B.Model=PooledModel

def selftest(device):
    B.selftest(device)
    torch.manual_seed(3);x=torch.randn(4,5,512,device=device,requires_grad=True)
    mask=torch.tensor([[1,0,1,0,1],[0,0,0,0,0],[0,0,1,0,0],[1,1,1,1,1]],device=device,dtype=torch.bool)
    s=FacePool.statistics(x,mask)
    for i in [0,2,3]:
        valid=x[i,mask[i]];expected=torch.cat([valid.mean(0),valid.std(0,unbiased=False)])
        B.need(torch.allclose(s[i],expected,atol=1e-6),'Pooling statistics mismatch')
    pool=FacePool().to(device).eval();p=torch.tensor([4,2,0,3,1],device=device)
    B.need(torch.allclose(pool(x,mask),pool(x[:,p],mask[:,p]),atol=1e-6),'Pooling permutation invariance failed')
    pool(x,mask).sum().backward();B.need(torch.isfinite(x.grad).all().item(),'Nonfinite singleton/missing gradients')
    torch.manual_seed(77);old=OriginalModel('av');old_rng=torch.get_rng_state()
    torch.manual_seed(77);new=PooledModel('av');new_rng=torch.get_rng_state()
    for k,v in old.state_dict().items():
        if not k.startswith('face.'):B.need(torch.equal(v,new.state_dict()[k]),'Unchanged parameter initialization differs '+k)
    B.need(torch.equal(old_rng,new_rng),'Post-initialization RNG differs')
    print('V3 TESTS PASSED: masked statistics, singleton/empty frames, permutation invariance, unchanged non-face initialization.',flush=True)

def preflight(data,baseline,args):
    cfg=json.loads((baseline/'config.json').read_text())
    B.need(cfg['script_sha256']==BASE_SHA and B.sha(baseline/'source_train.py')==BASE_SHA,'Baseline source mismatch')
    B.need(cfg['inputs']==data.fingerprints,'Baseline input hashes differ')
    for key in ['epochs','patience','batch_size','lr','seeds']:B.need(cfg[key]==getattr(args,key),'Training setting differs from V1: '+key)
    fp={'config':B.sha(baseline/'config.json'),'predictions':{},'oof':{}}
    for fold in range(5):
        vi=data.folds[fold]['validation'];vi=vi[data.available[vi]]
        for seed in args.seeds:
            p=baseline/f'fold_{fold}'/f'av_seed{seed}'/'predictions.npz';fp['predictions'][f'{fold}/{seed}']=B.sha(p)
            with np.load(p,allow_pickle=False) as z:
                B.need(np.array_equal(z['validation_indices'],vi) and np.array_equal(z['validation_labels'],data.y[vi]),'Baseline validation rows mismatch')
    for seed in args.seeds:fp['oof'][str(seed)]=B.sha(baseline/f'oof_av_seed{seed}.npz')
    return fp

def evaluate_all(data,args,out,config_hash,device,baseline):
    arrays=[];old_arrays=[];runs=[]
    for seed in args.seeds:
        oof=np.full((len(data.ids),4),np.nan,np.float32)
        for fold in range(5):
            folder=out/f'fold_{fold}'/f'av_seed{seed}';p=folder/'last.pt'
            B.need((folder/'last.sha256').read_text().strip()==B.sha(p),'Checkpoint checksum mismatch')
            s=B.load_pt(p);B.need(s['finished'] and s['config_hash']==config_hash,'Incomplete run')
            net=PooledModel('av').to(device);net.load_state_dict(s['best_model'])
            vi=data.folds[fold]['validation'];vi=vi[data.available[vi]];ix=data.folds[fold]['test']
            vm,vp=B.evaluate(net,data,vi,device,args.batch_size);tm,tp=B.evaluate(net,data,ix,device,args.batch_size);oof[ix]=tp
            B.save_npz(folder/'predictions.npz',test_indices=ix,test_ids=data.ids[ix],test_labels=data.y[ix],test_probs=tp,validation_indices=vi,validation_labels=data.y[vi],validation_probs=vp)
            row={'fold':fold,'seed':seed,'best_epoch':s['best_epoch'],'validation':vm,'test_all':tm,'test_common':B.metric(data.y[ix][data.available[ix]],tp[data.available[ix]])}
            B.write_json(folder/'metrics.json',row);runs.append(row);del net,s
            if device.type=='cuda':torch.cuda.empty_cache()
        B.need(np.isfinite(oof).all(),'Incomplete test coverage')
        B.save_npz(out/f'oof_av_seed{seed}.npz',ids=data.ids,labels=data.y,face_available=data.available,probabilities=oof);arrays.append(oof)
        with np.load(baseline/f'oof_av_seed{seed}.npz',allow_pickle=False) as z:
            B.need(np.array_equal(z['ids'],data.ids) and np.array_equal(z['labels'],data.y) and np.array_equal(z['face_available'],data.available),'Baseline OOF alignment mismatch')
            old_arrays.append(z['probabilities'])
    report={'runs':runs,'aggregate':{},'label_names':data.label_names,'change':'Face sequence encoder replaced by masked raw-feature mean/std + LayerNorm + Linear(1024,192) + GELU + dropout .2.',
            'selection':'Validation UAR then lower validation CE; all 3 seeds retained; no model-family/test-based selection.',
            'limitations':['Exploratory continuation after prior test exposure, not an untouched confirmatory test.',
              'Pooling removes temporal order and changes face parameter count; this is an encoder replacement, not a parameter-matched ablation.',
              'Same seeds and non-face initialization are preserved; later dropout RNG consumption and optimization trajectories can differ.',
              'Original FER provenance, speaker identity and candidate-population qualifications remain.']}
    for name,ps in [('v3_poolface',arrays),('v1_av_reference',old_arrays)]:
        stack=np.stack(ps);entry={}
        for part,mask in [('common',data.available),('all',np.ones(len(data.ids),bool)),('missing_face',~data.available)]:
            mm=[B.metric(data.y[mask],p[mask]) for p in stack]
            entry[part]={'per_seed':mm,'seed_mean':{k:float(np.mean([m[k] for m in mm])) for k in ['WA','UAR','macro_F1']},
                         'seed_std_population':{k:float(np.std([m[k] for m in mm])) for k in ['WA','UAR','macro_F1']},'ensemble':B.metric(data.y[mask],stack.mean(0)[mask])}
        report['aggregate'][name]=entry
    new=report['aggregate']['v3_poolface']['common'];old=report['aggregate']['v1_av_reference']['common']
    report['change_percentage_points']={part:{k:100*(new[part][k]-old[part][k]) for k in ['WA','UAR','macro_F1']} for part in ['seed_mean','ensemble']}
    B.write_json(out/'summary.json',report)
    with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ['.json','.npz','.py']:z.write(p,p.relative_to(out))
    print('FINAL V3 COMMON RESULTS',json.dumps(new,indent=2),flush=True);print('CHANGE VS V1',json.dumps(report['change_percentage_points'],indent=2),flush=True);print('DONE',out/'review.zip',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test-only',action='store_true');args=ap.parse_args()
    args.epochs=50;args.patience=10;args.batch_size=32;args.lr=3e-4;args.seeds=[0,1,2]
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.self_test_only:selftest(device);return
    B.need(device.type=='cuda','CUDA required');B.need(B.sha(Path(B.__file__))==BASE_SHA,'Bundled helper changed')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    root=args.root.resolve();out=root/'iemocap_poolface_v3';baseline=root/'iemocap_baselines_v1';out.mkdir(exist_ok=True)
    import fcntl
    lock=(out/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        selftest(device);print('Verifying input features and V1 protocol...',flush=True);data=B.Data(root);reference=preflight(data,baseline,args)
        config={'script_sha256':B.sha(Path(__file__)),'base_sha256':BASE_SHA,'inputs':data.fingerprints,'baseline_reference':reference,
                'epochs':50,'patience':10,'batch_size':32,'lr':.0003,'seeds':[0,1,2],'torch':str(torch.__version__),'numpy':str(np.__version__),
                'architecture_change':'face BiGRU/attention replaced by masked mean+population std, LayerNorm(1024), Linear(1024,192), GELU, Dropout(.2)',
                'training':'V1 joint AV training from initialization; same common subsets, class weights, losses, optimizer and selection',
                'test_exposure':'exploratory continuation'}
        cp=out/'config.json'
        if cp.exists():B.need(json.loads(cp.read_text())==config,'Resume config mismatch')
        else:B.write_json(cp,config)
        (out/'source_train.py').write_bytes(Path(__file__).read_bytes());(out/'source_base.py').write_bytes(Path(B.__file__).read_bytes());ch=B.sha(cp)
        print('PREFLIGHT PASSED: 15 AV runs, 5 folds x 3 seeds. Test scoring deferred.',flush=True)
        for fold in range(5):
            for seed in args.seeds:B.train_run(data,fold,seed,'av',args,out,ch,device)
        print('ALL 15 CHECKPOINTS SELECTED. Fixed evaluation begins.',flush=True)
        evaluate_all(data,args,out,ch,device,baseline);(out/'FAILED.json').unlink(missing_ok=True)
    except Exception as e:B.write_json(out/'FAILED.json',{'error':str(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
