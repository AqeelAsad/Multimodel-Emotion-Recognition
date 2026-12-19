#!/usr/bin/env python3
import argparse,fcntl,json,os,shutil,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import train_iemocap_poolface_v3 as V3
B=V3.B

class TemporalAudio(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU(),nn.Dropout(.2))
        # Retain the original explicit normalized frame position (129th channel).
        self.conv=nn.Conv1d(129,129,5,padding=2)
        self.attention=nn.Sequential(nn.Linear(129,64),nn.Tanh(),nn.Linear(64,1))
        self.output=nn.Sequential(nn.LayerNorm(258),nn.Linear(258,192),nn.GELU(),nn.Dropout(.2))
    def forward(self,x,mask):
        lengths=mask.sum(1);present=lengths>0;out=x.new_zeros((len(x),192))
        if not bool(present.any()):return out
        ix=present.nonzero(as_tuple=True)[0];xs=x[ix];ms=mask[ix];ls=lengths[ix];width=int(ls.max());compact=x.new_zeros((len(ix),width,129))
        r,c=ms.nonzero(as_tuple=True);dest=ms.long().cumsum(1)[r,c]-1
        z=self.project(xs[r,c]);pos=(c.to(x.dtype)/max(x.shape[1]-1,1)).unsqueeze(1)
        compact[r,dest]=torch.cat([z,pos],1)
        good=torch.arange(width,device=x.device)[None,:]<ls[:,None]
        h=compact+nn.functional.gelu(self.conv(compact.transpose(1,2)).transpose(1,2))
        h=torch.where(good[:,:,None],h,torch.zeros_like(h))
        scores=self.attention(h).squeeze(-1).masked_fill(~good,-torch.inf);w=scores.softmax(1)[:,:,None]
        mean=(w*h).sum(1);std=((w*(h-mean[:,None]).square()).sum(1)+1e-5).sqrt()
        result=self.output(torch.cat([mean,std],1));return out.index_copy(0,ix,result)

class TemporalModel(V3.PooledModel):
    def __init__(self,mode):
        super().__init__(mode)
        if mode!='face':
            # Preserve non-audio initial parameters and post-construction RNG state.
            old_project=self.audio.project
            with torch.random.fork_rng(devices=[]):self.audio=TemporalAudio(1024)
            self.audio.project=old_project
B.Model=TemporalModel

def selftest(device):
    B.selftest(device)
    torch.manual_seed(77);old=V3.PooledModel('av');rng=torch.get_rng_state()
    torch.manual_seed(77);new=TemporalModel('av');after=torch.get_rng_state()
    for k,v in old.state_dict().items():
        if not k.startswith('audio.') or k.startswith('audio.project.'):
            B.need(torch.equal(v,new.state_dict()[k]),'Unchanged initialization differs: '+k)
    B.need(torch.equal(rng,after),'Initialization changed RNG state')
    net=TemporalAudio(8).to(device).eval();x=torch.randn(3,7,8,device=device,requires_grad=True);mask=torch.tensor([[1,0,1,0,1,0,0],[1,0,0,0,0,0,0],[0,0,0,0,0,0,0]],device=device,dtype=torch.bool)
    corrupt=x.masked_fill(~mask[:,:,None],float('nan'));a=net(x,mask);b=net(corrupt,mask);B.need(torch.allclose(a,b,atol=1e-6),'Masked NaNs affect audio')
    B.need(torch.equal(a[2],torch.zeros_like(a[2])),'All-missing audio nonzero')
    B.need(torch.allclose(a[1],net(x[1:2],mask[1:2])[0],atol=1e-6),'Batch padding changes valid output')
    a.sum().backward();B.need(torch.isfinite(x.grad).all() and not x.grad[~mask].any(),'Invalid-slot gradients')
    xx=torch.randn(1,9,8,device=device);mm=torch.ones((1,9),device=device,dtype=torch.bool)
    B.need(not torch.allclose(net(xx,mm),net(xx.flip(1),mm)),'Temporal order ignored')
    print('V10 TESTS PASSED: masks, singleton/empty, padding, order, fallback, gradients, preserved non-audio/project initialization and RNG.',flush=True)

def run_report(data,args,out,config_hash,device,baseline):
    rows=[]
    for fold in range(5):
        folder=out/f'fold_{fold}/av_seed0';p=folder/'last.pt';B.need((folder/'last.sha256').read_text().strip()==B.sha(p),'Checkpoint checksum');state=B.load_pt(p);B.need(state['finished'] and state['config_hash']==config_hash,'Incomplete run')
        net=TemporalModel('av').to(device);net.load_state_dict(state['best_model'],strict=True)
        vi=data.folds[fold]['validation'];vi=vi[data.available[vi]];met,prob=B.evaluate(net,data,vi,device,args.batch_size)
        with np.load(baseline/f'fold_{fold}/av_seed0/predictions.npz') as z:
            B.need(np.array_equal(z['validation_indices'],vi) and np.array_equal(z['validation_labels'],data.y[vi]),'Baseline alignment');oldprob=z['validation_probs'].copy()
        old=B.metric(data.y[vi],oldprob);old['loss']=float(-np.log(np.maximum(oldprob[np.arange(len(vi)),data.y[vi]],1e-12)).mean())
        B.save_npz(folder/'validation.npz',indices=vi,ids=data.ids[vi],labels=data.y[vi],v3_probabilities=oldprob,v10_probabilities=prob)
        r=dict(fold=fold,seed=0,best_epoch=state['best_epoch'],v3=old,v10=met,delta_pp={k:100*(met[k]-old[k]) for k in ['WA','UAR','macro_F1']},prediction_sha256=B.sha(folder/'validation.npz'));B.write_json(folder/'comparison.json',r);rows.append(r);del net,state
        if device.type=='cuda':torch.cuda.empty_cache()
    means={name:{k:float(np.mean([r[name][k] for r in rows])) for k in ['WA','UAR','macro_F1','loss']} for name in ['v3','v10']};delta={k:100*(means['v10'][k]-means['v3'][k]) for k in ['WA','UAR','macro_F1']};wins=sum(r['delta_pp']['UAR']>0 for r in rows)
    report=dict(seed=0,common_population=5468,folds=rows,fold_means=means,delta_pp=delta,positive_UAR_folds=wins,resource_gate=dict(passed=delta['UAR']>=1. and wins>=4 and delta['WA']>=0,criteria='Mean validation UAR gain >=1pp, >=4/5 positive UAR folds, mean WA nonnegative; practical resource rule, not significance'),test_scoring_performed=False,additional_seeds_started=False,limitations=['Exploratory after prior test exposure.','Validation used for checkpoint selection; single-seed pilot.','Only audio encoder module replaced; parameter count/optimization dynamics differ.','This is V6-style temporal pooling adapted to V3 192-d interface and position channel, not identical V6 architecture.','Original 5523 candidate / 5468 common protocol preserved; eight restored rows are outside this matched experiment.'])
    B.write_json(out/'summary.json',report)
    with zipfile.ZipFile(out/'review.zip.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ['.json','.npz','.py','.md']:z.write(p,p.relative_to(out))
    os.replace(out/'review.zip.tmp',out/'review.zip');print('FINAL V10 VALIDATION',json.dumps(report,indent=2),flush=True);print('DONE',out/'review.zip')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--self-test-only',action='store_true');args=ap.parse_args();args.epochs=50;args.patience=10;args.batch_size=32;args.lr=.0003;args.seeds=[0]
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.self_test_only:selftest(device);return
    B.need(device.type=='cuda','CUDA required');B.need(B.sha(Path(B.__file__))==V3.BASE_SHA,'Original training helper changed')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    root=args.root.resolve();out=root/'iemocap_v3_temporal_v10_results';out.mkdir(exist_ok=True);lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selftest(device);data=B.Data(root);baseline=root/'iemocap_poolface_v3';expected=json.loads((Path(__file__).parent/'expected.json').read_text());cfg=json.loads((baseline/'config.json').read_text())
    B.need(B.sha(baseline/'config.json')==expected['config'] and B.sha(baseline/'source_train.py')==expected['source'],'V3 baseline differs');B.need(cfg['inputs']==data.fingerprints,'Feature provenance differs')
    for key in ['epochs','patience','batch_size','lr']:B.need(cfg[key]==getattr(args,key),'Training setting differs '+key)
    refs={}
    for fold in range(5):
        p=baseline/f'fold_{fold}/av_seed0/predictions.npz';refs[str(fold)]=B.sha(p);B.need(refs[str(fold)]==expected['predictions'][str(fold)],'Baseline predictions changed')
        vi=data.folds[fold]['validation'];vi=vi[data.available[vi]]
        with np.load(p) as z:B.need(np.array_equal(vi,z['validation_indices']) and np.array_equal(data.y[vi],z['validation_labels']),'Baseline rows changed')
    torch.manual_seed(0);old=V3.PooledModel('av');torch.manual_seed(0);new=TemporalModel('av');counts={'v3_total':sum(p.numel() for p in old.parameters()),'v10_total':sum(p.numel() for p in new.parameters()),'v3_audio':sum(p.numel() for p in old.audio.parameters()),'v10_audio':sum(p.numel() for p in new.audio.parameters())};del old,new
    config=dict(script=B.sha(Path(__file__)),base=B.sha(Path(B.__file__)),v3_source=B.sha(Path(V3.__file__)),inputs=data.fingerprints,reference=expected,epochs=50,patience=10,batch_size=32,lr=.0003,weight_decay=.001,seeds=[0],loss='Class-weighted fused CE + .2 audio CE + .2 undropped-face CE; face dropout .2; clip5',population='V3 common train/validation 5468 of 5523 candidates',parameter_counts=counts,change='Audio encoder only: compact valid frames and original position channel; residual temporal Conv5; attentive mean/std; output192',resource_gate='UAR>=+1pp, positive>=4/5, WA>=0; no automatic continuation')
    cp=out/'config.json'
    if cp.exists():B.need(json.loads(cp.read_text())==config,'Resume config mismatch')
    else:B.write_json(cp,config)
    ch=B.sha(cp)
    for p in Path(__file__).parent.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.md']:shutil.copyfile(p,out/('source_'+p.name))
    print('PREFLIGHT PASSED: FIVE validation-only joint AV runs, seed0; original V3 features/loss/settings.',flush=True)
    for fold in range(5):B.train_run(data,fold,0,'av',args,out,ch,device)
    run_report(data,args,out,ch,device,baseline)
if __name__=='__main__':main()
