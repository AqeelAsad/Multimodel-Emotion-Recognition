"""Original train_run; only class-count constants changed 4 -> 8."""
from iemocap_poolface_v3_base import *

def train_run(data,fold,seed,mode,args,out,config_hash,device):
    folder=out/f'fold_{fold}'/f'{mode}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt';receipt=folder/'last.sha256'
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=Model(mode).to(device);opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-3)
    tr=data.folds[fold]['train'];tr=tr[data.available[tr]]
    va=data.folds[fold]['validation'];va=va[data.available[va]]
    counts=np.bincount(data.y[tr],minlength=8);weights=len(tr)/(8*counts)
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
