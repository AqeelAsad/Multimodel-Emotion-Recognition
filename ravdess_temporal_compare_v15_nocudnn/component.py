import torch
from torch import nn
import train as T
B=T.B
VARIANTS=('no_conv','uniform_pool')

class AblatedAudio(nn.Module):
    def __init__(self,original,variant):
        super().__init__();B.need(variant in VARIANTS,'Unknown variant');self.variant=variant
        self.project=original.project;self.output=original.output
        if variant!='no_conv':self.conv=original.conv
        if variant!='uniform_pool':self.attention=original.attention
    def forward(self,x,mask):
        lengths=mask.sum(1);present=lengths>0;out=x.new_zeros((len(x),192))
        if not bool(present.any()):return out
        ix=present.nonzero(as_tuple=True)[0];xs=x[ix];ms=mask[ix];ls=lengths[ix];width=int(ls.max());compact=x.new_zeros((len(ix),width,129))
        r,c=ms.nonzero(as_tuple=True);dest=ms.long().cumsum(1)[r,c]-1
        z=self.project(xs[r,c]);pos=(c.to(x.dtype)/max(x.shape[1]-1,1)).unsqueeze(1)
        compact[r,dest]=torch.cat([z,pos],1)
        good=torch.arange(width,device=x.device)[None,:]<ls[:,None]
        h=compact if self.variant=='no_conv' else compact+nn.functional.gelu(self.conv(compact.transpose(1,2)).transpose(1,2))
        h=torch.where(good[:,:,None],h,torch.zeros_like(h))
        if self.variant=='uniform_pool':w=(good.to(x.dtype)/ls[:,None].to(x.dtype))[:,:,None]
        else:
            scores=self.attention(h).squeeze(-1).masked_fill(~good,-torch.inf);w=scores.softmax(1)[:,:,None]
        mean=(w*h).sum(1);std=((w*(h-mean[:,None]).square()).sum(1)+1e-5).sqrt()
        return out.index_copy(0,ix,self.output(torch.cat([mean,std],1)))
