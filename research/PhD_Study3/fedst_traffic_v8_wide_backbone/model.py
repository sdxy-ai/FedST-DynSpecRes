"""Original two-block Chebyshev-STGCN widened uniformly, with channel LayerNorm."""
import torch
from torch import nn
from torch.nn import functional as F
H=88
class Wide(nn.Module):
 def __init__(self,arm='fedavg'):
  super().__init__();self.arm=arm;self.residual=arm in ['specres','dynspec'];self.track_gates=False
  self.times=nn.ModuleList([nn.Conv2d(1 if i==0 else H,2*H,(1,3)) for i in range(4)])
  self.spaces=nn.ParameterList([nn.Parameter(torch.empty(3,H,H)) for _ in range(2)])
  self.space_biases=nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(2)])
  self.head=nn.Linear(H*4,12);self.norms=nn.ModuleList([nn.LayerNorm(H) for _ in range(2)])
  for p in self.spaces:nn.init.xavier_uniform_(p)
  if self.residual:
   self.res_u=nn.ParameterList([nn.Parameter(torch.randn(3*H,2)*.01) for _ in range(2)])
   self.res_v=nn.ParameterList([nn.Parameter(torch.zeros(2,H)) for _ in range(2)])
  if arm=='dynspec':
   self.gates=nn.ModuleList([nn.Linear(H,3) for _ in range(2)])
   for g in self.gates:nn.init.zeros_(g.weight);nn.init.zeros_(g.bias)
 def residuals(self):return [(u@v).reshape(3,H,H) for u,v in zip(self.res_u,self.res_v)] if self.residual else []
 def forward(self,x,S):
  last=x[:,0,:,-1:];h=x;collection=[]
  for b in range(2):
   a,z=self.times[2*b](h).chunk(2,1);h=a*torch.sigmoid(z)
   t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h
   terms=torch.stack([h,t1,t2]);kernel=self.spaces[b]
   if self.arm=='dynspec':
    g=1+torch.tanh(self.gates[b](h.mean(2).transpose(1,2)))
    residual=(self.res_u[b]@self.res_v[b]).reshape(3,H,H)
    base=torch.einsum('kbhnt,khc->bcnt',terms,kernel)
    extra=torch.einsum('kbhnt,khc->kbcnt',terms,residual)
    g=g.to(extra.dtype);value=base+(extra*g.permute(2,0,1)[:,:,None,None,:]).sum(0)
    if self.track_gates:collection.append(g.detach())
   else:
    if self.residual:kernel=kernel+(self.res_u[b]@self.res_v[b]).reshape(3,H,H)
    value=torch.einsum('kbhnt,khc->bcnt',terms,kernel)
   h=F.relu(value+self.space_biases[b][None,:,None,None])
   a,z=self.times[2*b+1](h).chunk(2,1);h=a*torch.sigmoid(z)
   h=self.norms[b](h.permute(0,2,3,1)).permute(0,3,1,2)
  if self.track_gates:self.last_gates=collection
  return last+self.head(h.permute(0,2,1,3).flatten(2))
