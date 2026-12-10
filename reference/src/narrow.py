import torch
from torch import nn
from torch.nn import functional as F
H=32
class STGCN(nn.Module):
 def __init__(self,residual=False):
  super().__init__();self.times=nn.ModuleList([nn.Conv2d(1 if i==0 else H,2*H,(1,3)) for i in range(4)])
  self.spaces=nn.ParameterList([nn.Parameter(torch.empty(3,H,H)) for _ in range(2)]);self.space_biases=nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(2)]);self.head=nn.Linear(H*4,12)
  for p in self.spaces:nn.init.xavier_uniform_(p)
  self.residual=residual
  if residual:
   self.res_u=nn.ParameterList([nn.Parameter(torch.randn(3*H,2)*.01) for _ in range(2)]);self.res_v=nn.ParameterList([nn.Parameter(torch.zeros(2,H)) for _ in range(2)])
 def residuals(self):return [(a@b).reshape(3,H,H) for a,b in zip(self.res_u,self.res_v)] if self.residual else []
 def forward(self,x,S,temporal=False):
  last=x[:,0,:,-1:];h=x
  for block in range(2):
   a,b=self.times[block*2](h).chunk(2,1);h=a*torch.sigmoid(b)
   if temporal:t1=-h;t2=h
   else:t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h
   kernel=self.spaces[block]
   if self.residual:kernel=kernel+(self.res_u[block]@self.res_v[block]).reshape(3,H,H)
   h=F.relu(torch.einsum('kbhnt,khc->bcnt',torch.stack([h,t1,t2]),kernel)+self.space_biases[block][None,:,None,None])
   a,b=self.times[block*2+1](h).chunk(2,1);h=a*torch.sigmoid(b)
  return last+self.head(h.permute(0,2,1,3).flatten(2))

class Dyn(STGCN):
 def __init__(self):
  super().__init__(True);self.gates=nn.ModuleList([nn.Linear(32,3) for _ in range(2)]);self.track_gates=False
  for layer in self.gates:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
 def forward(self,x,S,temporal=False):
  last=x[:,0,:,-1:];h=x;collected=[]
  for block in range(2):
   a,b=self.times[2*block](h).chunk(2,1);h=a*torch.sigmoid(b);t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h;terms=torch.stack([h,t1,t2])
   state=h.mean(2).transpose(1,2);gate=1+torch.tanh(self.gates[block](state));R=(self.res_u[block]@self.res_v[block]).reshape(3,32,32)
   base=torch.einsum('kbhnt,khc->bcnt',terms,self.spaces[block]);res=torch.einsum('kbhnt,khc->kbcnt',terms,R)
   gate_used=gate.to(res.dtype);res=(res*gate_used.permute(2,0,1)[:,:,None,None,:]).sum(0)
   h=F.relu(base+res+self.space_biases[block][None,:,None,None]);a,b=self.times[2*block+1](h).chunk(2,1);h=a*torch.sigmoid(b)
   if self.track_gates:collected.append(gate_used.detach())
  if self.track_gates:self.last_gates=collected
  return last+self.head(h.permute(0,2,1,3).flatten(2))
