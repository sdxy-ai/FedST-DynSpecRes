import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v1';V2=HERE.parent/'fedst_traffic_v2'
spec=importlib.util.spec_from_file_location('traffic2',V2/'run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);v=p.v
ARMS=['specres','fedrep','ditto','dynspec'];PRIVATE=('res_u.','res_v.','gates.')
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def shared(x,arm):return {k:z for k,z in x.items() if not k.startswith(PRIVATE) and not (arm=='fedrep' and k.startswith('head.'))}

class Dyn(v.STGCN):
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
def make(arm):return Dyn() if arm=='dynspec' else v.STGCN(arm=='specres')

def original_initialization(clients):
 v.seed(73);initial=v.cpu_state(v.STGCN());old_check=v.startup(clients,initial)
 for _ in range(32):v.STGCN()
 templates=[]
 for _ in range(8):
  m=v.STGCN(True);m.load_state_dict(initial,strict=False);templates.append(v.cpu_state(m))
 return initial,templates,old_check

def startup(initial,templates,c):
 a=v.STGCN().cuda();s=v.STGCN(True).cuda();d=Dyn().cuda();a.load_state_dict(initial);s.load_state_dict(templates[0]);d.load_state_dict(templates[0],strict=False)
 for m in [a,s,d]:m.eval()
 x=c['train'][:2,:,:12].unsqueeze(1);y=c['train'][:2,:,12:];d.track_gates=True;aa=a(x,c['S']);ss=s(x,c['S']);dd=d(x,c['S']);err=max(float((aa-ss).abs().max().detach()),float((aa-dd).abs().max().detach()));assert err==0 and all(torch.equal(g,torch.ones_like(g)) for g in d.last_gates)
 loss=F.l1_loss(dd,y);loss.backward();g0=sum(float(q.grad.norm()) for layer in d.gates for q in layer.parameters());assert g0==0
 opt=torch.optim.Adam(d.res_v.parameters(),lr=.003);opt.step();d.zero_grad(set_to_none=True);F.l1_loss(d(x,c['S']),y).backward();g1=sum(float(q.grad.norm()) for layer in d.gates for q in layer.parameters());assert g1>0
 before={k:q.detach().clone() for k,q in d.named_parameters() if k.startswith(PRIVATE)};d.load_state_dict(initial,strict=False);assert all(torch.equal(before[k],q) for k,q in d.named_parameters() if k in before)
 return dict(initial_prediction_max_difference=err,initial_gate_gradient=g0,gate_gradient_after_V_update=g1,initial_gate_one=True,private_broadcast_preserved=True,initializer_replayed_32_preceding_models=True)

def train_epoch(m,opt,c,rnd,cid,epoch,active='all',reference=None):
 for name,z in m.named_parameters():z.requires_grad_(active=='all' or (name.startswith('head.') if active=='head' else not name.startswith('head.')))
 gen=torch.Generator(device='cuda:0').manual_seed(73000019+rnd*100003+cid*1009+epoch*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');m.train();loss_sum=torch.zeros((),device='cuda:0');count=0
 for pos in range(0,len(order),1024):
  b=c['train'][order[pos:pos+1024]];opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(b[:,:,:12].unsqueeze(1),c['S'])
  fit=F.l1_loss(pred.float(),b[:,:,12:]);loss=fit
  if m.residual:loss=loss+.0005*sum(z.square().sum() for z in m.residuals())
  if isinstance(m,Dyn):loss=loss+.0005*sum(z.square().sum() for layer in m.gates for z in layer.parameters())
  if reference is not None:loss=loss+.005*sum((z-reference[name]).square().sum() for name,z in m.named_parameters())
  loss.backward();opt.step();loss_sum+=fit.detach()*len(b);count+=len(b)
 value=float(loss_sum/count);assert np.isfinite(value);return value

@torch.no_grad()
def fp32_eval(m,c):
 m.eval();ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0
 for offset in range(0,len(c['dev']),512):
  b=c['dev'][offset:offset+512];error=(m(b[:,:,:12].unsqueeze(1),c['S'])-b[:,:,12:])*c['std'];ab+=error.abs().sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
 a=(ab/count).cpu().numpy();s=(sq/count).cpu().numpy();return dict(mae=float(a.mean()),rmse=float(np.sqrt(s.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]))

@torch.no_grad()
def gate_diagnostics(checkpoint,clients):
 rows=[]
 for cid,(state,c) in enumerate(zip(checkpoint['states'],clients)):
  model=Dyn().cuda();model.load_state_dict(state);model.eval();model.track_gates=True;history=c['train'][:,:,:12].mean((1,2));qlo=float(torch.quantile(history,.25));qhi=float(torch.quantile(history,.75));norms=[z.square().sum((1,2)).detach() for z in model.residuals()]
  for precision in ['FP32','BF16']:
   collection=[[dict(values=[],high=[],low=[],within=[],effect=[],high_windows=0,low_windows=0) for _ in range(3)] for _ in range(2)]
   for offset in range(0,len(c['dev']),512):
    b=c['dev'][offset:offset+512];x=b[:,:,:12].unsqueeze(1);level=x.mean((1,2,3));hi=level>=qhi;lo=level<=qlo
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='BF16'):model(x,c['S'])
    for block,g in enumerate(model.last_gates):
     g=g.float();means=g.mean(1);within=g.std(1,unbiased=False);effect=((g-1).square()*norms[block][None,None,:]).sum(2).mean(1)/norms[block].sum().clamp_min(1e-30)
     for order in range(3):
      z=collection[block][order];z['values'].append(means[:,order].cpu().numpy());z['high'].append(means[hi,order].cpu().numpy());z['low'].append(means[lo,order].cpu().numpy());z['within'].append(within[:,order].cpu().numpy());z['effect'].append(effect.cpu().numpy());z['high_windows']+=int(hi.sum());z['low_windows']+=int(lo.sum())
   for block in range(2):
    for order in range(3):
     z=collection[block][order];vals=np.concatenate(z['values']);high=np.concatenate(z['high']);low=np.concatenate(z['low']);hm=float(high.mean()) if len(high) else None;lm=float(low.mean()) if len(low) else None
     rows.append(dict(precision=precision,client=cid,city=c['city'],cold=c['cold'],block=block,order=order,train_q25_raw=qlo*c['std']+c['mean'],train_q75_raw=qhi*c['std']+c['mean'],windows=len(vals),high_windows=len(high),low_windows=len(low),gate_mean=float(vals.mean()),gate_std=float(vals.std()),gate_min=float(vals.min()),gate_max=float(vals.max()),high_mean=hm,high_std=float(high.std()) if len(high) else None,low_mean=lm,low_std=float(low.std()) if len(low) else None,high_minus_low=hm-lm if hm is not None and lm is not None else None,mean_within_window_std=float(np.concatenate(z['within']).mean()),relative_residual_rms=float(np.sqrt(np.concatenate(z['effect']).mean()))))
 return rows

def main():
 if (HERE/'run_manifest.json').exists():raise RuntimeError('Refusing overwrite')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert '3060 Ti' in torch.cuda.get_device_name(0);p.HERE=HERE;clients=p.prepare();initial,templates,old_check=original_initialization(clients);checks=startup(initial,templates,clients[0]);states={}
 for arm in ARMS:
  models=[make(arm).cuda() for _ in range(8)]
  for cid,m in enumerate(models):m.load_state_dict(templates[cid] if arm in ['specres','dynspec'] else initial,strict=arm!='dynspec')
  s=dict(models=models,global_state=shared(initial,arm),best=None,history=[])
  if arm=='fedrep':s['opts']=[(torch.optim.Adam(m.head.parameters(),lr=.003,weight_decay=.0001),torch.optim.Adam([q for k,q in m.named_parameters() if not k.startswith('head.')],lr=.003,weight_decay=.0001)) for m in models]
  else:s['opts']=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models]
  if arm=='ditto':
   s['personal']=[v.STGCN().cuda() for _ in range(8)];[m.load_state_dict(initial) for m in s['personal']];s['personal_opts']=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in s['personal']]
  states[arm]=s
 files=[HERE/'run.py',HERE/'PROTOCOL.md',OLD/'run.py',V2/'run.py',OLD/'raw_summary.json',OLD/'fp32_selected_check.json',OLD/'curves.csv',OLD/'client_stats.csv',OLD/'partition_PEMS04.npz',OLD/'partition_PEMS08.npz']
 js('run_manifest.json',dict(seed=73,checks=checks,v1_startup=old_check,source_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files},test_values_decoded=0))
 start=time.perf_counter();deadline=start+int(os.environ.get('FEDST_TIME_LIMIT', '900'));times=[];rounds=0
 for rnd in range(50):
  if time.perf_counter()+max(times[-3:],default=20)*1.12+24>deadline:break
  begin=time.perf_counter();curve=[];clientrows=[]
  for arm in ARMS:
   s=states[arm];snapshots=[];globals_out=[];results=[];losses=[];armstart=time.perf_counter()
   for cid,(m,c) in enumerate(zip(s['models'],clients)):
    m.load_state_dict(s['global_state'],strict=arm=='ditto')
    if arm=='fedrep':
     l0=train_epoch(m,s['opts'][cid][0],c,rnd,cid,0,'head');l1=train_epoch(m,s['opts'][cid][1],c,rnd,cid,1,'representation');eval_model=m
    elif arm=='ditto':
     reference={k:z.to('cuda:0') for k,z in s['global_state'].items()};l0=train_epoch(m,s['opts'][cid],c,rnd,cid,0);globals_out.append(v.cpu_state(m));eval_model=s['personal'][cid];l1=train_epoch(eval_model,s['personal_opts'][cid],c,rnd,cid,1,reference=reference)
    else:l0=train_epoch(m,s['opts'][cid],c,rnd,cid,0);l1=train_epoch(m,s['opts'][cid],c,rnd,cid,1);eval_model=m
    losses.append((l0+l1)/2);results.append(v.evaluate(eval_model,c));snapshots.append(v.cpu_state(eval_model));clientrows.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_mae_normalized=losses[-1],**results[-1]))
   metrics=v.mean_metrics(results,clients);message=[shared(x,arm) for x in (globals_out if arm=='ditto' else snapshots)];pb=sum(z.numel()*z.element_size() for z in message[0].values())*8
   row=dict(arm=arm,round=rnd+1,**metrics,train_mae_normalized=float(np.mean(losses)),up_bytes=pb,down_bytes=pb,seconds=time.perf_counter()-armstart);s['history'].append(row);curve.append(row)
   if s['best'] is None or row['mae']<s['best']['mae']:s['best']=dict(row,clients=results);s['best_states']=snapshots
   s['global_state']=v.average_shared(message,[c['train_count'] for c in clients])
  rounds+=1;times.append(time.perf_counter()-begin);v.append(HERE/'curves.csv',curve);v.append(HERE/'clients.csv',clientrows)
  if rnd==0 or (rnd+1)%5==0:print('ROUND',rnd+1,round(times[-1],2),round(time.perf_counter()-start,2),flush=True)
 result=dict(rounds=rounds,complete=rounds==50,training_seconds=time.perf_counter()-start,test_values_decoded=0,arms={})
 for arm,s in states.items():
  result['arms'][arm]=dict(selected=s['best'],final=s['history'][-1],total_up_bytes=sum(x['up_bytes'] for x in s['history']),total_down_bytes=sum(x['down_bytes'] for x in s['history']),compute_seconds=sum(x['seconds'] for x in s['history']))
  torch.save(dict(states=s['best_states'],selected_round=s['best']['round']),HERE/f'{arm}_selected.pt')
 js('raw_summary.json',result);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;fpstart=time.perf_counter();scores={}
 for arm in ARMS:
  ck=torch.load(HERE/f'{arm}_selected.pt',map_location='cpu',weights_only=True);rr=[]
  for state,c in zip(ck['states'],clients):
   m=make(arm).cuda();m.load_state_dict(state);rr.append(fp32_eval(m,c))
  metrics={k:float(np.mean([r[k] for r in rr])) for k in ['mae','rmse','h3','h6','h12']}
  for group,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:metrics[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(rr,clients) if predicate(c)]))
  scores[arm]=dict(selected_round=ck['selected_round'],metrics=metrics,clients=rr)
 # Historical references: only rescore fixed v1 selections, never train or reselect.
 old_raw=json.loads((OLD/'raw_summary.json').read_text());old_fp=json.loads((OLD/'fp32_selected_check.json').read_text())
 for arm in ['fedavg','local','temporal']:
  if arm=='fedavg':scores['v1_'+arm]=old_fp['arms'][arm];continue
  ck=torch.load(OLD/f'{arm}_selected.pt',map_location='cpu',weights_only=True);rr=[]
  for state,c in zip(ck['states'],clients):
   m=v.STGCN().cuda();m.load_state_dict(state)
   if arm=='temporal':
    original=m.forward;m.forward=lambda x,S,temporal=False,fn=original:fn(x,S,True)
   rr.append(fp32_eval(m,c))
  metrics={k:float(np.mean([r[k] for r in rr])) for k in ['mae','rmse','h3','h6','h12']}
  for group,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:metrics[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(rr,clients) if predicate(c)]))
  scores['v1_'+arm]=dict(selected_round=ck['selected_round'],metrics=metrics,clients=rr)
 js('fp32_selected_check.json',dict(test_values_decoded=0,checkpoint_selection_unchanged=True,arms=scores));v.append(HERE/'gate_diagnostics.csv',gate_diagnostics(torch.load(HERE/'dynspec_selected.pt',map_location='cpu',weights_only=True),clients))
 total=time.perf_counter()-start;assert total<=int(os.environ.get('FEDST_TIME_LIMIT', '900')),total;js('completion.json',dict(rounds=rounds,complete=rounds==50,training_seconds=result['training_seconds'],fp32_and_gate_seconds=time.perf_counter()-fpstart,total_seconds=total,test_values_decoded=0));print('COMPLETE',rounds,round(total,2),flush=True)
if __name__=='__main__':main()
