"""Reuse frozen model/evaluation code; extend only seeding, accumulation and resume."""
import os,random,time,math,json,zipfile
import numpy as np
import torch
from torch.nn import functional as F
import io_utils as u
f=u.module('v9_original_training',u.BASE/'fedst_traffic_v4_full/run.py')
t=u.module('v9_original_evaluation',u.BASE/'fedst_traffic_v8_wide_backbone/run.py')
Wide=u.module('v9_original_wide',u.BASE/'fedst_traffic_v8_wide_backbone/model.py').Wide
def mode(fp32=False):
 torch.backends.cuda.matmul.allow_tf32=not fp32;torch.backends.cudnn.allow_tf32=not fp32;torch.backends.cudnn.benchmark=not fp32
 if fp32:torch.set_float32_matmul_precision('highest')
def aggregate(scores,clients):
 r={k:float(np.mean([z[k] for z in scores])) for k in ['mae','rmse','h3','h6','h12']}
 for name,ids in [('rich',[i for i,c in enumerate(clients) if not c['cold']]),('scarce',[i for i,c in enumerate(clients) if c['cold']])]+[(city.lower(),[i for i,c in enumerate(clients) if c['city']==city]) for city in sorted({c['city'] for c in clients})]:r[name+'_mae']=float(np.mean([scores[i]['mae'] for i in ids]))
 return r
def prepare(stage,test=False):
 folder=u.BASE/('fedst_traffic_v5_pems0307' if stage=='D' else 'fedst_traffic_v1');cities=['PEMS03','PEMS07'] if stage=='D' else ['PEMS04','PEMS08'];clients=[];audits=[];stats=u.rows(folder/'client_stats.csv');where=u.stage_dir(stage)
 if test:assert u.read(where/'stage0_audit.json')['passed'] and (where/'test_unsealed.json').exists()
 thresholds={int(r['client']):r for r in u.rows(where/'train_thresholds.csv')} if test else {}
 for city in cities:
  path=u.BASE/'fedst_traffic_v0/data/pems08.npz' if city=='PEMS08' else folder/'data/PEMS04/pems04.npz' if city=='PEMS04' else folder/'data'/city/(city+'.npz');cache=where/'test_cache'/(city+'.npz')
  if test and cache.exists():
   with np.load(cache) as z:values=z['values'];shape=tuple(int(v) for v in z['shape']);start=int(z['start']);end=int(z['end'])
  else:
   with zipfile.ZipFile(path) as archive:
    with archive.open('data.npy') as stream:
     ver=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format._read_array_header(stream,ver);assert not fortran;tr=int(.6*shape[0]);dv=int(.8*shape[0]);stride=shape[1]*shape[2]*dtype.itemsize;start,end=(dv,shape[0]) if test else (0,dv)
     if test:stream.seek(stream.tell()+start*stride)
     blob=stream.read((end-start)*stride);assert len(blob)==(end-start)*stride;values=np.frombuffer(blob,dtype=dtype).reshape(end-start,*shape[1:])[:,:,0].astype(np.float32,copy=True)
   if test:u.npz(cache,np,values=values,shape=np.array(shape),start=start,end=end)
  assert np.isfinite(values).all();tr=int(.6*shape[0]);dv=int(.8*shape[0])
  with np.load(folder/f'partition_{city}.npz') as part:member=part['membership'];adj=part['adjacency'];sensor_ids=part['sensor_ids'] if 'sensor_ids' in part else np.arange(shape[1])
  if city=='PEMS03':assert np.array_equal(sensor_ids,np.array([int(s) for s in (folder/'data/PEMS03/PEMS03.txt').read_text().split()]))
  for rid in range(4):
   cid=len(clients);r=stats[cid];nodes=np.where(member==rid)[0];mean=float(r['mean']);std=float(r['std']);assert r['city']==city and len(nodes)==int(r['nodes']) and int(r['train_end'])==tr and int(r['dev_end'])==dv
   local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5;c=dict(city=city,cold=r['cold']=='True',nodes=nodes,mean=mean,std=std,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'))
   if test:
    c['dev']=torch.tensor((values[:,nodes]-mean)/std,device='cuda:0').unfold(0,24,1);q=thresholds[cid];c.update(qlo=float(q['q25_normalized']),qhi=float(q['q75_normalized']));assert dv+len(c['dev'])+22==shape[0]-1
   else:
    raw=values[int(r['train_start']):tr,nodes];assert abs(raw.mean(dtype=np.float64)-mean)<1e-8 and abs(raw.std(dtype=np.float64)-std)<1e-8
    c['train']=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);c['dev']=torch.tensor((values[tr:dv,nodes]-mean)/std,device='cuda:0').unfold(0,24,1);c['train_count']=len(c['train']);assert c['train_count']==int(r['train_windows']) and len(c['dev'])==int(r['dev_windows'])
    history=c['train'][:,:,:12].mean((1,2));c['qlo']=float(torch.quantile(history,.25));c['qhi']=float(torch.quantile(history,.75))
   clients.append(c)
  audits.append(dict(city=city,shape=list(shape),start=start,end=end,train_end=tr,dev_end=dv,windows=(end-start-23) if test else dv-tr-23,test_values_decoded=(shape[0]-dv)*shape[1]*shape[2] if test else 0))
 if not test:u.write(where/'train_thresholds.csv',[dict(client=i,city=c['city'],q25_normalized=c['qlo'],q75_normalized=c['qhi'],q25_raw=c['qlo']*c['std']+c['mean'],q75_raw=c['qhi']*c['std']+c['mean']) for i,c in enumerate(clients)])
 u.js(where/('test_data_audit.json' if test else 'data_audit.json'),dict(cities=audits,test_values_decoded=sum(x['test_values_decoded'] for x in audits)));return clients
def make(spec):return f.v.STGCN() if spec['width']=='small' else Wide(spec['kind'])
def initial(spec):
 f.v.seed(spec['seed']);base=f.v.cpu_state(f.v.STGCN() if spec['width']=='small' else Wide());templates=[]
 for _ in range(8):
  m=f.v.STGCN() if spec['width']=='small' else Wide('specres');m.load_state_dict(base,strict=False);templates.append(f.v.cpu_state(m))
 return base,templates
def epoch(m,opt,c,spec,rnd,cid,ep,reference=None,coefficient=0.):
 gen=torch.Generator(device='cuda:0').manual_seed(spec['seed']*1000000+19+rnd*100003+cid*1009+ep*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');m.train();total=torch.zeros((),device='cuda:0');count=0
 for pos in range(0,len(order),1024):
  ids=order[pos:pos+1024];opt.zero_grad(set_to_none=True)
  for at in range(0,len(ids),spec['micro']):
   b=c['train'][ids[at:at+spec['micro']]]
   with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(b[:,:,:12].unsqueeze(1),c['S'])
   fit=F.l1_loss(pred.float(),b[:,:,12:]);loss=fit
   if m.residual:loss=loss+.0005*sum(z.square().sum() for z in m.residuals())
   if spec['kind']=='dynspec':loss=loss+.0005*sum(z.square().sum() for g in m.gates for z in g.parameters())
   if reference is not None:loss=loss+coefficient/2*sum((p-reference[k]).square().sum() for k,p in m.named_parameters())
   (loss*len(b)/len(ids)).backward();total+=fit.detach()*len(b);count+=len(b)
  opt.step()
 result=float(total/count);assert math.isfinite(result);return result
def ala_epoch(m,weights,opt,server,c,spec,rnd,cid):
 m.zero_grad(set_to_none=True);m.requires_grad_(False);m.train();own={k:p.detach().clone() for k,p in m.named_parameters()};delta={k:server[k].to('cuda:0')-p for k,p in own.items()};gen=torch.Generator(device='cuda:0').manual_seed(spec['seed']*1000000+19+rnd*100003+cid*1009+2*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');gradnorm=0.
 for pos in range(0,len(order),1024):
  ids=order[pos:pos+1024];opt.zero_grad(set_to_none=True)
  for at in range(0,len(ids),spec['micro']):
   b=c['train'][ids[at:at+spec['micro']]];mixed={k:own[k]+delta[k]*weights[k] for k in own}
   with torch.autocast('cuda',dtype=torch.bfloat16):prediction=torch.func.functional_call(m,mixed,(b[:,:,:12].unsqueeze(1),c['S']))
   (F.l1_loss(prediction.float(),b[:,:,12:])*len(b)/len(ids)).backward()
  gradnorm+=float(torch.sqrt(sum(w.grad.square().sum() for w in weights.values())));opt.step()
  with torch.no_grad():
   for w in weights.values():w.clamp_(0,1)
 assert all(p.grad is None for p in m.parameters());m.load_state_dict({k:own[k]+delta[k]*weights[k].detach() for k in own});m.requires_grad_(True);flat=torch.cat([p.detach().flatten() for p in weights.values()]);return dict(task_gradient_norm_sum=gradnorm,weight_min=float(flat.min()),weight_max=float(flat.max()),weight_mean=float(flat.mean()))
def evaluate(m,c,spec,sequence=False,gate=False):
 mode(True);t.MICRO=min(spec['micro'],512);result=t.evaluate(m,c,f,bf16=False,sequence=sequence,gate=gate);mode(False);return result
def restore_rng(rng):
 random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda']);n=np.random.get_state();assert random.getstate()==rng['python'] and n[0]==rng['numpy'][0] and np.array_equal(n[1],rng['numpy'][1]) and n[2:]==rng['numpy'][2:] and torch.equal(torch.get_rng_state(),rng['cpu']) and f.equal(torch.cuda.get_rng_state_all(),rng['cuda'])
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def startup_checks(clients):
 with torch.random.fork_rng(devices=[0]):
  mode(True);torch.manual_seed(73);base=Wide().cuda().eval();static=Wide('specres').cuda().eval();dynamic=Wide('dynspec').cuda().eval();state=f.v.cpu_state(base);static.load_state_dict(state,strict=False);dynamic.load_state_dict(f.v.cpu_state(static),strict=False);dynamic.track_gates=True;c=clients[0];x=c['train'][:2,:,:12].unsqueeze(1)
  a=base(x,c['S']);b=static(x,c['S']);d=dynamic(x,c['S']);assert torch.equal(a,b) and torch.equal(a,d);assert all(torch.equal(g,torch.ones_like(g)) for g in dynamic.last_gates)
  F.l1_loss(a,c['train'][:2,:,12:]).backward();normgrad=sum(float(p.grad.norm()) for p in base.norms.parameters());assert normgrad>0
  F.l1_loss(d,c['train'][:2,:,12:]).backward();opt=torch.optim.Adam(dynamic.res_v.parameters(),lr=.003);opt.step();dynamic.zero_grad(set_to_none=True);F.l1_loss(dynamic(x,c['S']),c['train'][:2,:,12:]).backward();gategrad=sum(float(p.grad.norm()) for p in dynamic.gates.parameters());assert gategrad>0
  mini=dict(c,train=c['train'][:3],train_count=3);model=Wide('fedala').cuda();weights={k:torch.nn.Parameter(torch.ones_like(p)) for k,p in model.named_parameters()};wopt=torch.optim.SGD(list(weights.values()),lr=1.);server={k:p.detach().cpu()+.001 for k,p in model.named_parameters()};aux=ala_epoch(model,weights,wopt,server,mini,dict(seed=73,micro=2),0,0);assert aux['task_gradient_norm_sum']>0 and 0<=aux['weight_min']<=aux['weight_max']<=1
  toy=torch.nn.Linear(3,2);xx=torch.arange(24,dtype=torch.float32).reshape(8,3)/24;yy=torch.ones(8,2)*.2;full=F.l1_loss(toy(xx),yy)+.0005*sum(p.square().sum() for p in toy.parameters());full.backward();expected=[p.grad.clone() for p in toy.parameters()];toy.zero_grad(set_to_none=True)
  for start,end in [(0,3),(3,8)]:((F.l1_loss(toy(xx[start:end]),yy[start:end])+.0005*sum(p.square().sum() for p in toy.parameters()))*((end-start)/8)).backward()
  difference=max(float((p.grad-g).abs().max()) for p,g in zip(toy.parameters(),expected));assert difference<1e-6
  assert sum(p.numel() for p in base.parameters())==191852 and sum(p.numel() for p in base.norms.parameters())==352 and sum(p.numel() for p in static.parameters())-191852==1408 and sum(p.numel() for p in dynamic.parameters())-191852==1942
 u.js('startup_checks.json',dict(passed=True,train_only_dummy_checks_not_scientific_trajectories=True,initial_wide_outputs_exact=True,layernorm_task_gradient=normgrad,gate_gradient_after_V_step=gategrad,ala_functional_gradient=aux['task_gradient_norm_sum'],weighted_microbatch_gradient_error=difference,wide_parameters=191852,test_values_decoded=0));mode(False)
def train(spec,clients,clock):
 folder=u.stage_dir(spec['stage']);out=folder/'arms'/spec['id'];cp=u.HERE/'checkpoints'/spec['id'];u.target(out/'summary.json');u.target(cp/'latest_training.pt');latest=cp/'latest_training.pt';summary=out/'summary.json'
 if summary.exists():
  record=u.read(summary);assert record['rounds']==50 and u.sha(u.ROOT/record['path'])==record['sha256'];return record
 base,templates=initial(spec);f.v.seed(spec['seed']);models=[make(spec).cuda() for _ in range(8)]
 for cid,m in enumerate(models):m.load_state_dict(templates[cid] if spec['kind'] in ['specres','dynspec'] else base,strict=spec['kind']!='dynspec')
 opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models];personal=[make(spec).cuda() for _ in range(8)] if spec['kind']=='ditto' else []
 for m in personal:m.load_state_dict(base)
 popts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in personal];weights=[{k:torch.nn.Parameter(torch.ones_like(p)) for k,p in m.named_parameters()} for m in models] if spec['kind']=='fedala' else [];wopts=[torch.optim.SGD(list(w.values()),lr=1.) for w in weights]
 public=t.shared(base,spec['kind']);server={city:dict(public) for city in sorted({c['city'] for c in clients})} if spec['kind']=='city' else dict(public);history=[];clienthistory=[];auxhistory=[];best=None;best_states=None;best_weights=None;start_round=0
 total=sum(p.numel() for p in models[0].parameters());shared_count=sum(p.numel() for p in t.shared(f.v.cpu_state(models[0]),spec['kind']).values());private=total-shared_count+(total if spec['kind'] in ['ditto','fedala'] else 0);expected=26636 if spec['width']=='small' else 191852;assert shared_count==(expected-352 if spec['kind']=='fedbn' else expected)
 if spec['kind']=='fedbn':assert private==352
 if spec['kind']=='specres':assert private==1408
 if spec['kind']=='dynspec':assert private==1942
 if latest.exists():
  z=torch.load(latest,map_location='cpu',weights_only=False);assert z['spec']==spec and z['logical_batch']==1024 and z['test_values_decoded']==0
  for m,o,a,b in zip(models,opts,z['models'],z['adam']):m.load_state_dict(a);o.load_state_dict(b)
  for m,o,a,b in zip(personal,popts,z['personal'],z['personal_adam']):m.load_state_dict(a);o.load_state_dict(b)
  for w,o,a,b in zip(weights,wopts,z['weights'],z['weight_sgd']):
   with torch.no_grad():
    for k in w:w[k].copy_(a[k].to('cuda:0'))
   o.load_state_dict(b)
  assert all(f.equal(f.v.cpu_state(m),a) and f.equal(o.state_dict(),b) for m,o,a,b in zip(models,opts,z['models'],z['adam'])) and all(f.equal(f.v.cpu_state(m),a) and f.equal(o.state_dict(),b) for m,o,a,b in zip(personal,popts,z['personal'],z['personal_adam']))
  assert f.equal(f.cpu(weights),z['weights']) and f.equal([o.state_dict() for o in wopts],z['weight_sgd']);server=z['server'];history=z['history'];clienthistory=z['client_history'];auxhistory=z['aux_history'];best=z['best'];best_states=z['best_states'];best_weights=z['best_weights'];start_round=z['round'];restore_rng(z['rng']);u.js(out/'resume_verification.json',dict(passed=True,round=start_round,models_exact=8,adam_exact=8,personal_exact=len(personal),ala_weight_clients=len(weights),all_rng_exact=True))
 for rnd in range(start_round,50):
  tick=time.perf_counter();mode(False);snapshots=[];evaluated=[];scores=[];rows=[]
  for cid,(m,opt,c) in enumerate(zip(models,opts,clients)):
   reference=server[c['city']] if spec['kind']=='city' else server
   if spec['kind']=='fedala':aux=ala_epoch(m,weights[cid],wopts[cid],reference,c,spec,rnd,cid);auxhistory.append(dict(round=rnd+1,client=cid,**aux))
   else:m.load_state_dict(reference,strict=False)
   anchor={k:p.to('cuda:0') for k,p in reference.items()} if spec['kind'] in ['fedprox','ditto'] else None
   if spec['kind']=='ditto':losses=[epoch(m,opt,c,spec,rnd,cid,0),epoch(personal[cid],popts[cid],c,spec,rnd,cid,1,anchor,spec['param'])];eval_model=personal[cid]
   else:losses=[epoch(m,opt,c,spec,rnd,cid,e,anchor,spec['param']) for e in range(2)];eval_model=m
   score,_,_=evaluate(eval_model,c,spec);scores.append(score);snapshots.append(f.v.cpu_state(m));evaluated.append(f.v.cpu_state(eval_model));rows.append(dict(round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_l1=float(np.mean(losses)),**score))
  messages=[t.shared(s,spec['kind']) for s in snapshots];sizes=[c['train_count'] for c in clients];payload=shared_count*4*8;assert sum(p.numel()*p.element_size() for p in messages[0].values())*8==payload
  if spec['kind']=='city':server={city:f.v.average_shared([s for s,c in zip(messages,clients) if c['city']==city],[n for n,c in zip(sizes,clients) if c['city']==city]) for city in server}
  else:server=f.v.average_shared(messages,sizes)
  row=dict(round=rnd+1,**aggregate(scores,clients),up_bytes=payload,down_bytes=payload,train_dev_seconds=time.perf_counter()-tick)
  if best is None or row['mae']<best['mae']:best=row.copy();best_states=evaluated;best_weights=f.cpu(weights)
  history.append(row);clienthistory+=rows;state=dict(spec=spec,round=rnd+1,models=snapshots,adam=[f.cpu(o.state_dict()) for o in opts],personal=[f.v.cpu_state(m) for m in personal],personal_adam=[f.cpu(o.state_dict()) for o in popts],weights=f.cpu(weights),weight_sgd=[f.cpu(o.state_dict()) for o in wopts],server=f.cpu(server),history=history,client_history=clienthistory,aux_history=auxhistory,best=best,best_states=best_states,best_weights=best_weights,rng=rng(),logical_batch=1024,microbatch=spec['micro'],test_values_decoded=0,cumulative_seconds=clock(),source_sha256=u.read(u.HERE/'provenance.json')['source_sha256'])
  u.pt(latest,state,torch);u.write(out/'curves.csv',history);u.write(out/'dev_clients.csv',clienthistory)
  if auxhistory:u.write(out/'ala_diagnostics.csv',auxhistory)
  u.progress(spec['stage'],spec['id'],rnd+1,clock)
  if rnd==start_round:
   z=torch.load(latest,map_location='cpu',weights_only=False);assert f.equal(z['models'],snapshots) and f.equal(z['adam'],[o.state_dict() for o in opts]) and f.equal(z['personal'],[f.v.cpu_state(m) for m in personal]) and f.equal(z['weights'],f.cpu(weights));u.js(out/'checkpoint_verification.json',dict(passed=True,round=rnd+1,models=8,adam=8,personal_models=len(personal),ala_clients=len(weights),rng_saved=list(z['rng'])))
  if (rnd+1)%5==0:print('ROUND',spec['id'],rnd+1,round(row['train_dev_seconds'],2),round(clock(),2),flush=True)
 selected=cp/'selected.pt';u.pt(selected,dict(states=best_states,selected_round=best['round'],spec=spec,private_weights=best_weights),torch);frozen=torch.load(selected,map_location='cpu',weights_only=False);observed=[]
 for cid,(state,c) in enumerate(zip(frozen['states'],clients)):
  m=make(spec).cuda().eval();m.load_state_dict(state);score,_,_=evaluate(m,c,spec);observed.append(score);del m
 result=aggregate(observed,clients);error=max(abs(result[k]-best[k]) for k in result);assert error<=1e-3,(spec,error)
 record=dict(id=spec['id'],kind=spec['kind'],seed=spec['seed'],param=spec['param'],family=spec['family'],stage=spec['stage'],width=spec['width'],micro=spec['micro'],rounds=50,selected_round=best['round'],path=str(selected.relative_to(u.ROOT)),sha256=u.sha(selected),expected_dev=result,fp32_dev_recheck_error=error,selection_rule='FP32 DEV mean-client MAE; earliest tie',shared_parameters=shared_count,private_parameters=private,private_fraction=private/(shared_count+private),up_bytes_per_round=shared_count*32,down_bytes_per_round=shared_count*32,train_dev_seconds=sum(r['train_dev_seconds'] for r in history),extra_ala_epochs=50 if weights else 0)
 u.js(out/'fp32_selected_check.json',dict(passed=True,selected_round=best['round'],metrics=result,clients=observed,max_error=error,test_values_decoded=0));u.js(summary,record);print('ARM_COMPLETE',spec['id'],round(clock(),2),flush=True)
 del models,opts,personal,popts,weights,wopts;torch.cuda.empty_cache();return record
def infer(record,clients,clock,stage):
 spec=dict(kind=record['kind'],width=record['width'],micro=record['micro']);where=u.stage_dir(stage);checkpoint=torch.load(u.ROOT/record['path'],map_location='cpu',weights_only=False);assert u.sha(u.ROOT/record['path'])==record['sha256'];assert checkpoint['selected_round']==record['selected_round'];scores=[];losses={};gate_rows=[]
 for cid,(state,c) in enumerate(zip(checkpoint['states'],clients)):
  cache=where/'inference_cache'/record['id']/('client'+str(cid)+'.npz')
  if cache.exists():
   with np.load(cache) as z:seq=z['losses'];info=json.loads(str(z['metadata']))
   assert info['checkpoint_sha256']==record['sha256'] and info['selected_round']==record['selected_round']
   score=info['metrics'];gates=info['gates']
  else:
   m=make(spec).cuda().eval();m.load_state_dict(state);m.requires_grad_(False);score,seq,gates=evaluate(m,c,spec,sequence=True,gate=record['kind']=='dynspec');info=dict(checkpoint_sha256=record['sha256'],selected_round=record['selected_round'],metrics=score,gates=gates);u.npz(cache,np,losses=seq,metadata=np.array(json.dumps(info)));del m
  scores.append(score);losses['c'+str(cid)]=seq;gate_rows += [dict(checkpoint=record['id'],seed=record['seed'],client=cid,city=c['city'],cold=c['cold'],precision='FP32',**r) for r in gates]
 lossfile=where/'losses'/(record['id']+'.npz');u.npz(lossfile,np,**losses)
 result=dict(record,metrics=aggregate(scores,clients),clients=scores,loss_file=str(lossfile),loss_sha256=u.sha(lossfile),test_gate_rows=gate_rows);print('TEST',record['id'],round(clock(),2),flush=True);return result
