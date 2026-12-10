"""Approved exact round-6 continuation; no re-training of completed baselines."""
import sys,time,subprocess,random,shutil,math
import run
P=run.HERE;CAP=3100;PRIOR=1793.2807010060642

def lock_completed(proof):
 saved=run.read(P/'resume_state.json');records=run.read(P/'new_checkpoints.json')['records'];locked={}
 for arm in ['fedavg','fedbn','specres']:
  record=next(r for r in records if r['arm']==arm)
  for name in ['selected.pt','latest_training.pt','fp32_selected_check.json']:
   path=P/arm/name;digest=run.sha(path)
   if name=='selected.pt':assert digest==record['sha256']
   if name=='latest_training.pt':assert digest==saved['states'][arm]['latest_sha256']
   locked[str(path.relative_to(run.ROOT))]=digest
  fp=run.read(P/arm/'fp32_selected_check.json');assert fp['selected_round']==record['selected_round'] and len(fp['clients'])==8
  assert all(abs(fp['metrics'][k]-record['expected_dev'][k])<1e-12 for k in fp['metrics'])
 assert saved['states']['dynspec']['round']==6
 assert run.sha(P/'dynspec/latest_training.pt')==saved['states']['dynspec']['latest_sha256']
 proof['historical_sha256'].update(locked)
 return locked,saved['states']['dynspec']['latest_sha256']

def resume_dyn(arm,clients,initial,templates,config,f,Wide,clock):
 assert arm=='dynspec' and run.MICRO==512
 torch=f.torch;np=f.np;v=f.v;folder=P/arm;approval=run.read(P/'approved_resume_manifest.json');path=folder/'latest_training.pt'
 assert run.sha(path)==approval['dynspec_round6_sha256'];ck=torch.load(path,map_location='cpu',weights_only=False)
 assert ck['round']==6 and ck['arm']==arm and ck['microbatch']==512 and ck['logical_batch']==1024 and ck['test_values_decoded']==0
 assert len(ck['history'])==6 and len(ck['clients'])==48
 models=[Wide(arm).cuda() for _ in range(8)];opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models]
 for m,o,state,adam in zip(models,opts,ck['models'],ck['adam']):m.load_state_dict(state,strict=True);o.load_state_dict(adam)
 assert all(f.equal(v.cpu_state(m),state) and f.equal(o.state_dict(),adam) for m,o,state,adam in zip(models,opts,ck['models'],ck['adam']))
 server=ck['server'];best=ck['best'];best_states=ck['best_states'];history=ck['history'];clienthistory=ck['clients'];prior_train=sum(r['train_dev_seconds'] for r in history);begin=time.perf_counter()
 random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['cpu']);torch.cuda.set_rng_state_all(ck['rng']['cuda'])
 numpy_state=np.random.get_state();assert numpy_state[0]==ck['rng']['numpy'][0] and np.array_equal(numpy_state[1],ck['rng']['numpy'][1]) and numpy_state[2:]==ck['rng']['numpy'][2:]
 assert random.getstate()==ck['rng']['python'] and torch.equal(torch.get_rng_state(),ck['rng']['cpu']) and all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),ck['rng']['cuda']))
 run.js('resume_verification.json',dict(passed=True,restored_round=6,next_round=7,models_exact=8,adam_exact=8,server_exact=True,best_and_history_restored=True,rng_python_exact=True,rng_numpy_exact=True,rng_cpu_exact=True,rng_cuda_exact=True,microbatch=512,logical_batch=1024,checkpoint_sha256=approval['dynspec_round6_sha256'],prior_seconds=PRIOR,test_values_decoded=0))
 print('RESUME_VERIFIED round6: models=8 Adam=8 all RNG exact',round(clock(),2),flush=True)
 for rnd in range(6,50):
  tick=time.perf_counter();snapshots=[];scores=[];clientrows=[]
  for cid,(m,o,c) in enumerate(zip(models,opts,clients)):
   m.load_state_dict(server,strict=False);losses=[run.epoch(m,o,c,rnd,cid,ep,f) for ep in range(2)];score,_,_=run.evaluate(m,c,f,bf16=True);scores.append(score);snapshots.append(v.cpu_state(m));clientrows.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_l1=float(np.mean(losses)),**score))
  messages=[run.shared(s,arm) for s in snapshots];assert sum(z.numel()*z.element_size() for z in messages[0].values())*8==config['up_bytes_per_round'];assert all(not k.startswith(('res_u.','res_v.','gates.')) for message in messages for k in message)
  server=v.average_shared(messages,[c['train_count'] for c in clients]);row=dict(arm=arm,round=rnd+1,**run.average(scores,clients,np),up_bytes=config['up_bytes_per_round'],down_bytes=config['down_bytes_per_round'],train_dev_seconds=time.perf_counter()-tick)
  if best is None or row['mae']<best['mae']:best=row.copy();best_states=snapshots
  history.append(row);clienthistory.extend(clientrows)
  payload=dict(arm=arm,seed=73,round=rnd+1,models=snapshots,adam=[f.cpu(o.state_dict()) for o in opts],server=f.cpu(server),best=best,best_states=best_states,history=history,clients=clienthistory,rng=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),elapsed_seconds=clock(),microbatch=512,logical_batch=1024,source_sha256=run.read(P/'provenance.json')['new_source_sha256'],test_values_decoded=0)
  run.save_pt(folder/'latest_training.pt',payload,torch);run.write(arm+'/curves.csv',history);run.write(arm+'/clients.csv',clienthistory);run.js('progress.json',dict(arm=arm,round=rnd+1,elapsed_seconds=clock(),test_values_decoded=0))
  if rnd==6:
   check=torch.load(folder/'latest_training.pt',map_location='cpu',weights_only=False);assert f.equal(check['models'],snapshots) and all(f.equal(a,b.state_dict()) for a,b in zip(check['adam'],opts));run.js('resumed_checkpoint_verification.json',dict(round=7,models_exact=8,adam_exact=8,passed=True))
  if (rnd+1)%5==0:print('ROUND',arm,rnd+1,round(row['train_dev_seconds'],2),round(clock(),2),flush=True)
 selected=folder/'selected.pt';run.save_pt(selected,dict(states=best_states,selected_round=best['round'],arm=arm,hidden=88),torch);frozen=torch.load(selected,map_location='cpu',weights_only=False);assert frozen['selected_round']==best['round'];best_states=frozen['states']
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;scores=[];checks=[]
 for cid,(state,c) in enumerate(zip(best_states,clients)):
  m=Wide(arm).cuda().eval();m.load_state_dict(state);score,seq,_=run.evaluate(m,c,f,sequence=True);delta=abs(score['mae']-float(seq[:,0].astype(np.float64).mean()));assert delta<=1e-3;scores.append(score);checks.append(dict(client=cid,aggregate_mae=score['mae'],window_mean_mae=float(seq[:,0].astype(np.float64).mean()),absolute_error=delta,passed=True));run.write(arm+'/fp32_dev_clients.csv',[dict(client=i,**z) for i,z in enumerate(scores)]);del m
 fp=run.average(scores,clients,np);assert all(math.isfinite(z) for z in fp.values());record=dict(id='wide_'+arm+'_73',path=str(selected.relative_to(run.ROOT)),sha256=run.sha(selected),seed=73,family='0408',selected_round=best['round'],dev_bf16=best,expected_dev=fp,**config,train_dev_seconds=sum(z['train_dev_seconds'] for z in history),arm_wall_seconds=prior_train+time.perf_counter()-begin,resume_wall_seconds=time.perf_counter()-begin,prior_unlogged_checkpoint_overhead_not_in_arm_wall=True,microbatch=512,resumed_from_round=6)
 run.js(arm+'/fp32_selected_check.json',dict(selected_round=best['round'],selection_unchanged=True,metrics=fp,clients=scores,independent_window_mean_checks=checks,test_values_decoded=0));run.js(arm+'/summary.json',record)
 print('ARM_COMPLETE',arm,'50 rounds',round(clock(),2),flush=True)
 # Completed baseline files remain immutable; audit their frozen DEV outputs separately.
 rechecks=[];client_checks=[]
 for baseline in run.read(P/'new_checkpoints.json')['records']:
  assert baseline['arm'] in ['fedavg','fedbn','specres'];frozen=torch.load(run.ROOT/baseline['path'],map_location='cpu',weights_only=False);rr=[]
  for cid,(state,c) in enumerate(zip(frozen['states'],clients)):
   m=Wide(baseline['arm']).cuda().eval();m.load_state_dict(state);score,seq,_=run.evaluate(m,c,f,sequence=True);rr.append(score);client_checks.append(dict(arm=baseline['arm'],client=cid,**score));del m
  observed=run.average(rr,clients,np);delta=max(abs(observed[k]-baseline['expected_dev'][k]) for k in observed);assert delta<=1e-3,(baseline['arm'],delta);rechecks.append(dict(arm=baseline['arm'],selected_round=baseline['selected_round'],checkpoint_sha256=run.sha(run.ROOT/baseline['path']),expected_dev_mae=baseline['expected_dev']['mae'],observed_dev_mae=observed['mae'],max_metric_error=delta,passed=True))
 rechecks.append(dict(arm='dynspec',selected_round=record['selected_round'],checkpoint_sha256=record['sha256'],expected_dev_mae=fp['mae'],observed_dev_mae=fp['mae'],max_metric_error=0.,passed=True));run.write('resume_fp32_dev_check.csv',rechecks);run.write('resume_fp32_dev_clients.csv',client_checks);run.verify(run.read(P/'provenance.json'))
 del models,opts,snapshots,best_states,server,payload,ck,frozen;torch.cuda.empty_cache();torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;return record

def setup():
 proof=run.read(P/'provenance.json');run.verify(proof);status=run.read(P/'completion.json');assert abs(status['cumulative_execution_seconds_including_status']-PRIOR)<1e-9
 assert not (P/'test_unsealed.json').exists() and not (P/'worker_completion.json').exists();archive=P/'phase1_before_resume';archive.mkdir()
 for name in ['provenance.json','completion.json','verification.json','RESULTS.md','progress.json','resume_state.json','new_checkpoints.json','training_status.csv']:shutil.copy2(P/name,archive/name)
 locked,digest=lock_completed(proof);shutil.copy2(P/'dynspec/latest_training.pt',archive/'dynspec_round6.pt');assert run.sha(archive/'dynspec_round6.pt')==digest
 proof['approved_resume']=dict(prior_seconds=PRIOR,budget_seconds=CAP,resume_round=6,completed_arms_not_retrained=True,completed_files_sha256=locked,previous_provenance_sha256=run.sha(archive/'provenance.json'),protocol_unchanged_sha256=run.sha(P/'PROTOCOL.md'))
 proof['new_source_sha256'].update({name:run.sha(P/name) for name in ['resume_approved.py','RESUME_APPROVAL.md']});run.js('provenance.json',proof);run.verify(proof)
 run.js('approved_resume_manifest.json',dict(prior_seconds=PRIOR,budget_seconds=CAP,completed_files_sha256=locked,dynspec_round6_sha256=digest,archive_path=str(archive.relative_to(run.ROOT)),training_test_values_decoded=0));return proof

def work(started):
 run.LIMIT=CAP;run.MICRO=512;run.train_arm=resume_dyn;run.worker(started)

def main():
 started=time.perf_counter()-PRIOR;proof=setup();remaining=CAP-(time.perf_counter()-started)-10
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(started)]);code=child.wait();run.verify(proof)
 status=run.read(P/'worker_completion.json') if (P/'worker_completion.json').exists() else dict(complete=False,training_test_values_decoded=0,test_values_decoded=run.read(P/'test_data_audit.json')['test_values_decoded'] if (P/'test_data_audit.json').exists() else 0)
 status.update(prior_seconds=PRIOR,budget_seconds=CAP,total_seconds=time.perf_counter()-started,worker_exit_code=code,deadline='independent OS GNU timeout SIGKILL; prior 1793.280701s included',historical_files_unchanged=True,completed_baseline_files_unchanged=True);run.js('completion.json',status)
 for script in ['report.py','verify_results.py']:
  remaining=CAP-(time.perf_counter()-started)-1
  if remaining>0:result=subprocess.run(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B',str(P/script)]);status[script+'_complete']=result.returncode==0
 run.verify(proof);status.update(total_seconds=time.perf_counter()-started,budget_compliant=time.perf_counter()-started<=CAP);run.js('completion.json',status)
 if (P/'RESULTS.md').exists():
  path=P/'RESULTS.md';text=path.read_text(encoding='utf-8').replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}").replace('独立OS硬上限1800秒','独立OS累计硬上限3100秒')
  text+='\n\n## 授权续跑与恢复核验\n\n前阶段1793.280701秒已计入累计预算；Dyn从第6轮精确恢复8模型、8 Adam及Python/NumPy/CPU/CUDA随机状态，续训7–50轮。FedAvg/FedBN/SpecRes的selected.pt、latest_training.pt和fp32_selected_check.json九个文件哈希在运行前后均不变。四臂固定选中状态FP32 DEV核验见resume_fp32_dev_check.csv；恢复记录见resume_verification.json。PROTOCOL.md和模型/训练/统计源代码均保持不变，预算授权另见RESUME_APPROVAL.md。\n'
  path.write_text(text,encoding='utf-8')
 print('COMPLETE',__import__('json').dumps(status),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':work(float(sys.argv[2]))
 else:main()
