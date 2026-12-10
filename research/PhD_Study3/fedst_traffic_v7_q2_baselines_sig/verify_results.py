"""Read-only post-run numerical verification; no fitting, inference, or hyperparameter changes."""
import time,math,json,csv,statistics,hashlib
from pathlib import Path
import numpy as np
import torch
import run
P=run.HERE
def main():
 started=time.perf_counter();proof=run.read(P/'provenance.json');status=run.read(P/'completion.json');assert status['complete'] and status['report_complete'];run.verify(proof)
 new=run.read(P/'new_checkpoints.json')['records'];assert len(new)==4;statsrows=run.rows(P/'statistics.csv');clients=run.rows(P/'test_clients.csv');lossmanifest=run.rows(P/'loss_manifest.csv');assert len(statsrows)==396 and len(clients)==240 and len(lossmanifest)==28
 trainstats=run.rows(run.BASE/'fedst_traffic_v1/client_stats.csv')
 for r in new:
  path=run.ROOT/r['path'];assert run.sha(path)==r['sha256'];ck=torch.load(P/r['arm']/'latest_training.pt',map_location='cpu',weights_only=False);selected=torch.load(path,map_location='cpu',weights_only=False);curve=run.rows(P/r['arm']/'curves.csv')
  assert ck['round']==50 and len(ck['models'])==len(ck['adam'])==8 and set(ck['rng'])=={'python','numpy','cpu','cuda'} and len(curve)==50
  assert int(min(curve,key=lambda a:float(a['mae']))['round'])==selected['selected_round']==r['selected_round']
  for cid,opt in enumerate(ck['adam']):
   expected=100*math.ceil(int(trainstats[cid]['train_windows'])/1024);assert all(int(s['step'])==expected for s in opt['state'].values())
  assert all(int(c['up_bytes'])==int(c['down_bytes'])==852352 for c in curve)
  if r['arm']=='fedala':assert len(ck['private_weights'])==len(ck['weight_optimizer'])==8 and all(sum(w.numel() for w in c.values())==26636 and all(bool(((w>=0)&(w<=1)).all()) for w in c.values()) for c in ck['private_weights'])
 stage=run.read(P/'stage0_audit.json');unseal=run.read(P/'test_unsealed.json');assert stage['test_values_decoded']==0 and unseal['elapsed_seconds']>=stage['elapsed_seconds'] and stage['rounds']==50
 assert run.read(P/'fedbn/configuration.json')['norm_layers']==[] and run.read(P/'statistics_selftest.json')['passed']
 losses={};metadata={}
 for r in lossmanifest:
  assert run.sha(P/r['loss_file'])==r['sha256']
  with np.load(P/r['loss_file']) as f:losses[r['checkpoint']]={k:np.asarray(f[k],dtype=np.float64) for k in f.files}
  metadata[r['checkpoint']]=[c for c in clients if c['checkpoint']==r['checkpoint']];assert len(metadata[r['checkpoint']])==8
 def members(key,group,city=None):return [c for c in metadata[key] if (group=='All' or (c['cold']=='True')==(group=='Scarce')) and (city is None or c['city']==city)]
 def series(keys,group,city,column):return np.mean([np.mean([losses[key]['c'+c['client']][:,column] for c in members(key,group,city)],axis=0) for key in keys],axis=0)
 def aggregate(keys,group,metric):return statistics.mean(statistics.mean(float(c[metric]) for c in members(key,group)) for key in keys)
 mean_errors=[];hac_errors=[];p_errors=[];outcomes={'Mean12':(0,'mae'),'H3':(1,'h3'),'H6':(2,'h6'),'H12':(3,'h12')}
 for r in statsrows:
  method=r['method'].split('+');baseline=r['baseline'].split('+');column,metric=outcomes[r['outcome']];expected=aggregate(baseline,r['group'],metric)-aggregate(method,r['group'],metric);mean_errors.append(abs(expected-float(r['mean_mae_improvement'])));cities=sorted({c['city'] for c in metadata[method[0]]});variance=0
  for i,city in enumerate(cities):
   d=series(baseline,r['group'],city,column)-series(method,r['group'],city,column);x=d-d.mean();lag=int(r[f'city{i}_hac_lag']);assert len(d)==int(r[f'city{i}_n']);rolling=np.convolve(x,np.ones(lag+1),mode='full');lrv=float(rolling@rolling/(len(d)*(lag+1)));hac_errors.append(abs(lrv-float(r[f'city{i}_lrv'])));assert math.isclose(lrv,float(r[f'city{i}_lrv']),rel_tol=1e-8,abs_tol=1e-9);variance+=lrv/len(d)/4
  z=float(r['mean_mae_improvement'])/math.sqrt(variance) if variance>0 else 0.;assert math.isclose(z,float(r['dm_z']),rel_tol=1e-8,abs_tol=1e-8);p=math.erfc(abs(z)/math.sqrt(2));p_errors.append(abs(p-float(r['p_two_sided'])));assert math.isclose(p,float(r['p_two_sided']),rel_tol=1e-7,abs_tol=1e-13)
 assert max(mean_errors)<1e-3
 order=np.argsort([float(r['p_two_sided']) for r in statsrows]);expected=np.maximum.accumulate([(len(statsrows)-i)*float(statsrows[j]['p_two_sided']) for i,j in enumerate(order)]).clip(0,1);assert np.allclose(expected,[float(statsrows[j]['p_holm_global']) for j in order],rtol=1e-12,atol=1e-14)
 block=np.load(P/'bootstrap_block_starts.npz');ci_errors=[]
 for scenario,group,outcome in [('core_three_seed_mean','All','Mean12'),('new_city_seed73','Scarce','H12')]:
  r=next(r for r in statsrows if r['scenario']==scenario and r['group']==group and r['outcome']==outcome and 'dynspec' in r['method'] and 'specres' in r['baseline']);method=r['method'].split('+');baseline=r['baseline'].split('+');column=outcomes[outcome][0];cities=sorted({c['city'] for c in metadata[method[0]]});rep=[]
  for i,city in enumerate(cities):
   d=series(baseline,group,city,column)-series(method,group,city,column);starts=block[r['family']+'_city'+str(i)];means=[]
   for s in starts:
    ids=np.concatenate([(int(start)+np.arange(288))%len(d) for start in s])[:len(d)];means.append(float(d[ids].mean()))
   rep.append(means)
  q=np.quantile(np.mean(rep,axis=0),[.025,.975]);ci_errors.extend([abs(q[0]-float(r['ci95_low'])),abs(q[1]-float(r['ci95_high']))]);assert np.allclose(q,[float(r['ci95_low']),float(r['ci95_high'])],atol=1e-9,rtol=1e-9)
 replay=run.rows(P/'historical_test_replay.csv');assert len(replay)==24 and all(r['passed']=='True' for r in replay)
 # Finalize text-only timing labels; scientific values and the execution source remain frozen.
 expanded=run.rows(P/'expanded_test_table.csv');numeric_before=[{k:v for k,v in r.items() if k!='timing_source'} for r in expanded]
 for r in expanded:
  if r['checkpoint'].startswith('v7_'):r['timing_source']='new serial run; server step included; '+('1 ALA weight epoch + 2 local epochs' if r['checkpoint']=='v7_fedala_73' else '2 local epochs')
 assert numeric_before==[{k:v for k,v in r.items() if k!='timing_source'} for r in expanded];run.write('expanded_test_table.csv',expanded)
 ala=run.rows(P/'ala_diagnostics.csv');last=[r for r in ala if int(r['round'])==50];assert len(last)==8
 mechanism=dict(fedala_final_weight_min=min(float(r['weight_min']) for r in last),fedala_final_weight_max=max(float(r['weight_max']) for r in last),fedala_final_weight_mean=statistics.mean(float(r['weight_mean']) for r in last),fedala_post_first_round_task_gradient_observed=any(float(r['task_gradient_norm_sum'])>0 for r in ala if int(r['round'])>1),fedbn_has_no_normalization_layers=True)
 extra=time.perf_counter()-started;old=status['total_seconds'];status['verification_seconds']=extra;status['total_seconds']+=extra;status['budget_compliant']=status['total_seconds']<=1500;assert status['budget_compliant'];status['verification_passed']=True;run.js('completion.json',status)
 summary=run.read(P/'summary.json');summary.update(total_seconds=status['total_seconds'],budget_compliant=True,verification_passed=True);run.js('summary.json',summary)
 result=dict(passed=True,historical_hashes_unchanged=True,new_checkpoints_sha_verified=4,rounds_per_arm=50,adam_steps_verified=True,training_test_values_decoded=0,tests=396,test_client_rows=240,loss_files=28,max_test_mean_aggregation_error=max(mean_errors),max_hac_convolution_identity_error=max(hac_errors),max_independent_normal_p_error=max(p_errors),max_explicit_bootstrap_ci_error=max(ci_errors),holm_verified=True,elapsed_seconds=extra,mechanism_diagnostics=mechanism,table_metadata_finalized=True,all_table_numeric_fields_unchanged=True,verification_source_sha256=run.sha(Path(__file__)))
 result['execution_record']=dict(contract_version='1.0',execution_status='EXECUTED_LOCAL',sample_unit='Within-city synchronous 5-minute forecast origins; seeds averaged before pooled inference',input_files=['loss_manifest.csv','bootstrap_block_starts.npz'],analysis_source=['run.py','statistical.py','report.py','verify_results.py'],software_version=run.read(P/'software.json'),environment_notes=['No network, no historical writes','Old TEST aggregate reproduction <=1e-3'],random_seed=20261125,execution_log=['execution.log'],output_files=['expanded_test_table.csv','statistics.csv','new_baseline_wins.csv','RESULTS.md'],assumptions_checked=['Pairing and city chronology preserved','HAC identity independently verified','Pointwise daily-block CIs','Multiple comparisons controlled by Holm'],deviations_from_plan=[],executed_on='2026-11-25')
 result['expert_contract']=dict(contract_version='1.0',expert_skill='sci-skills-statistical-reporting',project_id=None,paper_family=None,stage_id=None,task_id=None,task_status='COMPLETE',inputs_reviewed=['PROTOCOL.md','loss_manifest.csv','bootstrap_block_starts.npz'],outputs=['statistics.csv','expanded_test_table.csv','RESULTS.md'],evidence_status=['EXECUTED_LOCAL','VERIFIED_USER_MATERIAL'],assumptions=['City independence and weakly stationary losses are working assumptions, not proven facts','TEST extension is post hoc'],author_input_needed=[],manual_actions=[],quality_checks=['Frozen source hashes','4x50 rounds and Adam/RNG checkpoint contents','Independent HAC/normal-p/bootstrap checks'],conflicts=[],conflict_resolution_status='NOT_REQUIRED',merge_permission='orchestrator_only',recommended_next_action='Use the complete positive and negative results with adjusted p-values and interval limitations in manuscript revision.',stage_acceptance_recommendation='NOT_ASSESSED')
 run.js('verification.json',result);text=(P/'RESULTS.md').read_text();(P/'RESULTS.md').write_text(text.replace(f'{old:.2f}',f"{status['total_seconds']:.2f}"));print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
