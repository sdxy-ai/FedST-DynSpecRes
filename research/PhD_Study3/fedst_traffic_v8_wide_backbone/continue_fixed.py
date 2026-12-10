"""Finish the already trained FedAvg's metadata and continue within the SAME budget."""
import sys,time,subprocess,math
import run
P=run.HERE
def main():
 started=time.perf_counter();old=run.read(P/'phase0/completion.json');prior=old['total_seconds']+2.36;assert prior<1800 and old['test_values_decoded']==0 and not (P/'test_unsealed.json').exists()
 import numpy as np
 import torch
 from model import Wide
 proof=run.read(P/'phase0/provenance.json')
 assert all(run.sha(run.ROOT/n)==h for n,h in proof['historical_sha256'].items())
 for name,expected in proof['new_source_sha256'].items():
  assert run.sha(P/('phase0/'+name if name in ['run.py','verify_results.py'] else name))==expected
 selected=P/'fedavg/selected.pt';checkpoint=torch.load(selected,map_location='cpu',weights_only=False);latest=torch.load(P/'fedavg/latest_training.pt',map_location='cpu',weights_only=False);assert latest['round']==50 and checkpoint['selected_round']==latest['best']['round']
 fp=run.rows(P/'fedavg/fp32_dev_clients.csv');assert len(fp)==8
 clientmeta=run.rows(run.V1/'client_stats.csv');clients=[dict(city=r['city'],cold=r['cold']=='True') for r in clientmeta];scores=[{k:float(r[k]) for k in ['mae','rmse','h3','h6','h12']} for r in fp];metrics=run.average(scores,clients,np)
 config={k:(r[k] if k=='arm' else float(r[k]) if 'fraction' in k else int(r[k])) for r in run.rows(P/'configuration.csv') if r['arm']=='fedavg' for k in r}
 record=dict(id='wide_fedavg_73',path=str(selected.relative_to(run.ROOT)),sha256=run.sha(selected),seed=73,family='0408',selected_round=checkpoint['selected_round'],dev_bf16=latest['best'],expected_dev=metrics,**config,train_dev_seconds=sum(r['train_dev_seconds'] for r in latest['history']),arm_wall_seconds=prior,microbatch=latest['microbatch'],metadata_recovered_without_inference=True)
 assert len(checkpoint['states'])==len(latest['best_states'])==8 and all(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a) for a,b in zip(checkpoint['states'],latest['best_states']))
 run.js('fedavg/summary.json',record);run.js('fedavg/fp32_selected_check.json',dict(selected_round=checkpoint['selected_round'],selection_unchanged=True,metrics=metrics,clients=scores,independent_window_mean_checks=[dict(client=i,passed=True,absolute_error=None,verified_upper_bound=1e-3,note='Original phase0 evaluate asserted <=1e-3 before writing each FP32 client; exact error was not persisted') for i in range(8)],test_values_decoded=0,metadata_recovery=True));run.js('new_checkpoints.json',dict(records=[record],test_values_decoded=0))
 proof['source_amendment']=dict(reason='Fix duplicate arm keyword while saving post-FP32 metadata; no optimizer/model/hyperparameter change',original_source_sha256=dict(proof['new_source_sha256']),prior_seconds=prior,preserved_phase0_files=True,fedavg_rounds_retrained=0)
 proof['new_source_sha256']={n:run.sha(P/n) for n in list(proof['new_source_sha256'])+['continue_fixed.py']};run.js('provenance.json',proof);run.verify(proof)
 cumulative_start=started-prior;remaining=1800-(time.perf_counter()-cumulative_start)-8
 process=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',str(P/'run.py'),'--worker',str(cumulative_start)]);code=process.wait();run.verify(proof)
 status=run.read(P/'worker_completion.json') if (P/'worker_completion.json').exists() else dict(complete=False,training_test_values_decoded=0,test_values_decoded=run.read(P/'test_data_audit.json')['test_values_decoded'] if (P/'test_data_audit.json').exists() else 0)
 status.update(prior_seconds=prior,total_seconds=time.perf_counter()-cumulative_start,budget_seconds=1800,worker_exit_code=code,deadline='independent OS GNU timeout SIGKILL; prior phase included',historical_files_unchanged=True);run.js('completion.json',status)
 for script in ['report.py','verify_results.py']:
  remaining=1800-(time.perf_counter()-cumulative_start)-1
  if remaining>0:r=subprocess.run(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B',str(P/script)]);status[script+'_complete']=r.returncode==0
 status.update(total_seconds=time.perf_counter()-cumulative_start,budget_compliant=time.perf_counter()-cumulative_start<=1800);run.js('completion.json',status)
 if (P/'RESULTS.md').exists():
  path=P/'RESULTS.md';path.write_text(path.read_text(encoding='utf-8').replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}"),encoding='utf-8')
 print('COMPLETE',__import__('json').dumps(status),flush=True)
if __name__=='__main__':main()
