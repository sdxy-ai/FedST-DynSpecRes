"""Refresh status files and verify protected artifacts; no model inference."""
import time
import run
P=run.HERE
def main():
 start=time.perf_counter();status=run.read(P/'completion.json');assert status['complete'] and status['report.py_complete'] and status['verify_results.py_complete']
 proof=run.read(P/'provenance.json');run.verify(proof);manifest=run.read(P/'approved_resume_manifest.json');checks=[]
 for path,expected in manifest['completed_files_sha256'].items():
  observed=run.sha(run.ROOT/path);assert observed==expected;checks.append(dict(path=path,before_sha256=expected,after_sha256=observed,unchanged=True))
 assert len(checks)==9;run.write('frozen_baseline_hash_verification.csv',checks)
 restore=run.read(P/'resume_verification.json');assert restore['passed'] and restore['models_exact']==restore['adam_exact']==8 and all(restore[k] for k in ['rng_python_exact','rng_numpy_exact','rng_cpu_exact','rng_cuda_exact'])
 dev=run.rows(P/'resume_fp32_dev_check.csv');assert len(dev)==4 and all(r['passed']=='True' and float(r['max_metric_error'])<=1e-3 for r in dev)
 old=run.read(P/'phase1_before_resume/resume_state.json');records=run.read(P/'new_checkpoints.json')['records'];progress=[];states={}
 for r in records:
  arm=r['arm'];curves=run.rows(P/arm/'curves.csv');assert len(curves)==50 and int(curves[-1]['round'])==50
  path=P/arm/'latest_training.pt';states[arm]=dict(old['states'][arm],round=50,latest_sha256=run.sha(path),completion_verified_by='complete worker and 50 consecutive curve rows')
  progress.append(dict(arm=arm,completed_rounds=50,target_rounds=50,selected_round=r['selected_round'],fp32_dev_mae=r['expected_dev']['mae'],fp32_dev_complete=True,selected_checkpoint=r['path'],selected_sha256=r['sha256'],latest_checkpoint=str(path.relative_to(run.ROOT)),**{k:r[k] for k in ['shared_parameters','private_parameters','private_fraction','up_bytes_per_round','down_bytes_per_round','train_dev_seconds']}))
 run.write('training_status.csv',progress);run.js('resume_state.json',dict(status='COMPLETE',states=states,remaining_rounds={r['arm']:0 for r in records},training_test_values_decoded=0,test_values_decoded=status['test_values_decoded'],test_unsealed=True))
 verification=run.read(P/'verification.json');assert verification['passed'];verification.update(protected_baseline_files_unchanged=9,resume_round6_model_adam_rng_exact=True,four_arm_frozen_fp32_dev_audit_passed=True,protocol_unchanged=True)
 elapsed=time.perf_counter()-start;verification['post_resume_artifact_seconds']=elapsed;run.js('verification.json',verification)
 status['post_resume_artifact_seconds']=elapsed;status['total_seconds_including_artifact_finalization']=status['total_seconds']+elapsed;assert status['total_seconds_including_artifact_finalization']<3100;run.js('completion.json',status)
 path=P/'RESULTS.md';report=path.read_text(encoding='utf-8');report+=f"\n只读资产收尾核验{elapsed:.2f}秒，计入后累计{status['total_seconds_including_artifact_finalization']:.2f}秒。九个冻结基线文件前后指纹逐项见frozen_baseline_hash_verification.csv；training_status.csv及resume_state.json已更新为四臂完整50轮，原第6轮断点与上一阶段状态保留在phase1_before_resume/。\n";path.write_text(report,encoding='utf-8')
 print('FINALIZED',status['total_seconds_including_artifact_finalization'],'9 protected files unchanged',flush=True)
if __name__=='__main__':main()
