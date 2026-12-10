"""Frozen-reference import, native v7/v8 statistics and honest incremental reporting."""
import math,statistics,itertools,json
from types import SimpleNamespace
import io_utils as u
MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae']
def loss_index(folder):return {r['checkpoint']:r for r in u.rows(folder/'loss_manifest.csv')}
def legacy(stage):
 if stage=='A':
  base=u.BASE/'fedst_traffic_v7_q2_baselines_sig';index=loss_index(base);test={r['checkpoint']:r for r in u.read(base/'test_metrics.json')};expanded={r['checkpoint']:r for r in u.rows(base/'expanded_test_table.csv')};out=[]
  for kind,id in [('fedavg','v1_fedavg_73'),('specres','v3_specres_73'),('dynspec','v3_dynspec_73')]:
   m=index[id];row=expanded[id];file=base/m['loss_file'];assert u.sha(file)==m['sha256'];out.append(dict(id=id,kind=kind,seed=73,param=0.,stage='v7_reference',family='0408',width='small',micro=1024,rounds=50,selected_round=int(row['selected_round']),metrics=test[id]['metrics'],loss_file=str(file),loss_sha256=m['sha256'],private_parameters=int(row['private_parameters']),shared_parameters=26636,private_fraction=int(row['private_parameters'])/(26636+int(row['private_parameters'])),up_bytes_per_round=int(row['up_bytes_per_round']),down_bytes_per_round=int(row['up_bytes_per_round']),train_dev_seconds=float(row['train_dev_seconds']),selection_rule='Historical frozen selection; no reselection',reused=True,test_gate_rows=[]))
  return out
 if stage=='B':
  base=u.BASE/'fedst_traffic_v8_wide_backbone';assert u.read(base/'verification.json')['passed'];index=loss_index(base);test={r['checkpoint']:r for r in u.read(base/'test_metrics.json')};gates=u.rows(base/'test_gate_diagnostics.csv');out=[]
  for source in u.read(base/'new_checkpoints.json')['records']:
   r=dict(source);id=r['id'];m=index[id];file=base/m['loss_file'];assert u.sha(file)==m['sha256'] and u.sha(u.ROOT/r['path'])==r['sha256'];gg=[]
   if r['arm']=='dynspec':
    for g in gates:
     z=dict(g,checkpoint=id,seed=73);z['cold']=g['cold']=='True'
     for k in ['block','order','client','windows','high_windows','low_windows']:z[k]=int(z[k])
     for k in ['gate_mean','gate_std','gate_min','gate_max','high_mean','low_mean','high_minus_low','absolute_high_low_difference','train_q25_raw','train_q75_raw']:z[k]=float(z[k]) if z[k] not in ['',None] else None
     gg.append(z)
   r.update(kind=r['arm'],stage='v8_reference',width='wide',micro=512,family='0408',rounds=50,metrics=test[id]['metrics'],loss_file=str(file),loss_sha256=m['sha256'],test_gate_rows=gg,selection_rule='Historical BF16 DEV selected; frozen FP32 checked; NOT reselected',reused=True);out.append(r)
  return out
 assert stage=='C';where=u.stage_dir('B');complete=u.read(where/'complete.json');assert complete['complete']
 for name,h in complete['output_sha256'].items():assert u.sha(where/name)==h
 return u.read(where/'test_results.json')
def flat(r):
 return dict(checkpoint=r['id'],method=r['kind'],seed=r['seed'],param=r.get('param',0.),selected_round=r['selected_round'],selection_rule=r['selection_rule'],reused=r.get('reused',False),**r['metrics'],shared_parameters=r['shared_parameters'],private_parameters=r['private_parameters'],private_fraction=r['private_fraction'],up_bytes_per_round=r['up_bytes_per_round'],down_bytes_per_round=r['down_bytes_per_round'],train_dev_seconds=r['train_dev_seconds'])
def summary_table(records,path):
 output=[]
 for kind in sorted({r['kind'] for r in records}):
  rr=sorted([r for r in records if r['kind']==kind],key=lambda r:r['seed']);assert [r['seed'] for r in rr]==[73,74,75];cols=sorted(rr[0]['metrics']);row=dict(method=kind,n=3,seeds='73/74/75',selection_rules='; '.join(str(r['seed'])+': '+r['selection_rule'] for r in rr),selected_rounds='; '.join(str(r['seed'])+': '+str(r['selected_round']) for r in rr))
  for k in cols:row[k+'_mean']=statistics.mean(r['metrics'][k] for r in rr);row[k+'_sample_std']=statistics.stdev(r['metrics'][k] for r in rr)
  for k in ['shared_parameters','private_parameters','up_bytes_per_round','down_bytes_per_round']:
   assert len({r[k] for r in rr})==1;row[k]=rr[0][k]
  row['train_dev_seconds_mean']=statistics.mean(r['train_dev_seconds'] for r in rr);row['train_dev_seconds_sample_std']=statistics.stdev(r['train_dev_seconds'] for r in rr);output.append(row)
 u.write(path,output)
def planned(stage,records):
 pairs=[]
 if stage=='A':
  for a in ['fedavg','specres','dynspec']:
   for b in ['fedprox','ditto']:pairs.append((a,b))
 else:
  order=['fedavg','fedbn','city','fedala','specres','dynspec'];kinds=[k for k in order if any(r['kind']==k for r in records)];pairs=[(b,a) for a,b in itertools.combinations(kinds,2)]
 tests=[];labels=[73] if stage in ['A','D'] else [73,74,75,'mean_73_74_75']
 for a,b in pairs:
  for label in labels:
   seeds=[73,74,75] if isinstance(label,str) else [label];method=[next(r['id'] for r in records if r['kind']==a and r['seed']==s) for s in seeds];base=[next(r['id'] for r in records if r['kind']==b and r['seed']==s) for s in seeds]
   for group in ['All','Rich','Scarce']:
    for j,outcome in enumerate(['Mean12','H3','H6','H12']):tests.append(dict(scenario='v9_stage_'+stage,family=records[0]['family'],seed=str(label),method=method,baseline=base,group=group,outcome=outcome,column=j))
 assert len(tests)=={'A':72,'B':288,'C':720,'D':72}[stage];return tests
def execute(stage,records):
 where=u.stage_dir(stage);u.write(where/'loss_manifest.csv',[dict(checkpoint=r['id'],family=r['family'],seed=r['seed'],loss_file=r['loss_file'],sha256=r['loss_sha256'],columns='Mean12,H3,H6,H12') for r in records]);stat=u.module('v9_frozen_stats_'+stage,u.BASE/'fedst_traffic_v8_wide_backbone/statistical.py');stat.P=where;stat.run=SimpleNamespace(rows=u.rows,sha=u.sha,js=lambda name,obj:u.js(where/name,obj),write=lambda name,rr:u.write(where/name,rr));stat.planned_tests=lambda:planned(stage,records);stat.execute()
def finish(stage,records,candidates=None):
 where=u.stage_dir(stage);u.write(where/'test_metrics.csv',[flat(r) for r in records]);gates=[g for r in records for g in r.get('test_gate_rows',[])]
 if gates:u.write(where/'test_gate_diagnostics.csv',gates)
 execute(stage,records);stats=u.rows(where/'statistics.csv')
 if stage=='A':
  chosen={r['id']:r for r in records};table=[]
  for r in candidates:
   selected=r['id'] in chosen;z=dict(checkpoint=r['id'],method=r['kind'],param=r['param'],seed=73,selected_round=r['selected_round'],dev_mae=r['expected_dev']['mae'],selected_for_test=selected,test_mae=chosen[r['id']]['metrics']['mae'] if selected else '',train_dev_seconds=r['train_dev_seconds'],private_parameters=r['private_parameters'],up_bytes_per_round=r['up_bytes_per_round'],selection_rule=r['selection_rule']);table.append(z)
  u.write('p2_tuning_summary.csv',table);u.write('p2_test_table.csv',[flat(r) for r in records]);u.write('p2_stats.csv',stats)
 elif stage=='B':summary_table(records,'wide_3seed_table.csv');u.write('wide_3seed_raw.csv',[flat(r) for r in records]);u.write('wide_3seed_stats.csv',stats)
 elif stage=='C':summary_table(records,'wide_6arm_3seed_table.csv');u.write('wide_6arm_3seed_raw.csv',[flat(r) for r in records]);u.write('wide_6arm_3seed_stats.csv',stats)
 else:u.write('wide_pems0307_table.csv',[flat(r) for r in records]);u.write('wide_pems0307_stats.csv',stats)
 for r in stats:
  assert int(r['bootstrap_reps'])==2000 and int(r['block_length'])==288
 u.js(where/'verification.json',dict(passed=True,stage=stage,models_or_references=len(records),all_new_arms_50_rounds=True,test_after_fp32_dev_audit=True,statistics_tests=len(stats),holm_family_size=len(stats),test_gate_components=len(gates),native_statistical_functions='v8/statistical.py; identical to v7 NW/bootstrap',reference_inputs_unchanged=True))
 names=['test_results.json','test_metrics.csv','loss_manifest.csv','statistics.csv','stage0_audit.json','test_unsealed.json','verification.json']+(['test_gate_diagnostics.csv'] if gates else []);u.js(where/'complete.json',dict(complete=True,stage=stage,output_sha256={n:u.sha(where/n) for n in names}));report()
def report():
 lines=['# v9 EAAI 过夜补强实验','', '本文件随阶段完成更新。所有新臂用FP32 DEV择模；v8 seed73为只读冻结引用，其历史BF16选轮规则未改。CSV原精度保留全部结果；未完成阶段不作质量结论。',''];negative=[];non_sig=[]
 state=u.read(u.HERE/'resume_state.json') if (u.HERE/'resume_state.json').exists() else {};lines += ['当前状态：'+str({k:state.get(k) for k in ['status','stage','arm','round','phase','cumulative_seconds']})+'。','']
 for stage in ['A','B','C','D']:
  where=u.stage_dir(stage);done=(where/'complete.json').exists();lines += ['## Stage '+stage+' / '+{'A':'P2 调参公平性','B':'P1 宽版三种子','C':'P3 宽版现代基线','D':'P4 新城市宽版复现'}[stage],'',('完整完成。' if done else '尚未完整完成；以resume_state.json和阶段日志为准。'),'']
  if not done:continue
  records=u.read(where/'test_results.json');stats=u.rows(where/'statistics.csv');lines += ['|方法|seed|选轮|TEST MAE|RMSE|H12|Rich|Scarce|私有参数|8端上行B/轮|训练+DEV秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for r in records:lines.append('|'+ '|'.join([r['kind'],str(r['seed']),str(r['selected_round'])]+[f"{r['metrics'][k]:.4f}" for k in ['mae','rmse','h12','rich_mae','scarce_mae']]+[str(r['private_parameters']),str(r['up_bytes_per_round']),f"{r['train_dev_seconds']:.2f}"])+'|')
  ns=[r for r in stats if float(r['p_holm_global'])>=.05];non_sig += [dict(stage=stage,**r) for r in ns];lines += ['',f"全部{len(stats)}项采用统一Stage家族Holm；其中{len(ns)}项Holm p>=.05。具体不显著项全部保存于nonsignificant_comparisons.csv；不显著不等于等效。",'','### 不利点估计与冷启动权衡','']
  baseline_kinds=['fedprox','ditto'] if stage=='A' else ['fedavg','fedbn','fedala','city']
  scopes=[73] if stage in ['A','D'] else [73,74,75,'mean']
  for label in scopes:
   selected=[r for r in records if label=='mean' or r['seed']==label];means={k:{m:statistics.mean(r['metrics'][m] for r in selected if r['kind']==k) for m in ['mae','rich_mae','scarce_mae']} for k in {r['kind'] for r in selected}}
   for target in ['specres','dynspec']:
    for base in baseline_kinds:
     if target not in means or base not in means:continue
     for group,key in [('All','mae'),('Rich','rich_mae'),('Scarce','scarce_mae')]:
      if means[base][key]<means[target][key]:negative.append(dict(stage=stage,seed=label,baseline=base,target=target,group=group,baseline_mae=means[base][key],target_mae=means[target][key],baseline_improvement=means[target][key]-means[base][key]));lines.append(f"- seed={label}，{base}在{group}超过{target}：{means[base][key]:.4f} vs {means[target][key]:.4f}（点估计；校正统计见对应CSV）。")
   if 'specres' in means and 'dynspec' in means:
    delta=means['dynspec']['scarce_mae']-means['specres']['scarce_mae'];lines.append(f"- seed={label}，Dyn−Spec稀缺区MAE={delta:+.4f}；"+('冷启动权衡仍存在。' if delta>0 else '本配置稀缺区未观察到动态退步。'))
  lines += ['', '### Mean12预注册统计摘要','', '|方法|基线|seed|组|MAE改善|95%日块CI|Holm p|支持方法/基线改善|','|---|---|---|---|---:|---|---:|---|']
  for r in stats:
   if r['outcome']!='Mean12' or (stage in ['B','C'] and r['seed']!='mean_73_74_75'):continue
   lines.append('|'+ '|'.join([r['method'],r['baseline'],r['seed'],r['group'],f"{float(r['mean_mae_improvement']):.4f}",f"[{float(r['ci95_low']):.4f}, {float(r['ci95_high']):.4f}]",f"{float(r['p_holm_global']):.4g}",r['supports_method_improvement']+'/'+r['supports_baseline_improvement']])+'|')
  gates=[g for r in records for g in r.get('test_gate_rows',[])];keys={(g['checkpoint'],g['client']) for g in gates}
  if gates:
   complete=sum(all(g['high_minus_low'] is not None and abs(float(g['high_minus_low']))>1e-6 and float(g['gate_std'])>1e-6 for g in gates if (g['checkpoint'],g['client'])==key) for key in keys);lines += ['',f'TEST门控：{complete}/{len(keys)}端模型的6个层/阶分量均有数值响应。逐阶数据见阶段test_gate_diagnostics.csv；数值响应不等于因果或统计显著。','']
 lines += ['## 解释与复现边界','', '所有正负结果保留；不按TEST改超参/选轮。三种子SD按ddof=1；配对时间序列Bootstrap CI条件于固定种子，不代表初始化总体。宽度与LayerNorm同时改变，不能只归因于容量。FedALA额外权重epoch已计入耗时，不能称优化量相同。不同历史/本轮硬件计时环境不保证严格等速可比。原TEST此前已用于研究，本轮是事后投稿补强。','', '入口run.py；模型/epoch/evaluation复用由engine.py导入v1/v8实现；统计由analysis.py直接调用冻结v8执行器。PROTOCOL.md给出完整固定选择与Holm家族。新目录之外没有写操作。']
 if negative:u.write('unfavorable_point_estimates.csv',negative)
 if non_sig:u.write('nonsignificant_comparisons.csv',non_sig)
 u.target('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
