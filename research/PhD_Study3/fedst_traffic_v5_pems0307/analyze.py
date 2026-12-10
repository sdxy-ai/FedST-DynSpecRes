"""Single-seed new-city replication; fixed DEV selections only."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
ARMS=['local','fedavg','specres','dynspec'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems03_mae','pems07_mae']
PAIRS=[('fedavg_vs_local','local','fedavg'),('specres_vs_fedavg','fedavg','specres'),('dynspec_vs_specres','specres','dynspec'),('dynspec_vs_fedavg','fedavg','dynspec')]
def read(name):
 with (HERE/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
 if not rows:return
 with (HERE/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def main():
 raw=json.loads((HERE/'raw_summary.json').read_text());fp=json.loads((HERE/'fp32_selected_check.json').read_text()) if (HERE/'fp32_selected_check.json').exists() else None;manifest=json.loads((HERE/'run_manifest.json').read_text());audit=json.loads((HERE/'data_audit.json').read_text());mapping=json.loads((HERE/'mapping_checks.json').read_text())
 stop=json.loads((HERE/'execution_stop.json').read_text()) if (HERE/'execution_stop.json').exists() else None
 stop2=json.loads((HERE/'execution_stop_phase2.json').read_text()) if (HERE/'execution_stop_phase2.json').exists() else None
 done=json.loads((HERE/'completion.json').read_text()) if (HERE/'completion.json').exists() else dict(complete=False,rounds=raw['rounds'],training_seconds=raw['training_seconds'],fp32_and_gate_seconds=0,total_seconds=stop2['cumulative_seconds'] if stop2 else stop['stop_accounting_upper_bound_seconds'],test_values_decoded=0)
 precisions=['BF16']+(['FP32'] if fp else [])
 budget_path=HERE/'budget_extension_authorization.json';budget=json.loads(budget_path.read_text())['cumulative_training_seconds'] if budget_path.exists() else 1500
 diagnostic_budget_path=HERE/'diagnostic_extension_authorization.json'
 if diagnostic_budget_path.exists():
  diagnostic_approval=json.loads(diagnostic_budget_path.read_text());assert diagnostic_approval['approved_by']=='user';budget=diagnostic_approval['cumulative_training_seconds']
 budget_compliant=done['total_seconds']<=budget
 assert budget_compliant or (stop and not done['complete'])
 assert done['test_values_decoded']==raw['test_values_decoded']==audit['test_values_decoded']==0
 if fp:assert fp['test_values_decoded']==0 and fp['checkpoint_selection_unchanged']
 continuation=json.loads((HERE/'continuation.json').read_text()) if (HERE/'continuation.json').exists() else None
 resume=json.loads((HERE/'resume_verification.json').read_text()) if (HERE/'resume_verification.json').exists() else None
 if continuation:
  assert hashlib.sha256(budget_path.read_bytes()).hexdigest()==continuation['authorization_sha256']
  assert hashlib.sha256((HERE/'continue_approved.py').read_bytes()).hexdigest()==continuation['wrapper_sha256']
  assert resume and resume['restored_round']==25 and resume['model_and_adam_exact'] and resume['python_numpy_cpu_cuda_rng_exact']
 if (HERE/'diagnostic_continuation.json').exists():
  diagnostic_continuation=json.loads((HERE/'diagnostic_continuation.json').read_text())
  assert hashlib.sha256(diagnostic_budget_path.read_bytes()).hexdigest()==diagnostic_continuation['authorization_sha256']
  assert hashlib.sha256((HERE/'complete_gates_approved.py').read_bytes()).hexdigest()==diagnostic_continuation['wrapper_sha256']
  assert all(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha for name,sha in diagnostic_continuation['frozen_artifact_sha256'].items())
 download=json.loads((HERE/'download.json').read_text(encoding='utf-8-sig'));assert download['complete'] and len(download['files'])==5 and download['seconds']<=1500 and download['total_bytes']<=200_000_000
 for item in download['files']:assert hashlib.sha256((HERE/item['path']).read_bytes()).hexdigest()==item['sha256']
 assert all(x['roundtrip'] and x['unique_ids'] and x['synthetic_noncontinuous_id_test'] for x in mapping)
 for name,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
 curves=read('curves.csv');client_rows=read('clients.csv');assert len(curves)==done['rounds']*4 and len(client_rows)==done['rounds']*32
 if continuation:
  old_curves=read('phase1_budget1500/curves.csv');old_clients=read('phase1_budget1500/clients.csv')
  assert curves[:len(old_curves)]==old_curves and client_rows[:len(old_clients)]==old_clients,'Original 25-round history changed'
 if fp:
  assert len(fp['arms'])==4 and all(len(fp['arms'][arm]['clients'])==8 for arm in ARMS)
 checkpoint=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert checkpoint['rounds']==done['rounds'] and len(checkpoint['states'])==4
 stats=read('client_stats.csv')
 for arm,state in checkpoint['states'].items():
  assert len(state['models'])==len(state['adam'])==8 and len(state['history'])==done['rounds'] and len(state['client_history'])==done['rounds']*8
  for cid,opt in enumerate(state['adam']):
   expected=done['rounds']*2*((int(stats[cid]['train_windows'])+1023)//1024);assert opt['state'] and all(int(p['step'].item())==expected for p in opt['state'].values())
 rows=[];client_selected=[];communication=[]
 for arm in ARMS:
  a=raw['arms'][arm];selected=a['selected'];trajectory=[x for x in curves if x['arm']==arm];assert int(min(trajectory,key=lambda x:float(x['mae']))['round'])==selected['round']
  scores=[('BF16',selected,selected['clients'])]
  if fp:
   assert selected['round']==fp['arms'][arm]['selected_round'];scores.append(('FP32',fp['arms'][arm]['metrics'],fp['arms'][arm]['clients']))
  for precision,metrics,clients in scores:
   rows.append(dict(precision=precision,arm=arm,round=selected['round'],training_rounds=done['rounds'],**{m:metrics[m] for m in MET}))
   client_selected.extend(dict(precision=precision,arm=arm,round=selected['round'],client=cid,city=stats[cid]['city'],cold=stats[cid]['cold'],**{m:value[m] for m in ['mae','rmse','h3','h6','h12']}) for cid,value in enumerate(clients))
  payload=0 if arm=='local' else 852352;assert all(int(x['up_bytes'])==int(x['down_bytes'])==payload for x in trajectory)
  communication.append(dict(arm=arm,shared_parameters=26636,private_parameters={'specres':512,'dynspec':710}.get(arm,0),up_per_round=payload,down_per_round=payload,total_up=a['total_up_bytes'],total_down=a['total_down_bytes'],compute_seconds=a['compute_seconds']))
 comparisons=[];last=[]
 for label,baseline,method in PAIRS:
  for precision in precisions:
   a=next(x for x in rows if x['arm']==baseline and x['precision']==precision);b=next(x for x in rows if x['arm']==method and x['precision']==precision)
   comparisons.append(dict(comparison=label,precision=precision,**{m+'_improvement':a[m]-b[m] for m in MET},mae_improvement_percent=100*(a['mae']-b['mae'])/a['mae'],scarce_improvement_percent=100*(a['scarce_mae']-b['scarce_mae'])/a['scarce_mae']))
  differences={m:[] for m in MET};end=done['rounds'];begin=max(1,end-9)
  for rnd in range(begin,end+1):
   a=next(x for x in curves if x['arm']==baseline and int(x['round'])==rnd);b=next(x for x in curves if x['arm']==method and int(x['round'])==rnd)
   for m in MET:differences[m].append(float(a[m])-float(b[m]))
  last.append(dict(comparison=label,start_round=begin,end_round=end,n=end-begin+1,**{m+'_wins':sum(value>0 for value in values) for m,values in differences.items()},**{m+'_mean_improvement':float(np.mean(values)) for m,values in differences.items()}))
 gates=read('gate_diagnostics.csv') if (HERE/'gate_diagnostics.csv').exists() else []
 if not gates and (HERE/'gate_clients_partial.json').exists():
  partial=json.loads((HERE/'gate_clients_partial.json').read_text());fingerprint=hashlib.sha256((HERE/'dynspec_selected.pt').read_bytes()).hexdigest()
  gates=[row for key,values in partial.items() if key.startswith(fingerprint+':') for row in values];write('gate_diagnostics_partial.csv',gates)
 gate_clients=sorted({int(x['client']) for x in gates});gate_complete=len(gates)==96 and len(gate_clients)==8
 if gate_complete and (HERE/'gate_diagnostics_partial.csv').exists():
  earlier_gates=read('gate_diagnostics_partial.csv');assert gates[:len(earlier_gates)]==earlier_gates,'Previously cached gate rows changed'
 assert len(gates)%12==0 and len(gates)<=96;gate_components=[];gate_summary=[]
 for precision in (['BF16','FP32'] if gates else []):
  components=[]
  for block in range(2):
   for order in range(3):
    rr=[x for x in gates if x['precision']==precision and int(x['block'])==block and int(x['order'])==order];assert len(rr)==len(gate_clients)
    differences=[float(x['high_minus_low']) for x in rr if x['high_minus_low'] not in ['',None]];assert differences
    row=dict(precision=precision,block=block,order=order,clients=len(differences),mean_abs_high_low=float(np.mean(np.abs(differences))),mean_signed_high_low=float(np.mean(differences)),mean_window_std=float(np.mean([float(x['gate_std']) for x in rr])),mean_within_window_std=float(np.mean([float(x['mean_within_window_std']) for x in rr])))
    components.append(row);gate_components.append(row)
  gate_summary.append(dict(precision=precision,evaluated_clients=len(gate_clients),expected_clients=8,complete=gate_complete,mean_abs_high_low=float(np.mean([x['mean_abs_high_low'] for x in components])),min_component_abs_high_low=min(x['mean_abs_high_low'] for x in components),max_component_abs_high_low=max(x['mean_abs_high_low'] for x in components),nonconstant_components=sum(x['mean_abs_high_low']>1e-6 and x['mean_window_std']>1e-6 for x in components)))
 gate_by_client=[]
 for cid in gate_clients:
  for precision in ['BF16','FP32']:
   rr=[x for x in gates if int(x['client'])==cid and x['precision']==precision];assert len(rr)==6
   valid=[x for x in rr if x['high_minus_low'] not in ['',None]]
   gate_by_client.append(dict(client=cid,city=rr[0]['city'],cold=rr[0]['cold'],precision=precision,valid_components=len(valid),mean_abs_high_low=float(np.mean([abs(float(x['high_minus_low'])) for x in valid])),responsive_components=sum(abs(float(x['high_minus_low']))>1e-6 and float(x['gate_std'])>1e-6 for x in valid)))
 write('gate_by_client.csv',gate_by_client)
 for filename,value in [('selected_metrics.csv',rows),('selected_clients.csv',client_selected),('comparisons.csv',comparisons),('last10_win_rates.csv',last),('communication.csv',communication),('gate_components.csv',gate_components),('gate_summary.csv',gate_summary)]:write(filename,value)
 def positive(label,metrics):return all(x[m+'_improvement']>0 for x in comparisons if x['comparison']==label for m in metrics)
 verdict=dict(federation_mean_and_scarce=positive('fedavg_vs_local',['mae','scarce_mae']),static_mean_and_scarce=positive('specres_vs_fedavg',['mae','scarce_mae']),dynamic_primary_four=positive('dynspec_vs_specres',['mae','rmse','h12','rich_mae']),dynamic_gate_responsive=all(x['nonconstant_components']==6 for x in gate_summary) if gate_complete else None)
 verdict['predictive_three_directions_replicated']=all(verdict[key] for key in ['federation_mean_and_scarce','static_mean_and_scarce','dynamic_primary_four']) if raw['rounds']==50 and fp else None
 verdict['all_three_replicated_directionally']=all(verdict.values()) if done['complete'] and fp and gate_complete else None
 text=['# FedST v5：PeMS03/07冻结方法跨城重训复现','']
 if done['complete'] and gate_complete:text+=['**最终状态：四臂50/50轮、32/32端固定FP32预测评分、8/8端双精度门控诊断全部完成。**','']
 text+=['本轮是新城市联邦重训复现，非零样本未见城市迁移。seed73，全部方法从原初始化训练；不使用PeMS04/08权重，不调超参。',f"四臂共同完成{done['rounds']}/50轮×2个完整本地epochs。累计计费至训练结束{done['training_seconds']:.2f}秒（恢复运行时包含前阶段已耗诊断与保守收尾账目，并非纯训练GPU时间）。TEST解码/评估均为0。",f"下载独立计时{download['seconds']:.2f}秒/1,500秒，累计计入{download['total_bytes']:,}字节/200,000,000字节；最终五文件{sum(x['bytes'] for x in download['files']):,}字节。包含历史失败尝试和保守协议预算，不把网络总字节混称最终文件字节。",f"逻辑batch=1,024，物理microbatch={manifest['checks']['physical_microbatch']}；本轮未改学习率、本地遍历次数、正则或模型结构。",'']
 if continuation:
  text+=['## 严格断点恢复与累计预算','',f"先前阶段25轮结果和完整断点保存在phase1_budget1500/。依据新授权，将此前保守耗时上界{continuation['previous_total_seconds']:.2f}秒计入累计预算，从第26轮继续；没有将已耗时间重置为零。32个模型、32个Adam状态均逐项相等，Python/NumPy/CPU/CUDA随机状态也均逐项相等，核验见resume_verification.json。",'原1,500秒阶段存在FP32预留不足导致的超时，事实与停止记录保留在execution_stop.json及阶段归档；扩大累计预算不抹去该错误。继续入口启用硬超时，并按检查点指纹逐端保存FP32及门控结果；主干、私有参数、优化器、正则、数据、划分和选轮规则保持冻结。','']
 if stop2 and not (HERE/'completion.json').exists():
  text+=['**全套任务未完成：50轮训练及全部FP32已完成，门控仅完成部分客户端。**',f"第二阶段线程式看门狗在累计计费{stop2['cumulative_seconds']:.2f}秒触发，超过授权{budget}秒上限{stop2['cumulative_seconds']-budget:.2f}秒，进程已退出。门控已持久化客户端为{gate_clients}，共{len(gate_clients)}/8端；未完成端不能填补或推断。该看门狗没有按预定时刻触发，原因尚未确认；后续诊断应由独立于Python工作线程的外部进程截止。",'预测质量表已覆盖完整50轮预算、四臂全部32个客户端的固定FP32复评分；门控表仅是已测子集，不代表全八端，不能称为全套实验完成或预算合规。','']
 elif stop and not (HERE/'completion.json').exists():
  text+=['**预算控制失误：FP32复评分超过预留，已中止。**',f"训练在25个共同轮次后按保护条件收束，但FP32仍在运行时已观测累计{stop['observed_over_budget_seconds_at_check']:.2f}秒，超过原1,500秒上限，随后中止。停止确认的保守时间上界{stop['stop_accounting_upper_bound_seconds']:.2f}秒包含控制与收尾间隔，不能称为精确GPU活动时长。原运行器只在诊断结束后检查总上限，缺少诊断阶段硬停止，这是本次实现不足。",'未生成完整FP32或高低流量门控结果；不填补、不估计、不用BF16冒充FP32。本轮不能称为预算内完成，也不能作为50轮定稿证据。后续继续前必须增加硬超时和诊断逐项持久化。','']
 else:text +=[f"累计训练及诊断{done['total_seconds']:.2f}秒，实验规定上限{budget}秒，预算合规={budget_compliant}。",'']
 if stop2 and (HERE/'completion.json').exists():
  result=json.loads((HERE/'gate_diagnostic_result.json').read_text());assert result['computed_clients']==[3,4,5,6,7] and result['reused_clients']==3
  text+=['第二阶段曾在线程式看门狗触发时累计计费3,338.72秒，超出当时3,300秒授权38.72秒；该事实保留在execution_stop_phase2.json，不把此前超时改写为当时合规。',f"随后实验规定仅补剩余门控、累计上限3,650秒。本次通过独立OS进程timeout/SIGKILL入口，仅新增客户端3/4/5/6/7的门控，复用0/1/2缓存，新增计费{done['total_seconds']-diagnostic_continuation['previous_cumulative_seconds']:.2f}秒。共96条记录（8端×2精度×2层×3阶），原3端缓存与原部分CSV前缀逐项一致。最新模型、Adam断点、四臂选中模型以及全部FP32预测评分/缓存的八份文件SHA256均未改变。没有重训，没有重跑预测评分，没有改超参，TEST解码仍为0。",'']
 if done['rounds']<50:text+=['**未完成预注册50轮，以下仅为共同完整轮次的开发结果，不作为充分训练后的正式复现结论。**','']
 for precision in precisions:
  text+=['## '+precision+'固定选中轮','','DEV按8端等权MAE最低择模，平局最早；所有指标同一轮。每轮在本地更新后、服务端聚合前评价八个客户端状态，FP32固定重评这同一组状态，不重新选轮。RMSE为各端RMSE的等权均值；H3/H6/H12分别为15/30/60分钟预测MAE。','','|方法|选中轮|MAE|RMSE|H3|H6|H12|富区|3天稀缺区|PeMS03|PeMS07|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for row in rows:
   if row['precision']==precision:text.append('|'+row['arm']+'|'+str(row['round'])+'|'+'|'.join(f'{row[m]:.4f}' for m in MET)+'|')
 text+=['','## 配对效应与结论','','下降为正，两个方法各自按相同预注册DEV规则择模。不是同轮比较；后面的末10轮表补充同轮轨迹证据。','','|比较|精度|MAE下降|RMSE下降|H12下降|富区下降|稀区下降|总MAE改善%|稀区改善%|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in comparisons:text.append(f"|{x['comparison']}|{x['precision']}|{x['mae_improvement']:+.4f}|{x['rmse_improvement']:+.4f}|{x['h12_improvement']:+.4f}|{x['rich_mae_improvement']:+.4f}|{x['scarce_mae_improvement']:+.4f}|{x['mae_improvement_percent']:+.3f}|{x['scarce_improvement_percent']:+.3f}|")
 text+=['',f"当前可用精度（{','.join(precisions)}）下的方向信号：联邦相对Local总MAE/稀缺区={verdict['federation_mean_and_scarce']}；静态相对FedAvg总MAE/稀缺区={verdict['static_mean_and_scarce']}；动态相对静态四项主指标={verdict['dynamic_primary_four']}。这不等同于50轮正式复现或统计显著。",'若某结论未复现，不改变旧城市证据，不调参补救，也不将该结论写成全城市普遍规律。本轮仅一个开发种子，不能据此宣称跨种子稳定或统计显著。','',f"## 共同末10轮：{max(1,done['rounds']-9)}–{done['rounds']}",'','重叠训练轮次是轨迹诊断，不是独立重复。','','|比较|MAE胜率|RMSE胜率|H12胜率|富区胜率|稀区胜率|平均MAE下降|平均稀区下降|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in last:text.append(f"|{x['comparison']}|{x['mae_wins']}/{x['n']}|{x['rmse_wins']}/{x['n']}|{x['h12_wins']}/{x['n']}|{x['rich_mae_wins']}/{x['n']}|{x['scarce_mae_wins']}/{x['n']}|{x['mae_mean_improvement']:+.4f}|{x['scarce_mae_mean_improvement']:+.4f}|")
 if raw['rounds']==50 and fp:
  ff=next(x for x in comparisons if x['comparison']=='fedavg_vs_local' and x['precision']=='FP32');ss=next(x for x in comparisons if x['comparison']=='specres_vs_fedavg' and x['precision']=='FP32');dd=next(x for x in comparisons if x['comparison']=='dynspec_vs_specres' and x['precision']=='FP32');df=next(x for x in comparisons if x['comparison']=='dynspec_vs_fedavg' and x['precision']=='FP32')
  sl=next(x for x in last if x['comparison']=='specres_vs_fedavg');dl=next(x for x in last if x['comparison']=='dynspec_vs_specres')
  harm=-dd['scarce_mae_improvement'];ratio=harm/dd['rich_mae_improvement']
  text+=['','## 三项预测结论的50轮开发判别（FP32为主）','',f"1. **联邦冷启动收益复现。** FedAvg相对Local总MAE下降{ff['mae_improvement']:.4f}（{ff['mae_improvement_percent']:.2f}%），稀缺区下降{ff['scarce_mae_improvement']:.4f}（{ff['scarce_improvement_percent']:.2f}%），但富区MAE增加{-ff['rich_mae_improvement']:.4f}。",f"2. **静态谱残差的本轮优势成立。** SpecRes相对FedAvg总MAE下降{ss['mae_improvement']:.4f}（{ss['mae_improvement_percent']:.2f}%），稀缺区下降{ss['scarce_mae_improvement']:.4f}。末10轮总MAE胜率{sl['mae_wins']}/10、稀缺区{sl['scarce_mae_wins']}/10。这反转了25轮时的负信号，说明不能将早期未充分训练结果当作最终否定。",f"3. **动态方案的四项主指标方向复现，但冷启动代价明显。** Dyn相对Spec总MAE下降{dd['mae_improvement']:.4f}（{dd['mae_improvement_percent']:.2f}%）、RMSE下降{dd['rmse_improvement']:.4f}、H12下降{dd['h12_improvement']:.4f}、富区MAE下降{dd['rich_mae_improvement']:.4f}；相对FedAvg总MAE下降{df['mae_improvement']:.4f}（{df['mae_improvement_percent']:.2f}%）。与此同时，稀缺区相对Spec增加{harm:.4f}（{-dd['scarce_improvement_percent']:.2f}%），约占富区收益{100*ratio:.1f}%，不是旧城市中不足1%的轻微权衡。",f"动态相对静态末10轮总MAE胜率{dl['mae_wins']}/10、富区{dl['rich_mae_wins']}/10、稀缺区{dl['scarce_mae_wins']}/10。PeMS03的选中模型MAE下降{dd['pems03_mae_improvement']:.4f}，PeMS07仅下降{dd['pems07_mae_improvement']:.4f}；PeMS07末10轮仅{dl['pems07_mae_wins']}/10胜静态，平均下降{dl['pems07_mae_mean_improvement']:+.4f}。不能将组合总体获益写成每个城市和每个群体均稳定改善。",'结论边界：三项预测方向在本次seed73、固定划分、新城市重训设定下成立；不是零样本迁移，也没有新增多种子证据。动态的总体/富区收益清楚，但冷启动损害与城市间不均衡必须保留。门控是否覆盖全八端应按下一节完成度单独判断。']
 if not done['complete'] and not fp:
  ff=next(x for x in comparisons if x['comparison']=='fedavg_vs_local');ss=next(x for x in comparisons if x['comparison']=='specres_vs_fedavg');dd=next(x for x in comparisons if x['comparison']=='dynspec_vs_specres');dl=next(x for x in last if x['comparison']=='dynspec_vs_specres')
  text+=['','## 本轮25轮BF16开发判断','',f"仅联邦冷启动收益已有明确的当前预算信号：FedAvg相对Local总MAE下降{ff['mae_improvement']:.4f}（{ff['mae_improvement_percent']:.2f}%），稀缺区下降{ff['scarce_mae_improvement']:.4f}（{ff['scarce_improvement_percent']:.2f}%），但富区退步{-ff['rich_mae_improvement']:.4f}。",f"静态残差的当前信号为负：SpecRes相对FedAvg总MAE增加{-ss['mae_improvement']:.4f}，稀缺区增加{-ss['scarce_mae_improvement']:.4f}。动态相对静态在选中检查点总MAE下降{dd['mae_improvement']:.4f}、H12下降{dd['h12_improvement']:.4f}、富区下降{dd['rich_mae_improvement']:.4f}，但稀缺区增加{-dd['scarce_mae_improvement']:.4f}；末10轮总MAE仅{dl['mae_wins']}/{dl['n']}获胜，平均总MAE下降为{dl['mae_mean_improvement']:+.4f}。",'因此当前不能声称静态谱残差优势已跨城复现，也不能声称动态在轨迹上稳定优于静态。所有方法选中轮均为25，说明仍可能受未充分训练影响；既不据此正式否定方法，也不把一个末轮改善包装成完整复现成功。FP32与门控缺失，三项正式复现结论保持未决。', '追加预算问题已在看预测结果前根据稳态耗时发出，未因正负结果调整任何超参。下一次如获准继续，continue_approved.py会保留本阶段资产、按累计账目恢复Adam，并增加硬超时及逐端诊断落盘；该入口当前尚未执行。']
 text+=['','## 高低流量门控','',f"仅完成{len(gate_clients)}/8端，ID={gate_clients}。预注册规则以TRAIN窗口历史流量q25/q75定义分组，DEV只沿用阈值，未用未来目标定义高峰。"+('完整逐端分布在gate_diagnostics.csv。' if gate_complete else '部分逐端分布在gate_diagnostics_partial.csv，尚未生成完整gate_diagnostics.csv。'),'','|精度|已测客户端|平均绝对高低差|层×阶绝对差范围|非恒定层×阶|','|---|---:|---:|---:|---:|']
 for x in gate_summary:text.append(f"|{x['precision']}|{x['evaluated_clients']}/8|{x['mean_abs_high_low']:.5f}|{x['min_component_abs_high_low']:.5f}–{x['max_component_abs_high_low']:.5f}|{x['nonconstant_components']}/6|")
 if gate_by_client:
  text+=['','逐端绝对高低流量门控差（六个层×阶的平均，非概率精度指标）：','','|客户端|城市|资源组|BF16平均绝对差|FP32平均绝对差|FP32响应阶数|','|---:|---|---|---:|---:|---:|']
  for cid in gate_clients:
   a=next(x for x in gate_by_client if x['client']==cid and x['precision']=='BF16');b=next(x for x in gate_by_client if x['client']==cid and x['precision']=='FP32');group='3天稀缺' if str(a['cold']).lower()=='true' else '富数据'
   text.append(f"|{cid}|{a['city']}|{group}|{a['mean_abs_high_low']:.5f}|{b['mean_abs_high_low']:.5f}|{b['responsive_components']}/6|")
  text+=['','八端门控均有可观测的高低流量响应；这说明门控没有退化为常数，不等同于所有城市或稀缺端预测质量均提高。冷启动损害及PeMS07逐轮优势不稳定仍按预测结果如实保留。']
 if not gates:text+=['','未执行完成，暂无门控分布结果，不能判断是否具有非退化状态响应。']
 text+=['','## 通信与计算成本','','字节为8端FP32参数总计，不含协议头和本地磁盘断点；私有参数永不上传。各臂单独计算耗时含逐轮DEV。','','|方法|私有参数/端|每轮上行|每轮下行|总上行|计算秒|','|---|---:|---:|---:|---:|---:|']
 for x in communication:text.append(f"|{x['arm']}|{x['private_parameters']}|{x['up_per_round']}|{x['down_per_round']}|{x['total_up']}|{x['compute_seconds']:.2f}|")
 costs={x['arm']:x['compute_seconds'] for x in communication};text+=['',f"动态相对静态实测训练及DEV计算开销{100*(costs['dynspec']/costs['specres']-1):+.1f}%；额外198个私有门控参数不增加模型通信，不能称为计算免费。"]
 text+=['','## 数据与封存','','PeMS03的358个TXT编号已逐一映射至NPZ列索引，道路端点映射和逆映射均通过；非连续编号合成单元测试通过。PeMS07范围校验通过。各城各4个METIS区域；0/1富区、2/3仅持TRAIN末864步。标准化仅拟合各端自身TRAIN；24步窗口不跨TRAIN/DEV边界。ZIP仅读取DEV结束前缀，TEST未转为数组。', '原始下载URL/字节/SHA256见download.json，分区和各端统计见partition_*.npz/client_stats.csv。全部历史源散列未改变。latest_training.pt已核对完整共同轮次、32个客户端模型和32份Adam及各参数累计步数。','方法冻结后本轮不下载其他城市、不进行TEST预测，也不将DEV并入TRAIN。']
 text+=['',f"PeMS03原CSV中有{audit['cities'][0]['zero_distance_rows']}条零距离记录（预检确认是自环），按原规则排除自环；sigma仍按原始全部距离标准差计算，高斯核公式不改。PeMS07零距离记录{audit['cities'][1]['zero_distance_rows']}条。这是数据格式QC兼容修正，发生在任何DEV预测前。",'','## 五个原始文件校验','','固定官方仓库版本：9c2e19b98c4cedf1f35214d8789685b6381b3aad。有限Range下载所得压缩文件均通过Git Blob SHA1与下列SHA256核验；解码传输包装不等于解码TEST数值。','','|文件|字节|SHA256|来源|','|---|---:|---|---|']
 for item in download['files']:text.append(f"|{item['path']}|{item['bytes']}|{item['sha256']}|[固定版本原始文件]({item['url']})|")
 (HERE/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
 summary=dict(experiment='new_city_federated_retraining_not_zero_shot',seed=73,complete=bool(done['complete'] and gate_complete),training_complete=raw['rounds']==50,rounds=done['rounds'],total_seconds=done['total_seconds'],total_time_is_conservative_stop_upper_bound=not (HERE/'completion.json').exists() and not stop2,budget_compliant=budget_compliant,original_training_budget_exceeded=bool(stop and stop['observed_over_budget_seconds_at_check']>1500),phase2_training_budget_exceeded=bool(stop2 and stop2['cumulative_seconds']>3300),fp32_complete=bool(fp),gate_complete=gate_complete,gate_clients_completed=gate_clients,authorized_training_seconds=budget,download_seconds=download['seconds'],download_budgeted_bytes=download['total_bytes'],test_values_decoded=0,source_hashes_unchanged=True,checkpoint_verified=True,physical_microbatch=manifest['checks']['physical_microbatch'],verdict=verdict,comparisons=comparisons,gate_summary=gate_summary)
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
