"""Three-seed DEV-only method decision and sealed TEST preparation."""
import csv,json,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v3';V1=HERE.parent/'fedst_traffic_v1';V0=HERE.parent/'fedst_traffic_v0'
ARMS=['specres','dynspec'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae'];CORE=['mae','rmse','h12','rich_mae']
def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def write(name,rows):
 if not rows:return
 with (HERE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--final-method',choices=ARMS);args=parser.parse_args()
 done=json.loads((HERE/'completion.json').read_text());manifest=json.loads((HERE/'run_manifest.json').read_text());assert done['total_seconds']<=1000 and done['test_values_decoded']==0
 verification=json.loads((HERE/'checkpoint_verification.json').read_text());assert verification['adam_next_step_roundtrip'] and verification['full_first_round_state_verified']
 progress=json.loads((HERE/'progress.json').read_text());assert progress['rounds']==done['rounds'] and progress['test_values_decoded']==0
 latest=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert latest['rounds']==done['rounds'] and latest['test_values_decoded']==0 and len(latest['states'])==4
 client_stats=json.loads((HERE/'data_reference.json').read_text())['client_stats']
 for key,state in latest['states'].items():
  assert len(state['models'])==len(state['adam'])==8 and len(state['history'])==done['rounds'] and len(state['client_history'])==done['rounds']*8
  for cid,opt in enumerate(state['adam']):
   expected_steps=done['rounds']*2*((int(client_stats[cid]['train_windows'])+1023)//1024)
   assert opt['state'] and all(int(p['step'].item())==expected_steps for p in opt['state'].values()),(key,cid,expected_steps)
 for path,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
 selected=[];paired=[];aggregate=[];trajectory=[];communication=[];gate_components=[];gate_seeds=[];checkpoints={};common=[]
 for seed in [73,74,75]:
  folder=OLD if seed==73 else HERE/f'seed{seed}';raw=json.loads((folder/'raw_summary.json').read_text());fp=json.loads((folder/'fp32_selected_check.json').read_text());curves=read(folder/'curves.csv');gates=read(folder/'gate_diagnostics.csv')
  assert raw['test_values_decoded']==0 and fp['test_values_decoded']==0 and fp['checkpoint_selection_unchanged'] and len(gates)==96
  if seed!=73:
   assert len(curves)==done['rounds']*2 and len(read(folder/'clients.csv'))==done['rounds']*16
   ck=manifest['checks'][str(seed)];assert ck['initial_prediction_max_difference']==0 and ck['initial_gate_gradient']==0 and ck['gate_gradient_after_V_update']>0 and ck['private_broadcast_preserved']
  for arm in ARMS:
   a=raw['arms'][arm];q=a['selected'];rr=[x for x in curves if x['arm']==arm];assert q['round']==int(min(rr,key=lambda x:float(x['mae']))['round']) and q['round']==fp['arms'][arm]['selected_round']
   for precision,r in [('BF16',q),('FP32',fp['arms'][arm]['metrics'])]:selected.append(dict(seed=seed,precision=precision,arm=arm,round=q['round'],training_rounds=raw['rounds'],**{m:r[m] for m in MET}))
   comparable=[x for x in rr if int(x['round'])<=done['rounds']];cb=min(comparable,key=lambda x:float(x['mae']));common.append(dict(seed=seed,arm=arm,round=int(cb['round']),training_rounds=done['rounds'],**{m:float(cb[m]) for m in MET}))
   assert all(int(x['up_bytes'])==852352 and int(x['down_bytes'])==852352 for x in rr)
   communication.append(dict(seed=seed,arm=arm,shared_parameters=26636,private_parameters=512 if arm=='specres' else 710,up_per_round=852352,down_per_round=852352,total_up=a['total_up_bytes'],total_down=a['total_down_bytes'],compute_seconds=a['compute_seconds']))
   path=folder/f'{arm}_selected.pt';checkpoints[seed,arm]=dict(seed=seed,arm=arm,selected_round=q['round'],training_rounds=raw['rounds'],eligible_for_final_test=bool(done['complete']),path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
  for precision in ['BF16','FP32']:
   a=next(x for x in selected if x['seed']==seed and x['precision']==precision and x['arm']=='specres');b=next(x for x in selected if x['seed']==seed and x['precision']==precision and x['arm']=='dynspec');harm=max(0,b['scarce_mae']-a['scarce_mae']);rich_gain=a['rich_mae']-b['rich_mae'];total_gain=a['mae']-b['mae']
   paired.append(dict(seed=seed,precision=precision,**{m+'_improvement':a[m]-b[m] for m in MET},mae_improvement_percent=100*total_gain/a['mae'],scarce_harm=harm,scarce_harm_percent=100*harm/a['scarce_mae'],scarce_harm_to_rich_gain=harm/rich_gain if rich_gain>0 else None,scarce_harm_to_total_gain=harm/total_gain if total_gain>0 else None))
  diff={m:[] for m in ['mae','rmse','h12','rich_mae','scarce_mae']};last=min(done['rounds'],max(int(x['round']) for x in curves))
  for rnd in range(max(1,last-9),last+1):
   a=next(x for x in curves if x['arm']=='specres' and int(x['round'])==rnd);b=next(x for x in curves if x['arm']=='dynspec' and int(x['round'])==rnd)
   for metric in diff:diff[metric].append(float(a[metric])-float(b[metric]))
  trajectory.append(dict(seed=seed,start_round=max(1,last-9),end_round=last,rounds=len(diff['mae']),**{m+'_wins':sum(x>0 for x in d) for m,d in diff.items()},**{m+'_mean_improvement':float(np.mean(d)) for m,d in diff.items()}))
  for precision in ['FP32','BF16']:
   comps=[]
   for block in range(2):
    for order in range(3):
     rr=[x for x in gates if x['precision']==precision and int(x['block'])==block and int(x['order'])==order];assert len(rr)==8
     good=[x for x in rr if x['high_minus_low']!=''];ds=[float(x['high_minus_low']) for x in good]
     z=dict(seed=seed,precision=precision,block=block,order=order,clients_with_high_low=len(good),mean_abs_high_low=float(np.mean(np.abs(ds))) if ds else None,mean_signed_high_low=float(np.mean(ds)) if ds else None,mean_window_gate_std=float(np.mean([float(x['gate_std']) for x in rr])),mean_within_window_std=float(np.mean([float(x['mean_within_window_std']) for x in rr])),relative_residual_rms=float(np.mean([float(x['relative_residual_rms']) for x in rr])))
     gate_components.append(z);comps.append(z)
   valid=[x['mean_abs_high_low'] for x in comps if x['mean_abs_high_low'] is not None]
   gate_seeds.append(dict(seed=seed,precision=precision,min_component_abs_high_low=min(valid),max_component_abs_high_low=max(valid),mean_abs_high_low=float(np.mean(valid)),mean_window_gate_std=float(np.mean([x['mean_window_gate_std'] for x in comps])),mean_within_window_std=float(np.mean([x['mean_within_window_std'] for x in comps])),nonconstant_components=sum(x['mean_window_gate_std']>1e-6 and (x['mean_abs_high_low'] or 0)>1e-6 for x in comps)))
 for precision in (['BF16','FP32'] if done['complete'] else []):
  for arm in ARMS:
   rr=[x for x in selected if x['precision']==precision and x['arm']==arm];assert len(rr)==3
   aggregate.append(dict(precision=precision,arm=arm,n=3,**{m+'_mean':float(np.mean([x[m] for x in rr])) for m in MET},**{m+'_sd':float(np.std([x[m] for x in rr],ddof=1)) for m in MET}))
 for name,rows in [('selected_metrics.csv',selected),('aggregate_metrics.csv',aggregate),('paired_improvements.csv',paired),('last10_win_rates.csv',trajectory),('communication.csv',communication),('gate_components.csv',gate_components),('gate_by_seed.csv',gate_seeds)]:write(name,rows)
 common_agg=[]
 for arm in ARMS:
  rr=[x for x in common if x['arm']==arm];common_agg.append(dict(arm=arm,n=3,training_rounds=done['rounds'],**{m+'_mean':float(np.mean([x[m] for x in rr])) for m in MET},**{m+'_sd':float(np.std([x[m] for x in rr],ddof=1)) for m in MET}))
 write('bf16_common_budget_metrics.csv',common);write('bf16_common_budget_aggregate.csv',common_agg)
 direction=all(x[m+'_improvement']>0 for x in paired for m in CORE);responsive=all(x['nonconstant_components']==6 for x in gate_seeds)
 method=args.final_method
 if method=='dynspec':assert direction and responsive and done['complete'],'Dynamic requires all declared directional/response gates'
 if not done['complete']:method=None
 elif method is None:
  if not (direction and responsive and done['complete']):method='specres'
  elif all(x['scarce_mae_improvement']>=0 for x in paired):method='dynspec'
 # If every directional gate passes but scarce data lose, require an explicit, transparent tradeoff judgement.
 if not done['complete']:decision='未完成预注册50轮，本轮不作新的最终方法定型，继续保留原静态核心并如实记录部分轮次。'
 elif method is None:decision='四项方向与门控条件通过，但稀缺区存在权衡；需按配对表明确评议后定稿，当前不自动升级。'
 elif method=='dynspec':decision='按本轮三种子证据升级定型为FedST-DynSpecRes；稀缺区权衡及计算代价必须随结论披露，不称为所有群体全面改善。'
 else:decision='坚定保留静态FedST-SpecRes作为第三篇核心，DynSpecRes保留为分析消融；本轮不升级动态、不调新超参。'
 render(done,manifest,selected,aggregate,paired,trajectory,communication,gate_seeds,direction,responsive,method,decision,checkpoints,common_agg)

def render(done,manifest,selected,aggregate,paired,trajectory,communication,gates,direction,responsive,method,decision,checkpoints,common_agg):
 lines=['# FedST v4_full：三种子静态/动态配对定稿','',decision,'',f"新seed74/75×两臂均完成{done['rounds']}/50轮、每端每轮2个完整local epochs；训练（含逐轮断点）{done['training_seconds']:.2f}秒，FP32与状态门控诊断{done['fp32_and_gate_seconds']:.2f}秒，合计{done['total_seconds']:.2f}秒（新增授权≤1,000秒）。seed73只读引用v3自身静态/动态配对结果。TEST解码计数始终为0。",'保留v4原42轮全部记录，本轮从原初始化完整重跑。latest_training.pt逐轮原子保存32个最新模型、32个Adam、全局核心、DEV最优状态、历史与随机状态；已通过Adam恢复后下一步逐项一致与首轮完整落盘核验。进度与累计耗时保存在progress.json。','']
 if not done['complete']:
  lines+=['本次未完成50轮，预算保护已保存最新可恢复断点；不作为完整三seed定稿证据。','']
 for precision in ['BF16','FP32']:
  lines+=['## '+precision+'逐种子固定选中轮','','8端等权，原始流量单位；全部指标同一轮。FP32不重训、不重选轮。若训练预算不同，下表只能描述各自当前检查点，不能作为三seed定稿证据。','','|seed|方法|训练上限轮|选轮|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for x in selected:
   if x['precision']==precision:lines.append('|'+str(x['seed'])+'|'+x['arm']+'|'+str(x['training_rounds'])+'|'+str(x['round'])+'|'+'|'.join(f'{x[m]:.3f}' for m in MET)+'|')
  if not done['complete']:
   lines+=['','未完成统一50轮，不合并旧73的50轮与新74/75的部分轮次均值±std。FP32只有各自已保存选中模型，无法给出旧73同部分预算的FP32复评分。'];continue
  lines+=['','三seed均值±样本标准差（73/74/75，n=3）：','','|方法|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for x in aggregate:
   if x['precision']==precision:lines.append('|'+x['arm']+'|'+'|'.join(f"{x[m+'_mean']:.3f}±{x[m+'_sd']:.3f}" for m in MET)+'|')
 if not done['complete']:
  lines+=['','## 可比共同部分预算：BF16探索汇总','',f"三seed均截到前{done['rounds']}轮重新按DEV选轮；只利用已保存曲线，不重训。以下是部分预算的探索结果，不替代预注册50轮三seed判定。旧73该轮权重未保存，因此不能补出对应FP32表。",'','|方法|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for x in common_agg:lines.append('|'+x['arm']+'|'+'|'.join(f"{x[m+'_mean']:.3f}±{x[m+'_sd']:.3f}" for m in MET)+'|')
 lines+=['','## 逐种子配对差与稀缺区权衡','','下降为正：静态减动态。若旧73/新seed预算不同，仅供描述，不能用来定稿。稀区退步单独列绝对量/相对量及占富区增益比例，不隐藏在总体均值中；没有事后暗设容忍阈值。','','|精度|seed|总MAE下降|RMSE下降|H12下降|富区下降|稀区下降|稀区退步%|退步/富区增益|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in paired:
  ratio='NA' if x['scarce_harm_to_rich_gain'] is None else f"{x['scarce_harm_to_rich_gain']:.3f}"
  lines.append(f"|{x['precision']}|{x['seed']}|{x['mae_improvement']:+.4f}|{x['rmse_improvement']:+.4f}|{x['h12_improvement']:+.4f}|{x['rich_mae_improvement']:+.4f}|{x['scarce_mae_improvement']:+.4f}|{x['scarce_harm_percent']:.3f}|{ratio}|")
 lines+=['','## 共同预算最后10轮同轮胜率','',f"三个种子统一使用第{max(1,done['rounds']-9)}–{done['rounds']}轮；仅轨迹诊断，非10个独立重复。",'','|seed|总MAE|RMSE|H12|富区|稀区|平均总MAE下降|平均稀区下降|','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in trajectory:lines.append(f"|{x['seed']}|{x['mae_wins']}/{x['rounds']}|{x['rmse_wins']}/{x['rounds']}|{x['h12_wins']}/{x['rounds']}|{x['rich_mae_wins']}/{x['rounds']}|{x['scarce_mae_wins']}/{x['rounds']}|{x['mae_mean_improvement']:+.4f}|{x['scarce_mae_mean_improvement']:+.4f}|")
 lines+=['','## 高低流量状态门控','','与v3相同TRAIN历史流量q25/q75阈值；窗口内时间平均后按端汇总。范围是六个层×阶的跨端平均绝对高低差范围，完整逐阶结果在gate_components.csv；新seed逐端分布在各seed/gate_diagnostics.csv。1e-6仅用于数值上识别是否恒定，不代表“有意义”的效应阈值。','','|seed|精度|各阶绝对高低差范围|平均绝对差|窗口均g的std|窗口内时间std|非恒定阶数|','|---:|---|---:|---:|---:|---:|---:|']
 for x in gates:lines.append(f"|{x['seed']}|{x['precision']}|{x['min_component_abs_high_low']:.5f}–{x['max_component_abs_high_low']:.5f}|{x['mean_abs_high_low']:.5f}|{x['mean_window_gate_std']:.5f}|{x['mean_within_window_std']:.5f}|{x['nonconstant_components']}/6|")
 lines+=['',f"门控表来自各自已保存选中模型：seed73训练预算50轮，新seed74/75预算{done['rounds']}轮。门控存在状态响应不自动意味着预测质量提高；高低是观察到的历史流量组，不是以DEV未来标签定义高峰。窗口重叠，不把大量gate样本当独立p值。BF16实际门控与FP32分别列出。",'',
 '## 通信、私有成本和计算代价','','每轮上/下行为8端FP32共享参数合计，不含协议头；共享26,636、静态私有512、动态私有710。实际聚合仅用共享键，本地检查点保留完整状态。','','|seed|方法|每轮上行字节|每轮下行字节|总上行字节|训练及DEV计算秒|','|---:|---|---:|---:|---:|---:|']
 for x in communication:lines.append(f"|{x['seed']}|{x['arm']}|{x['up_per_round']}|{x['down_per_round']}|{x['total_up']}|{x['compute_seconds']:.2f}|")
 static_seconds=sum(x['compute_seconds'] for x in communication if x['arm']=='specres');dynamic_seconds=sum(x['compute_seconds'] for x in communication if x['arm']=='dynspec');overhead=100*(dynamic_seconds/static_seconds-1)
 lines+=['',f"三seed分臂训练及DEV实测计算合计：静态{static_seconds:.2f}秒，动态{dynamic_seconds:.2f}秒（+{overhead:.1f}%）。这是当前实现的观察成本，包含DEV评估；新增198个私有参数未增加通信，但不能称为计算免费。每端每轮上/下行各106,544字节，8端各852,352字节；50轮每臂每个方向42,617,600字节。断点文件为模拟环境本地磁盘资产，不计为联邦上传。"]
 direction_status=str(direction) if done['complete'] else '未评议（未满统一50轮）'
 lines+=['','## 定型与封存评估准备','',decision,f"四指标×三seed×BF16/FP32方向条件：{direction_status}；已保存模型门控非恒定诊断={responsive}。稀区判断必须同时看配对权衡，不用平均值抹平新seed反转。",'数据/划分/统计和seed73原始结果散列未改变。新seed不重分区，私有初始化沿v3内部startup seed7391不改；共享初始模型和训练洗牌按74/75变化，两臂逐端初值严格配对。BF16训练、L2、学习率、batch及local epochs均未调参。',
 '下一阶段先冻结本轮定型方法和训练/适配规则，再做PeMS03/07。必须区分“新城市重训复现”与“未见城市迁移”：后者的共享源模型、目标端零残差/可用TRAIN适配和归一化都应预注册，不把用新城市TRAIN重训后的结果称为零样本泛化。本轮未下载或训练新城市。',
 '已生成TEST_PREPARATION.json：仅列源文件/检查点SHA256、TEST起止、DEV选轮与禁止TEST访问标记。当前准备不解封、不解码；最终一次性评估需在方法及跨城协议冻结后执行。当前不将DEV并入训练、不按TEST择模。',
 '三个种子仍是同一时空数据划分；结论是方法开发定型，不等于统计显著、外部泛化或论文新颖性已证明。原始曲线、逐端指标、模型、两精度诊断和机器可读总结全部保留。']
 if method=='dynspec':
  pp=[x for x in paired if x['precision']=='FP32'];gain={m:float(np.mean([x[m+'_improvement'] for x in pp])) for m in MET};harm=-gain['scarce_mae'];pct=[x['scarce_harm_percent'] for x in pp]
  lines+=['','## 最终权衡评议（不调参、不重选轮）','',f"正式升级FedST-DynSpecRes，依据用户预先允许的“轻微稀缺区权衡”分支：三seed主指标与两精度方向全部通过，六个层×阶门控均有清晰状态响应。FP32平均总MAE改善{gain['mae']:.4f}，RMSE改善{gain['rmse']:.4f}，H12改善{gain['h12']:.4f}，富区MAE改善{gain['rich_mae']:.4f}；稀缺区MAE平均增加{harm:.4f}（逐seed相对退步{min(pct):.3f}%–{max(pct):.3f}%），约占平均富区收益的{100*harm/gain['rich_mae']:.1f}%、总MAE收益的{100*harm/gain['mae']:.1f}%。",'稀缺区代价在三个种子的选中模型中均存在，且末10轮多数轮也存在，属于持续但幅度较小的权衡；不能宣称稀缺区改善或各群体全面占优。该代价未抵消任何种子的总体收益，故不触发保留静态的分叉。没有临时添加数值容忍阈值或统计显著性主张；这是按公开配对效应量作出的开发选择。静态SpecRes仍作为核心强消融与低计算成本备选保留。',f"新授权完整重跑用时{done['total_seconds']:.2f}秒；原v4的821.58秒失败尝试单独保留，两次合计约{done['total_seconds']+821.5770745230839:.2f}秒，不把原尝试隐藏为本次预算内已完成。"]
 (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 summary=dict(final_method=('FedST-SpecRes' if method=='specres' else 'FedST-DynSpecRes' if method=='dynspec' else None) if done['complete'] else None,previous_core_method='FedST-SpecRes',decision=decision,primary_direction_gate=bool(direction) if done['complete'] else None,gate_response_nonconstant=bool(responsive),complete=done['complete'],rounds=done['rounds'],total_seconds=done['total_seconds'],test_values_decoded=0,source_hashes_unchanged=True,latest_checkpoint_verified=True,observed_dynamic_compute_overhead_percent=overhead)
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 data=[];audit=json.loads((V1/'data_audit.json').read_text())
 for city,base,meta in [('PEMS04',V1/'data/PEMS04',V1/'download.json'),('PEMS08',V0/'data',V0/'download.json')]:
  source=json.loads(meta.read_text(encoding='utf-8-sig'));a=next(x for x in audit['cities'] if x['city']==city);files=[]
  for item in source['files']:
   path=base/item['name'];h=hashlib.sha256(path.read_bytes()).hexdigest();assert h==item['sha256'];files.append(dict(path=str(path.relative_to(ROOT)),sha256=h))
  data.append(dict(city=city,test_start=a['test_start'],test_end=a['test_end'],files=files))
 chosen=[checkpoints[seed,arm] for seed in [73,74,75] for arm in ([method] if method else ARMS)]
 stats_path=V1/'client_stats.csv'
 preparation=dict(status='sealed' if done['complete'] else 'draft_sealed_incomplete_training',test_access_enabled=False,test_values_decoded=0,final_method=summary['final_method'],eligible_for_final_evaluation=bool(done['complete'] and method),history_steps=12,horizon_steps=12,channel=0,test_window_rule='All 24 steps must lie within sealed TEST, matching DEV window convention',checkpoint_selection='DEV only; seed73 from v3 paired run, seed74/75 from v4_full fresh paired run; no cross-version checkpoint picking',retrain_before_test=False,normalization=dict(path=str(stats_path.relative_to(ROOT)),sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),fit_scope='each client available TRAIN only'),metrics=['eight-client-equal MAE/RMSE','H3/H6/H12 MAE','rich/scarce MAE','city MAE'],datasets=data,checkpoints=chosen,method_source_sha256=manifest['source_sha256'],next_cities=['PeMS03','PeMS07'],next_cities_downloaded=False)
 (HERE/'TEST_PREPARATION.json').write_text(json.dumps(preparation,indent=2));print(json.dumps(dict(summary=summary,selected=selected,aggregate=aggregate,paired=paired,gates=gates,trajectory=trajectory),ensure_ascii=False))
if __name__=='__main__':main()
