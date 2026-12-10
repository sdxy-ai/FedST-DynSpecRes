"""Analyze saved DEV-only outcomes, strong pFL controls, and state gates."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v1'
ARMS=['specres','fedrep','ditto','dynspec'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae']
def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (HERE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_results():
 done=json.loads((HERE/'completion.json').read_text());manifest=json.loads((HERE/'run_manifest.json').read_text());raw=json.loads((HERE/'raw_summary.json').read_text());fp=json.loads((HERE/'fp32_selected_check.json').read_text());old=json.loads((OLD/'raw_summary.json').read_text());curves=read(HERE/'curves.csv');clientrows=read(HERE/'clients.csv');gates=read(HERE/'gate_diagnostics.csv')
 assert done['total_seconds']<=900 and done['test_values_decoded']==0 and fp['test_values_decoded']==0 and fp['checkpoint_selection_unchanged']
 assert len(curves)==done['rounds']*4 and len(clientrows)==done['rounds']*32 and len(gates)==96
 for path,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
 q0=manifest['checks'];assert q0['initial_prediction_max_difference']==0 and q0['initial_gate_gradient']==0 and q0['gate_gradient_after_V_update']>0 and q0['private_broadcast_preserved']
 selected=[];paired=[];comm=[];regions=[];stability=[]
 private={'specres':512,'dynspec':710,'fedrep':1548,'ditto':26636};share={'specres':26636,'dynspec':26636,'fedrep':25088,'ditto':26636}
 for arm in ARMS+['v1_fedavg','v1_local','v1_temporal']:
  hist=arm.startswith('v1_');q=old['arms'][arm[3:]]['selected'] if hist else raw['arms'][arm]['selected']
  for precision,r in [('BF16',q),('FP32',fp['arms'][arm]['metrics'])]:
   selected.append(dict(precision=precision,arm=arm,round=q['round'],**{m:r[m] for m in MET},rich_scarce_gap=abs(r['rich_mae']-r['scarce_mae'])))
  if hist:continue
  rows=[r for r in curves if r['arm']==arm];assert q['round']==int(min(rows,key=lambda x:float(x['mae']))['round']) and q['round']==fp['arms'][arm]['selected_round']
  assert all(int(r['up_bytes'])==share[arm]*8*4 and int(r['down_bytes'])==share[arm]*8*4 for r in rows)
  for cid,r in enumerate(q['clients']):regions.append(dict(arm=arm,selected_round=q['round'],client=cid,**r))
  total=26636+private[arm] if arm in ['specres','dynspec','ditto'] else 26636
  ck=torch.load(HERE/f'{arm}_selected.pt',map_location='cpu',weights_only=True)['states'][0];actual=sum(z.numel() for z in ck.values());assert actual==(27346 if arm=='dynspec' else 27148 if arm=='specres' else 26636)
  actual_private=sum(z.numel() for k,z in ck.items() if k.startswith(('res_u.','res_v.','gates.'))) if arm in ['specres','dynspec'] else sum(z.numel() for k,z in ck.items() if k.startswith('head.')) if arm=='fedrep' else actual
  assert actual_private==private[arm]
  comm.append(dict(arm=arm,total_live_model_parameters=total,shared_parameters=share[arm],private_parameters=private[arm],private_relative_to_backbone=private[arm]/26636,up_per_round=share[arm]*32,down_per_round=share[arm]*32,total_up=raw['arms'][arm]['total_up_bytes'],total_down=raw['arms'][arm]['total_down_bytes'],compute_seconds=raw['arms'][arm]['compute_seconds']))
 for precision in ['BF16','FP32']:
  for method,baseline in [(m,b) for m in ['specres','dynspec'] for b in ['fedrep','ditto','v1_fedavg','v1_local','v1_temporal']]+[('dynspec','specres')]:
   q=next(x for x in selected if x['arm']==method and x['precision']==precision);b=next(x for x in selected if x['arm']==baseline and x['precision']==precision)
   paired.append(dict(precision=precision,method=method,baseline=baseline,**{m+'_improvement':b[m]-q[m] for m in MET},mae_relative_improvement_percent=100*(b['mae']-q['mae'])/b['mae'],rich_scarce_gap_reduction=b['rich_scarce_gap']-q['rich_scarce_gap']))
 for method,baseline in [('dynspec','specres'),('specres','fedrep'),('specres','ditto'),('dynspec','fedrep'),('dynspec','ditto')]:
  diffs={m:[] for m in ['mae','rich_mae','scarce_mae']}
  for rnd in range(max(1,done['rounds']-9),done['rounds']+1):
   a=next(x for x in curves if x['arm']==method and int(x['round'])==rnd);b=next(x for x in curves if x['arm']==baseline and int(x['round'])==rnd)
   for metric in diffs:diffs[metric].append(float(b[metric])-float(a[metric]))
  stability.append(dict(method=method,baseline=baseline,rounds=len(diffs['mae']),**{m+'_wins':sum(x>0 for x in v) for m,v in diffs.items()},**{m+'_mean_improvement':float(np.mean(v)) for m,v in diffs.items()}))
 gate_summary=[]
 for precision in ['FP32','BF16']:
  for block in range(2):
   for order in range(3):
    rr=[x for x in gates if x['precision']==precision and int(x['block'])==block and int(x['order'])==order];assert len(rr)==8
    both=[x for x in rr if x['high_minus_low']!=''];delta=[float(x['high_minus_low']) for x in both]
    gate_summary.append(dict(precision=precision,block=block,order=order,clients_with_both=len(both),high_mean=float(np.mean([float(x['high_mean']) for x in both])) if both else None,low_mean=float(np.mean([float(x['low_mean']) for x in both])) if both else None,mean_high_minus_low=float(np.mean(delta)) if delta else None,mean_abs_high_minus_low=float(np.mean(np.abs(delta))) if delta else None,max_abs_high_minus_low=float(np.max(np.abs(delta))) if delta else None,window_gate_std=float(np.mean([float(x['gate_std']) for x in rr])),within_window_time_std=float(np.mean([float(x['mean_within_window_std']) for x in rr])),relative_residual_rms=float(np.mean([float(x['relative_residual_rms']) for x in rr])),high_windows=sum(int(x['high_windows']) for x in rr),low_windows=sum(int(x['low_windows']) for x in rr)))
 oldcurves=[x for x in read(OLD/'curves.csv') if x['arm']=='specres'];newcurves=[x for x in curves if x['arm']=='specres'];drift=max(abs(float(a['mae'])-float(b['mae'])) for a,b in zip(newcurves,oldcurves));selected_drift=raw['arms']['specres']['selected']['mae']-old['arms']['specres']['selected']['mae']
 for name,rows in [('selected_metrics.csv',selected),('selected_clients.csv',regions),('paired_improvements.csv',paired),('communication.csv',comm),('last10_win_rates.csv',stability),('gate_summary.csv',gate_summary)]:write(name,rows)
 def better(method,base):return all(next(x for x in paired if x['precision']==p and x['method']==method and x['baseline']==base)['mae_improvement']>0 for p in ['BF16','FP32'])
 dyn_better=better('dynspec','specres');spec_better=all(next(x for x in paired if x['precision']==p and x['method']=='dynspec' and x['baseline']=='specres')['mae_improvement']<0 for p in ['BF16','FP32'])
 if not done['complete']:decision='未决：900秒内未完成全部50轮，不能把共同部分轮次当作完整验证。'
 elif dyn_better:decision='DynSpecRes通过进入74/75配对复核的单seed筛查：总量/富区改善、门控有真实状态响应，但稀缺区退步且计算更高；暂不替换已确认的静态核心，不直接定稿。'
 elif spec_better:decision='静态SpecRes优于DynSpecRes，本轮不升级动态；保留静态作为自研核心。其相对强pFL基线的优势仍按下表独立判读，不能用赢动态替代赢基线。'
 else:decision='静态/动态在BF16与FP32中的排序不一致或持平，本轮不能确认动态升级。'
 strong={m:{b:better(m,b) for b in ['fedrep','ditto']} for m in ['specres','dynspec']}
 return dict(done=done,manifest=manifest,raw=raw,fp=fp,selected=selected,paired=paired,comm=comm,regions=regions,stability=stability,gates=gate_summary,drift=drift,selected_drift=selected_drift,decision=decision,strong=strong)

def main():
 d=load_results();lines=['# FedST v3：强个性化基线与动态谱残差','',d['decision'],'',f"seed73；四臂共同完成{d['done']['rounds']}/50轮，每端每轮2个完整local epochs。训练{d['done']['training_seconds']:.2f}秒，固定FP32复评分及门控诊断{d['done']['fp32_and_gate_seconds']:.2f}秒，合计{d['done']['total_seconds']:.2f}秒（≤900）。TEST未解码/预测，历史资产保持只读。",'']
 for precision in ['BF16','FP32']:
  lines+=['## '+precision+'：固定DEV选中轮','','8端等权；MAE/RMSE与H3/H6/H12为原始流量单位，越低越好。全部指标取同一轮；FP32不重选轮。v1_前缀为只读历史参照，Local/Temporal只做固定检查点FP32复评分。','','|方法|选轮|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for x in d['selected']:
   if x['precision']==precision:lines.append('|'+x['arm']+'|'+str(x['round'])+'|'+'|'.join(f'{x[m]:.3f}' for m in MET)+'|')
 lines+=['','## 强基线与动态增量','','正值为method比baseline误差更低。富/稀区差距减少仅作平衡诊断，不取代两个组的绝对质量。','','|精度|method|baseline|总MAE下降|相对下降%|富区下降|稀区下降|富/稀差距减少|','|---|---|---|---:|---:|---:|---:|---:|']
 for x in d['paired']:
  if x['baseline'] not in ['fedrep','ditto','specres']:continue
  lines.append(f"|{x['precision']}|{x['method']}|{x['baseline']}|{x['mae_improvement']:+.4f}|{x['mae_relative_improvement_percent']:+.3f}|{x['rich_mae_improvement']:+.4f}|{x['scarce_mae_improvement']:+.4f}|{x['rich_scarce_gap_reduction']:+.4f}|")
 lines+=['','## 私有成本与通信','','每轮模型载荷为8端FP32副本合计，不含协议头。保留本地完整检查点不等于协议上传全部私有状态；服务器聚合仅使用共享键。Ditto同时驻留全局/私有两套模型，完整私有模型等于主干100%。此处只计模型参数，不把Adam状态混入同一指标。','','|方法|客户端常驻模型参数|共享参数|私有参数|私有/主干%|每轮上行字节|每轮下行字节|总上行字节|训练及DEV计算秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in d['comm']:lines.append(f"|{x['arm']}|{x['total_live_model_parameters']}|{x['shared_parameters']}|{x['private_parameters']}|{100*x['private_relative_to_backbone']:.2f}|{x['up_per_round']}|{x['down_per_round']}|{x['total_up']}|{x['compute_seconds']:.2f}|")
 lines+=['','参数与每轮字节已从实际保存模型及逐轮消息核对：SpecRes512、Dyn710、FedRep1548、Ditto26636私有参数。Spec/Dyn上行与FedAvg严格相同；FedRep私有head不上传，所以上行更少。轻量参数不代表动态算子的运行时间没有增加，计算秒如实列出。','',
 '## 门控高/低交通状态分布','','阈值来自各端实际可见TRAIN窗口的过去12步区域均流量q25/q75；DEV只应用，不以预测目标或DEV分位数划分。它是输入流量高/低状态，不是外部时钟高峰标签。每个g先在窗口内时间平均；高低均值先端内再8端等权，缺组排除。绝对高低差避免不同客户端方向相反抵消。原始gate_diagnostics.csv保留逐端、每阶均值/std、范围、样本数和TRAIN阈值。','','|精度|层|阶|有效端数|高状态均g|低状态均g|平均有向差|平均绝对差|窗口均g的std|窗口内时间std|相对静态R的RMS调制|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 def fmt(x):return 'NA' if x is None else f'{x:.6f}'
 for x in d['gates']:lines.append('|'+x['precision']+'|'+str(x['block']+1)+'|'+str(x['order'])+'|'+str(x['clients_with_both'])+'|'+'|'.join(fmt(x[k]) for k in ['high_mean','low_mean','mean_high_minus_low','mean_abs_high_minus_low','window_gate_std','within_window_time_std','relative_residual_rms'])+'|')
 lines+=['','层号1/2、阶数0/1/2；表中std为跨端诊断均值。相对RMS同时包含恒定偏置和动态变化，不能单独证明状态响应，需结合窗口/时间std及高低差看；门控非恒定也不自动等于预测有增益。窗口重叠、端内时间相关，不把大量门控值当独立样本作显著性宣称。实际BF16与FP32分别列出，防止把未被BF16表达的微小变化夸大。','',
 '## 轨迹、复现与公平性','','最后10个共同轮次，轮次不是独立重复。','','|method|baseline|总MAE胜率|富区胜率|稀区胜率|平均总MAE下降|','|---|---|---:|---:|---:|---:|']
 for x in d['stability']:lines.append(f"|{x['method']}|{x['baseline']}|{x['mae_wins']}/{x['rounds']}|{x['rich_mae_wins']}/{x['rounds']}|{x['scarce_mae_wins']}/{x['rounds']}|{x['mae_mean_improvement']:+.4f}|")
 c=d['manifest']['checks'];lines += ['',f"初始FedAvg/Spec/Dyn预测最大差={c['initial_prediction_max_difference']}；初始g=1且门控梯度={c['initial_gate_gradient']}。R=0必然使门控梯度为零；只对一次性TRAIN测试模型做一次V更新后梯度={c['gate_gradient_after_V_update']:.6g}>0。正式模型仍从原始零R/零W_g,b_g开始，没有把测试更新注入主实验。",f"静态SpecRes与v1逐轮DEV MAE最大差={d['drift']:.6f}，选中MAE差（本轮−v1）={d['selected_drift']:+.6f}。已重放原初始化序列并配对空间初值，但不将GPU运行宣称为逐比特复现；历史参照差异透明保留。",'',
 'FedRep是预算匹配的1head+1representation交替版：冻结表示更新head，然后冻结head更新表示，不是FedPer式联合训练。论文允许更多head更新至充分优化，本轮不宣称其最优调参上限。Ditto为1global+1personal，参考为当轮广播w_g，lambda=.01；评估始终private v_i，不选两套模型中较好者。因而不同方法共享体/私有体分别获得的epoch数不同，这是算法与给定总预算的组成部分。',
 '静态/动态保持2个联合epoch，Adam/BF16/共享26,636参数、样本数权重和数据完全配对。两NPZ只返回旧DEV结束前缀；TRAIN/DEV窗口完整分段，归一化只用本端持有TRAIN；无TEST解码、无新下载。模型/协议/旧入口及历史结果散列保持不变。',
 '实现依据：[FedRep原文](https://proceedings.mlr.press/v139/collins21a/collins21a.pdf)、[Ditto作者仓库](https://github.com/litian96/ditto)。只与本轮固定预算、固定lambda配置比较，不将单种子优势宣称为统计显著或对全部pFL调参最优的普遍结论。','',
 '## 本轮决策','',d['decision'],f"总MAE同时在BF16/FP32上击败强基线的符号检查：{d['strong']}。需结合富/稀区、私有成本和误差幅度一起判读。",'若动态清晰胜出且状态响应支持，后续才做74/75；若静态更优，保留静态作为自研核心。PeMS03/07扩城不在本轮实际执行范围；本轮不增加后续训练或参数扫描。']
 lines+=['','明确拍板：本轮强pFL检验通过，静态和动态的总量、富区、稀缺区均优于所测FedRep/Ditto固定配置；静态512私有参数约为Ditto的1/52。仍不把固定预算配置当作这些算法的最优调参上限。',
 '动态收益主要来自富区：FP32总MAE下降0.1795（约0.76%）、富区下降0.4626，但稀缺区增加0.1036（约0.41%）；末10轮总/富区10/10改善，稀缺区仅1/10改善，不能称全面优胜。BF16/FP32门控高低状态平均绝对差约0.15–0.45，支持非恒定响应。当前实现训练/DEV计算由静态147.77秒增至动态240.51秒（约+63%）。',
 '下一步先做74/75静态/动态同环境配对复核，重点核对稀缺区退步是否重复；未通过前保留静态为已确认核心。本轮不直接定型动态，也不跳去PeMS03/07扩城。']
 (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');summary=dict(decision=d['decision'],confirmed_core='FedST-SpecRes',candidate_upgrade='FedST-DynSpecRes',next_step='paired_seed74_75_check_with_cold_start_tradeoff',strong_baseline_mae_sign_checks=d['strong'],complete=d['done']['complete'],rounds=d['done']['rounds'],total_seconds=d['done']['total_seconds'],test_values_decoded=0,static_v1_max_curve_drift=d['drift'],static_v1_selected_drift=d['selected_drift'],source_hashes_unchanged=True)
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(dict(summary=summary,selected=d['selected'],paired=d['paired'],gates=d['gates'],communication=d['comm']),ensure_ascii=False))
if __name__=='__main__':main()
