"""Merge fixed-split DEV evidence; DualRes has two seeds, never three."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v1'
ARMS=['fedavg','specres','dualres'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae']
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (HERE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ms(x):return f'{np.mean(x):.3f}±{np.std(x,ddof=1):.3f}'
def main():
 complete=json.loads((HERE/'completion.json').read_text());manifest=json.loads((HERE/'run_manifest.json').read_text());assert complete['total_seconds']<=900 and complete['test_values_decoded']==0
 for path,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
 selected=[];fp32=[];curves={};communication=[];checks=[]
 for seed in [73,74,75]:
  base=OLD if seed==73 else HERE/f'seed{seed}';s=json.loads((base/'raw_summary.json').read_text());f=json.loads((base/'fp32_selected_check.json').read_text());assert f['test_values_decoded']==0 and f['checkpoint_selection_unchanged']
  rows=read(base/'curves.csv');curves[seed]=rows;arms=ARMS[:2] if seed==73 else ARMS
  if seed!=73:
   assert len(rows)==complete['rounds']*3 and len(read(base/'clients.csv'))==complete['rounds']*24
   c=manifest['checks'][str(seed)];assert c['initial_prediction_max_difference']==0 and c['space_initial_values_paired'] and c['modulation_gradient']>0 and len(set(c['up_bytes_per_round'].values()))==1
   checks.append(dict(seed=seed,complete=s['complete'],rounds=s['rounds'],test_values_decoded=s['test_values_decoded']))
  for arm in arms:
   a=s['arms'][arm];q=a['selected'];rr=[r for r in rows if r['arm']==arm];best=min(rr,key=lambda r:float(r['mae']));assert int(best['round'])==q['round'] and q['round']==f['arms'][arm]['selected_round']
   selected.append(dict(seed=seed,arm=arm,round=q['round'],**{m:q[m] for m in MET}));fp32.append(dict(seed=seed,arm=arm,round=q['round'],**{m:f['arms'][arm]['metrics'][m] for m in MET}))
   if seed!=73:
    up=int(rr[0]['up_bytes']);down=int(rr[0]['down_bytes']);assert all(int(r['up_bytes'])==up and int(r['down_bytes'])==down for r in rr) and up==852352 and down==up
    communication.append(dict(seed=seed,arm=arm,parameters=c['parameters'][arm],private_parameters=c['parameters'][arm]-26636,shared_parameters=26636,up_per_round=up,down_per_round=down,total_up=a['total_up_bytes'],total_down=a['total_down_bytes']))
 aggregates=[];paired=[];trajectory=[]
 for precision,data in [('BF16-selected',selected),('FP32-fixed',fp32)]:
  for cohort,seeds,arms in [('three_seed',[73,74,75],ARMS[:2]),('matched_new',[74,75],ARMS)]:
   for arm in arms:
    rr=[x for x in data if x['seed'] in seeds and x['arm']==arm];assert len(rr)==len(seeds)
    aggregates.append(dict(precision=precision,cohort=cohort,arm=arm,n=len(rr),**{m+'_mean':float(np.mean([x[m] for x in rr])) for m in MET},**{m+'_sd':float(np.std([x[m] for x in rr],ddof=1)) for m in MET}))
  for seed in [73,74,75]:
   for method,base in [('specres','fedavg')]+([] if seed==73 else [('dualres','fedavg'),('dualres','specres')]):
    q=next(x for x in data if x['seed']==seed and x['arm']==method);b=next(x for x in data if x['seed']==seed and x['arm']==base)
    paired.append(dict(precision=precision,seed=seed,method=method,baseline=base,**{m+'_improvement':b[m]-q[m] for m in MET},mae_relative_improvement_percent=100*(b['mae']-q['mae'])/b['mae']))
 for seed,rows in curves.items():
  for method,base in [('specres','fedavg')]+([] if seed==73 else [('dualres','fedavg'),('dualres','specres')]):
   last=max(int(r['round']) for r in rows);all_diffs={m:[] for m in ['mae','rich_mae','scarce_mae']}
   for rnd in range(max(1,last-9),last+1):
    q=next(r for r in rows if r['arm']==method and int(r['round'])==rnd);b=next(r for r in rows if r['arm']==base and int(r['round'])==rnd)
    for metric in all_diffs:all_diffs[metric].append(float(b[metric])-float(q[metric]))
   trajectory.append(dict(seed=seed,method=method,baseline=base,rounds=len(all_diffs['mae']),**{m+'_win_rounds':sum(x>0 for x in values) for m,values in all_diffs.items()},**{m+'_mean_improvement':float(np.mean(values)) for m,values in all_diffs.items()}))
 for name,rows in [('selected_metrics.csv',selected),('fp32_metrics.csv',fp32),('aggregate_metrics.csv',aggregates),('paired_improvements.csv',paired),('last10_win_rates.csv',trajectory),('communication.csv',communication)]:write(name,rows)
 spec_pass=all(x[m+'_improvement']>0 for x in paired if x['method']=='specres' and x['baseline']=='fedavg' for m in ['mae','scarce_mae'])
 dual_upgrade=all(x[m+'_improvement']>0 for x in paired if x['method']=='dualres' and x['baseline']=='specres' for m in ['mae','rich_mae'])
 dual_vs_fed=all(x[m+'_improvement']>0 for x in paired if x['method']=='dualres' and x['baseline']=='fedavg' for m in ['mae','scarce_mae'])
 if not complete['complete']:decision='未决：未完成全部50轮，不作最终锁定判断。'
 elif spec_pass and dual_upgrade and dual_vs_fed:decision='达到本轮开发锁定条件：SpecRes三seed总量/稀缺区均改善，DualRes两新seed进一步改善总量/富区且FP32一致；建议以DualRes为核心方向定型。DualRes seed73尚未运行，不能称为DualRes三seed证据。'
 elif spec_pass:decision='达到SpecRes三seed开发锁定条件，保留SpecRes为第三篇核心；DualRes未满足两新seed进一步稳定改善的升级条件，不替换核心方法。'
 else:decision='未达到最终锁定标准：SpecRes三seed一致改善未成立；分别审视DualRes两新seed结果，不把两seed收益写成三seed稳定证据。'
 lines=['# FedST Traffic v2：三种子复核与双残差验证','',decision,'',f"新seed74/75×三臂，各共同完成{complete['rounds']}/50轮，每端每轮2完整local epochs；训练{complete['training_seconds']:.2f}秒、FP32复评分{complete['fp32_seconds']:.2f}秒，总计{complete['total_seconds']:.2f}秒（≤900）。seed73只读引用v1，TEST解码计数始终0。",'',
 '## 逐种子DEV主结果','','主选8端等权DEV MAE最低、平局最早；全部指标同轮。BF16用于训练与主评价，FP32表固定原选轮复评分，不重选轮；越低越好。','']
 for precision,data in [('BF16-selected',selected),('FP32-fixed',fp32)]:
  lines += ['### '+precision,'','|seed|方法|选轮|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for x in data:lines.append('|'+str(x['seed'])+'|'+x['arm']+'|'+str(x['round'])+'|'+'|'.join(f'{x[m]:.3f}' for m in MET)+'|')
 lines+=['','## 跨种子均值±样本标准差','','三seed表只包含FedAvg/SpecRes；DualRes没有seed73，不能填充或用SpecRes73替代。新两seed同队列表才适合直接比较Dual与Spec。','']
 for precision in ['BF16-selected','FP32-fixed']:
  for cohort,title in [('three_seed','73/74/75，n=3'),('matched_new','74/75配对，n=2')]:
   lines+=['### '+precision+'：'+title,'','|方法|MAE|RMSE|H3|H6|H12|富区MAE|稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
   for x in aggregates:
    if x['precision']==precision and x['cohort']==cohort:lines.append('|'+x['arm']+'|'+'|'.join(f"{x[m+'_mean']:.3f}±{x[m+'_sd']:.3f}" for m in MET)+'|')
 lines+=['','## 配对改善','','正值为method优于baseline，列出每seed方向，不能仅靠独立均值±std判断配对增益。','','|精度|seed|method|baseline|总MAE下降|总MAE相对下降%|富区下降|稀缺区下降|','|---|---:|---|---|---:|---:|---:|---:|']
 for x in paired:lines.append(f"|{x['precision']}|{x['seed']}|{x['method']}|{x['baseline']}|{x['mae_improvement']:+.4f}|{x['mae_relative_improvement_percent']:+.3f}|{x['rich_mae_improvement']:+.4f}|{x['scarce_mae_improvement']:+.4f}|")
 lines+=['','## 末10轮同轮胜率','','轮次相关，仅作轨迹诊断，不当作10个独立重复；真正重复单位是seed。','','|seed|method|baseline|总MAE胜率|富区胜率|稀缺区胜率|平均总MAE下降|','|---:|---|---|---:|---:|---:|---:|']
 for x in trajectory:lines.append(f"|{x['seed']}|{x['method']}|{x['baseline']}|{x['mae_win_rounds']}/{x['rounds']}|{x['rich_mae_win_rounds']}/{x['rounds']}|{x['scarce_mae_win_rounds']}/{x['rounds']}|{x['mae_mean_improvement']:+.4f}|")
 lines+=['','## 通信与有效性核对','','每轮上/下行为8端FP32共享参数合计，不含协议头；本地检查点含完整逐端状态，服务器聚合输入按共享键过滤。私有参数仅在本端保持，不计入上传。','','|seed|方法|总参数|私有参数|共享参数|每轮上行字节|每轮下行字节|总上行字节|','|---:|---|---:|---:|---:|---:|---:|---:|']
 for x in communication:lines.append(f"|{x['seed']}|{x['arm']}|{x['parameters']}|{x['private_parameters']}|{x['shared_parameters']}|{x['up_per_round']}|{x['down_per_round']}|{x['total_up']}|")
 lines+=['','两新seed均通过：初始三臂逐项预测相同、Spec/Dual空间初值相同、Dual额外128参数与梯度非零、私有广播不变、每轮共享字节完全一致。Dual调制只加在两个ST块末端；主干26,636、Spec私有512、Dual私有640。数据窗口/归一化/分区完全复用v1，新seed只改初始化与训练随机流。',
 'SpecRes空间R=UV与v1相同，U小随机、V零；Dual的gamma/beta零。联合空间和时间L2系数均.001/2，Adam/学习率/2epoch/1024batch/BF16均未改变。源代码、v1分区、归一化统计、seed73原始曲线/复评分散列检查通过，TEST字节前缀隔离不变；未下载新数据。','',
 '## 最终开发判断','',decision,
 '这里的锁定是研究方向与方法原型的开发决策，不等于已证明统计显著、外部泛化或论文新颖性。三个seed仍是同一数据/空间划分，所有选择仅用DEV；末10轮不能替代独立seed。不要将DualRes两seed均值与SpecRes三seed均值直接作公平优胜判断。',
 '本轮未运行Local seed74/75，因此“富区改善”直接比较的是SpecRes/FedAvg；不能据此宣称已缩小相对同seed Local的差距。v1仅有Local seed73，不作跨seed替代。']
 (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 core=('FedST-DualRes' if dual_upgrade and dual_vs_fed else 'FedST-SpecRes') if spec_pass and complete['complete'] else None
 summary=dict(decision=decision,research_direction_status='locked_for_development' if core else 'not_locked',core_method=core,specres_three_seed_gate=bool(spec_pass),dual_two_seed_upgrade_gate=bool(dual_upgrade),dual_two_seed_vs_fedavg_gate=bool(dual_vs_fed),complete=complete['complete'],rounds=complete['rounds'],total_seconds=complete['total_seconds'],test_values_decoded=0,source_hashes_unchanged=True,dual_seed73_available=False)
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(dict(summary=summary,selected=selected,fp32=fp32,paired=paired,aggregates=aggregates,trajectory=trajectory),ensure_ascii=False))
if __name__=='__main__':main()
