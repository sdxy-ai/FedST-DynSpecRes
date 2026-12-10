import math,csv,statistics
import run
P=run.HERE;MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae']
NAMES={'persistence':'Persistence','temporal':'Temporal-Only','local':'Local','fedprox':'FedProx','fedrep':'FedRep','ditto':'Ditto','fedavg':'FedAvg','specres':'SpecRes','dynspec':'DynSpecRes','fedala':'FedALA','fedbn':'FedBN (=FedAvg)','fedamp':'FedAMP','city':'City-Cluster'}
def fmt(x,d=4):return f'{float(x):.{d}f}'
def p_fmt(x):return '<1e-300' if float(x)==0 else f'{float(x):.3g}'
def main():
 status=run.read(P/'completion.json');proof=run.read(P/'provenance.json');run.verify(proof)
 if not status['complete']:
  arms={a:run.read(P/a/'summary.json')['selected_round'] if (P/a/'summary.json').exists() else 'incomplete' for a in run.ARMS}
  (P/'RESULTS.md').write_text('# v7 基线/统计补强\n\nHOLD：执行未完整完成。已完成臂/选中轮：'+str(arms)+'。不将部分轮数与完整50轮作正式对比。\n\n用时[[TOTAL_RUNTIME]]秒。TEST解码量：'+str(status['test_values_decoded'])+'。\n',encoding='utf-8');return
 new=run.read(P/'new_checkpoints.json')['records'];scores={r['checkpoint']:r for r in run.read(P/'test_metrics.json')};table=[]
 oldcost={folder:run.read(run.BASE/folder/'raw_summary.json')['arms'] for folder in ['fedst_traffic_v1','fedst_traffic_v3']}
 for r in run.rows(run.FINAL/'table2.csv'):
  id=r['checkpoint'];arm=r['arm'];metrics=scores[id]['metrics'];folder='fedst_traffic_v3' if arm in ['specres','dynspec','ditto','fedrep'] else 'fedst_traffic_v1';seconds=0 if arm=='persistence' else oldcost[folder][arm]['compute_seconds']
  table.append(dict(checkpoint=id,method=NAMES[arm],selected_round=scores[id]['selected_round'],**{m:metrics[m] for m in MET},private_parameters=int(r['private_parameters']),up_bytes_per_round=int(r['up_bytes_per_round']),train_dev_seconds=seconds,timing_source='historical frozen single-GPU run'))
 for r in new:
  metrics=scores[r['id']]['metrics'];table.append(dict(checkpoint=r['id'],method=NAMES[r['arm']],selected_round=r['selected_round'],**{m:metrics[m] for m in MET},private_parameters=r['private_parameters'],up_bytes_per_round=r['up_bytes_per_round'],train_dev_seconds=r['train_dev_seconds'],timing_source='new serial run; includes server step and ALA extra epoch'))
 assert len(table)==13;run.write('expanded_test_table.csv',table)
 stats=run.rows(P/'statistics.csv');assert len(stats)==396;wins=[]
 for r in table[-4:]:
  for arm in ['specres','dynspec']:
   target=next(z for z in table if z['checkpoint']=='v3_'+arm+'_73')
   for metric,group in [('mae','All'),('rich_mae','Rich'),('scarce_mae','Scarce')]:
    if r[metric]<target[metric]:
     s=next(s for s in stats if s['scenario']=='baseline_seed73' and s['method']==target['checkpoint'] and s['baseline']==r['checkpoint'] and s['group']==group and s['outcome']=='Mean12')
     wins.append(dict(baseline=r['method'],baseline_checkpoint=r['checkpoint'],target=target['method'],group=group,baseline_mae=r[metric],target_mae=target[metric],baseline_improvement=target[metric]-r[metric],ci95_low_for_target=float(s['ci95_low']),ci95_high_for_target=float(s['ci95_high']),p_raw=float(s['p_two_sided']),p_holm=float(s['p_holm_global']),supports_baseline_improvement=s['supports_baseline_improvement']))
 with (P/'new_baseline_wins.csv').open('w',newline='') as f:
  fields=['baseline','baseline_checkpoint','target','group','baseline_mae','target_mae','baseline_improvement','ci95_low_for_target','ci95_high_for_target','p_raw','p_holm','supports_baseline_improvement'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(wins)
 statistic=run.read(P/'statistics_summary.json');replay=run.rows(P/'historical_test_replay.csv');assert len(replay)==24 and all(r['passed']=='True' for r in replay)
 lines=['# v7：现代基线与配对时序统计补强','',f"4个新臂全部50轮；冻结后完成28个检查点及两城市对Persistence的TEST推理。总用时[[TOTAL_RUNTIME]]秒，独立OS硬上限1500秒。396项DM/日块Bootstrap完成，统一Holm家族396项。历史文件SHA256结束后一致。",'',
 '## 必须突出的新基线胜出项','']
 if wins:
  lines+=['以下任何点估计胜出均保留，不以显著性筛掉不利结果；CI和p用于限定证据强度。负的target改善CI表示新基线更好。','', '|新基线|被超过方法|组|新基线MAE|目标MAE|改善|target改善95% CI|Holm p|支持反向显著|','|---|---|---|---:|---:|---:|---|---:|---|']
  for r in wins:lines.append('|'+ '|'.join([r['baseline'],r['target'],r['group'],fmt(r['baseline_mae']),fmt(r['target_mae']),fmt(r['baseline_improvement']),'['+fmt(r['ci95_low_for_target'])+', '+fmt(r['ci95_high_for_target'])+']',p_fmt(r['p_holm']),r['supports_baseline_improvement']])+'|')
 else:lines+=['本次固定配置下，4个新基线没有在总/Rich/Scarce MAE上超过SpecRes或DynSpecRes；这不表示对经过充分调参的各基线普遍优越。']
 lines+=['','## 扩展13方法TEST表：PeMS04 + PeMS08，seed73','', '所有指标原流量单位、8端等权；Rich/Scarce各4端。RMSE先逐端计算再平均。选中轮仅由DEV确定。','', '|方法|轮|MAE|RMSE|H3|H6|H12|Rich|Scarce|PeMS04|PeMS08|私有参数/端|上行B/轮(8端)|训练+DEV秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in table:lines.append('|'+ '|'.join([r['method'],str(r['selected_round'])]+[fmt(r[m]) for m in MET]+[str(r['private_parameters']),str(r['up_bytes_per_round']),fmt(r['train_dev_seconds'],2)])+'|')
 lines+=['','**FedBN的原骨干没有归一化层，结构上就是FedAvg；0私有参数，不将复跑数值变化解释成BN机制增量。** FedALA有额外1个完整TRAIN epoch用于聚合权重（50轮共150个优化epoch，其中主干100），主干预算仍与其他臂相同；这项额外计算已计时。FedAMP个人模型会上传，额外从不上传参数为0，但客户端/服务器保有完整个性化模型/参考状态。',
  '', '历史耗时取自原冻结实验，新臂为本轮串行计时，运行条件、检查点和服务器步骤计时边界存在差异，不据此宣称严格速度优势。FedALA/FedAMP是按用户给定机制的受控适配，不冒充作者官方实现或穷尽其可调配置。','',
  '## 时序损失、审计与统计口径','',f"历史24个检查点TEST九指标复现最大误差{max(float(r['max_metric_error']) for r in replay):.9g}，阈值1e-3。逐窗L1序列保留顺序，列为Mean12/H3/H6/H12，见losses/*.npz和loss_manifest.csv。训练及4个DEV检查点锁定前TEST解码量为0；本轮TEST解码量为{status['test_values_decoded']}。",'',
  'DM先在同城同步平均客户端，再分别估计两城HAC方差，最终等权合并城市均值和方差；不拼接跨城时间。三种子汇总先平均同时间配对损失，不增加时间样本n。Andrews/Bartlett固定公式和h重叠下界见PROTOCOL.md，各行保留实际lag/rho/样本数/长期方差。',
  '', 'Bootstrap固定2000次、288原点循环移动块，同城所有模型/客户端/种子/跨度共用块起点，跨城独立抽样。CI为pointwise百分位95%，不是同时置信带。DM raw p及全396项Holm校正p同时提供；支持改善须正向均值、CI下界>0且Holm p<.05。',
  '',f"支持方法改善{statistic['method_improvements']}/396项，支持对照改善{statistic['baseline_improvements']}/396项。不显著不是等效，也不是证明无效果。",'',
  '## 完整DM与日块Bootstrap表','', '改善=baseline loss−method loss，正值方法好；负值对照好。pooled种子为三个已固定训练种子的平均配对损失，非新增训练模型。完整HAC细节字段在statistics.csv。','',
  '|集合|seed|方法|对照|组|指标|MAE改善|DM z|双侧p|Holm p|日块95% CI|支持方法/对照改善|','|---|---|---|---|---|---|---:|---:|---:|---:|---|---|']
 for r in stats:lines.append('|'+ '|'.join([r['scenario'],r['seed'],r['method'],r['baseline'],r['group'],r['outcome'],fmt(r['mean_mae_improvement']),fmt(r['dm_z'],3),p_fmt(r['p_two_sided']),p_fmt(r['p_holm_global']),'['+fmt(r['ci95_low'])+', '+fmt(r['ci95_high'])+']',r['supports_method_improvement']+'/'+r['supports_baseline_improvement']])+'|')
 lines+=['','## 限制与复现','', '每城市仅一条固定TEST时段序列，弱平稳/弱依赖及跨城独立是假设，不声称已覆盖任意非平稳或季节漂移。一天长度块不能保证完全消除周级依赖，TEST约十余天的有效块数有限。种子平均CI条件于这些固定种子，不是初始化总体置信区间。',
  '', 'TEST已在第三篇使用，本次为事后补强，不能重新声称完全未见的独立确认。新臂未依据本轮TEST训练、择模或改超参。所有正负结果和所有预注册比较均保存，统计显著不等于实际重要；不以当前p值判定论文接收。',
  '', '入口run.py；统计实现statistical.py；报告report.py。new_checkpoints.json给出新冻结模型真实路径/SHA256；每臂latest_training.pt含可恢复训练状态；statistics_selftest.json验证块和显式重采样一致及零方差处理。其他所有来源由provenance.json记录。']
 (P/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 run.js('summary.json',dict(complete=True,methods_seed73=13,statistical_tests=396,new_baseline_point_wins=len(wins),new_baseline_significant_wins=sum(r['supports_baseline_improvement']=='True' for r in wins),training_test_values_decoded=0,test_values_decoded=status['test_values_decoded'],historical_files_unchanged=True,statistics=statistic))
if __name__=='__main__':main()
