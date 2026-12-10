import math
import run
P=run.HERE
NAMES={'fedavg':'FedAvg','fedbn':'FedBN (private LN)','specres':'SpecRes','dynspec':'DynSpecRes'}
def fmt(x,d=4):return f'{float(x):.{d}f}'
def main():
 status=run.read(P/'completion.json');run.verify(run.read(P/'provenance.json'))
 if not status['complete']:
  progress=run.read(P/'progress.json') if (P/'progress.json').exists() else {}
  (P/'RESULTS.md').write_text('# Wide-STGCN-LN v8\n\nHOLD：未完成四臂50轮及全部闸门/统计。\n\n'+str(progress)+'\n\n总用时[[TOTAL_RUNTIME]]秒；TEST解码值数'+str(status['test_values_decoded'])+'。未完成不能声称方法有效或无效。\n',encoding='utf-8');return
 records=run.read(P/'new_checkpoints.json')['records'];metrics={r['arm']:r for r in run.read(P/'test_metrics.json')};table=[]
 for r in records:table.append(dict(arm=r['arm'],method=NAMES[r['arm']],selected_round=r['selected_round'],**metrics[r['arm']]['metrics'],**{k:r[k] for k in ['shared_parameters','private_parameters','total_client_parameters','private_fraction','private_to_shared_fraction','up_bytes_per_round','down_bytes_per_round','train_dev_seconds','arm_wall_seconds','microbatch']}))
 run.write('wide_test_table.csv',table);old=run.rows(run.V7/'expanded_test_table.csv');oldids={'fedavg':'v1_fedavg_73','fedbn':'v7_fedbn_73','specres':'v3_specres_73','dynspec':'v3_dynspec_73'};scale=[]
 for r in table:
  q=next(z for z in old if z['checkpoint']==oldids[r['arm']]);private=int(q['private_parameters']);scale.append(dict(arm=r['arm'],old_shared=26636,wide_shared=r['shared_parameters'],shared_scale=r['shared_parameters']/26636,old_private=private,wide_private=r['private_parameters'],old_total=26636+private,wide_total=r['total_client_parameters'],old_up_bytes=int(q['up_bytes_per_round']),wide_up_bytes=r['up_bytes_per_round'],old_test_mae=float(q['mae']),wide_test_mae=r['mae'],old_train_dev_seconds=float(q['train_dev_seconds']),wide_train_dev_seconds=r['train_dev_seconds'],old_fedbn_degenerate=r['arm']=='fedbn'))
 run.write('backbone_scale_comparison.csv',scale);stats=run.rows(P/'statistics.csv');assert len(stats)==60
 gate=run.rows(P/'test_gate_diagnostics.csv');summaries=[]
 for cid in range(8):
  rr=[r for r in gate if int(r['client'])==cid];assert len(rr)==6
  diff=[abs(float(r['high_minus_low'])) for r in rr if r['high_minus_low'] not in ['', 'None']]
  summaries.append(dict(client=cid,city=rr[0]['city'],cold=rr[0]['cold'],mean_absolute_high_low_difference=sum(diff)/len(diff) if diff else math.nan,response_orders=sum(x>1e-6 for x in diff),available_orders=len(diff),high_windows=rr[0]['high_windows'],low_windows=rr[0]['low_windows']))
 run.write('test_gate_summary.csv',summaries)
 fedbn_wins=[]
 for method in ['specres','dynspec']:
  for group,key in [('All','mae'),('Rich','rich_mae'),('Scarce','scarce_mae')]:
   a=metrics['fedbn']['metrics'][key];b=metrics[method]['metrics'][key]
   z=next(z for z in stats if z['method']=='wide_'+method+'_73' and z['baseline']=='wide_fedbn_73' and z['group']==group and z['outcome']=='Mean12')
   fedbn_wins.append(dict(method=method,group=group,fedbn_mae=a,method_mae=b,fedbn_point_estimate_better=a<b,fedbn_improvement=b-a,p_holm_global=float(z['p_holm_global']),ci95_method_improvement_low=float(z['ci95_low']),ci95_method_improvement_high=float(z['ci95_high']),supports_fedbn_improvement=z['supports_baseline_improvement']))
 run.write('fedbn_vs_residuals.csv',fedbn_wins)
 core=[r for r in stats if r['outcome']=='Mean12'];dyn=[r for r in core if r['method']=='wide_dynspec_73' and r['baseline']=='wide_specres_73'];wins=[r for r in fedbn_wins if r['fedbn_point_estimate_better']]
 lines=['# v8：Wide-STGCN-LN宽主干稳健性实验','',f"完成四臂×50轮；seed73，隐藏88、主干191852参数、每块真实通道LayerNorm。总运行[[TOTAL_RUNTIME]]秒，独立OS硬上限1800秒；实际microbatch={status['microbatch']}，逻辑batch1024，训练前缀TEST解码0。全部固定选中检查点FP32 DEV核验后，才执行本轮一次性TEST推理。历史文件SHA256未变化。",'',
 '## 四臂FP32 TEST（原流量单位，8端等权）','', '|方法|选轮|MAE|RMSE|H3|H6|H12|Rich|Scarce|PeMS04|PeMS08|共享参数|私有参数|私有占总量%|8端上行B/轮|训练+DEV秒|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in table:lines.append('|'+ '|'.join([r['method'],str(r['selected_round'])]+[fmt(r[k]) for k in ['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae']]+[str(r['shared_parameters']),str(r['private_parameters']),fmt(100*r['private_fraction']),str(r['up_bytes_per_round']),fmt(r['train_dev_seconds'],2)])+'|')
 lines += ['', '共享/私有按实际state_dict和模块枚举计数；每端私有参数不上传。FedBN确为两个LayerNorm的352个可训练仿射参数私有化，每轮上行少11264 B；不称原作者BatchNorm架构复现。上下行及私有相对共享比例见wide_test_table.csv。启动任务梯度、初值配对、零残差与广播保留核验见startup_checks.json。','',
 '## 原26K与宽主干规模摘要','', '|臂|原共享|宽共享|共享倍数|原私有|宽私有|原上行B|宽上行B|原TEST MAE|宽TEST MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in scale:lines.append('|'+ '|'.join([r['arm'],str(r['old_shared']),str(r['wide_shared']),fmt(r['shared_scale'],3),str(r['old_private']),str(r['wide_private']),str(r['old_up_bytes']),str(r['wide_up_bytes']),fmt(r['old_test_mae']),fmt(r['wide_test_mae'])])+'|')
 lines+=['','原26K没有归一化层，旧FedBN退化为FedAvg；宽版同时改变容量与LN，不能把跨架构MAE差仅归因于容量。表中原值直接来自v7冻结CSV；旧计时条件不同，不作同环境速度因果比较。','',
 '## 预注册统计检验','', '完全沿用v7的城市分层DM/Newey-West HAC、Andrews/Bartlett带宽、2000次288原点循环移动块Bootstrap（seed20261125）。城市不拼接，不把节点/客户端当独立样本；5对×3组×4跨度=60项统一Holm。改善=baseline-method，正为方法好；CI为逐项95%，非同时区间。完整参数、p及HAC滞后保留在statistics.csv。','',
 '|方法|基线|组|跨度|MAE改善|DM z|双侧p|Holm p|CI低|CI高|支持方法改善|支持基线改善|','|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|']
 for r in stats:lines.append('|'+ '|'.join([r[k] for k in ['method','baseline','group','outcome']]+[fmt(r['mean_mae_improvement']),fmt(r['dm_z']),f"{float(r['p_two_sided']):.4g}",f"{float(r['p_holm_global']):.4g}",fmt(r['ci95_low']),fmt(r['ci95_high']),r['supports_method_improvement'],r['supports_baseline_improvement']])+'|')
 lines+=['','## TEST门控诊断（仅TRAIN阈值）','', '|客户端|城市|稀缺区|高流量窗|低流量窗|高低门控均值绝对差|非退化阶数/6|','|---|---|---|---:|---:|---:|---:|']
 for r in summaries:lines.append('|'+ '|'.join([str(r['client']),r['city'],r['cold'],str(r['high_windows']),str(r['low_windows']),fmt(r['mean_absolute_high_low_difference'],6),f"{r['response_orders']}/6"] )+'|')
 lines+=['','分层逐阶响应、符号、范围与TRAIN原单位q25/q75见test_gate_diagnostics.csv。非零响应仅说明门控随状态变化，不自动证明预测收益或因果机制。','', '## 客观结论与边界','']
 if wins:
  for r in wins:lines.append(f"- FedBN在{r['group']}超过{r['method']}：MAE {r['fedbn_mae']:.4f} vs {r['method_mae']:.4f}，差{r['fedbn_improvement']:.4f}；支持FedBN显著改善={r['supports_fedbn_improvement']}，Holm p={r['p_holm_global']:.4g}。")
 else:lines.append('- FedBN在总/富/稀缺区MAE的六个对照中均未取得更低点估计；是否显著仍逐项看CI与Holm。')
 for r in dyn:lines.append(f"- 动态对静态，{r['group']}：MAE改善{float(r['mean_mae_improvement']):.4f}，95% CI [{float(r['ci95_low']):.4f}, {float(r['ci95_high']):.4f}]，Holm p={float(r['p_holm_global']):.4g}；支持动态改善={r['supports_method_improvement']}，支持静态改善={r['supports_baseline_improvement']}。")
 all_dyn=next(r for r in dyn if r['group']=='All');interpretation='宽版总MAE仍支持动态优于静态，但须保留富/稀缺组的全部权衡。' if all_dyn['supports_method_improvement']=='True' else '宽版未提供总MAE动态显著增益的支持；不能沿用原26K结论宣称动态稳健领先。'
 lines+=['',interpretation,'','这是单开发种子、既有TEST上的事后架构稳健性补强；不代表多种子或未见城市总体确认。没有依据结果重训、改超参或重选轮。','']
 (P/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');run.js('summary.json',dict(complete=True,arms=4,rounds=50,statistics_tests=60,core_dynamic_interpretation=interpretation,fedbn_point_wins=wins,dynamic_mean12=dyn,training_test_values_decoded=0,historical_files_unchanged=True))
if __name__=='__main__':main()
