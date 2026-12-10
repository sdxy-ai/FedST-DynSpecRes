"""Six tables/six figures from frozen CSVs only; no models, training or inference."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig')
import argparse,csv,json,re,math,statistics,time,subprocess,shutil
import numpy as np
import legacy_build as old
plt=old.plt;Image=old.Image;Line2D=old.Line2D;MET=old.MET;NAME=old.NAME;COLOR=old.COLOR
SOURCES={'final':BASE/'fedst_traffic_final_test','v7':BASE/'fedst_traffic_v7_q2_baselines_sig','v8':BASE/'fedst_traffic_v8_wide_backbone'}
NAME.update(fedala='FedALA',fedamp='FedAMP',city='City-Cluster',fedbn='FedBN (LN)')
COLOR.update(fedala='#CC79A7',fedamp='#56B4E9',city='#009E73',fedbn='#CC79A7')
TABLE_FILES=['tab1_pems0408_3seed.tex','tab2_pems0408_baselines_v7.tex','tab3_significance_summary.tex','tab4_pems0307_replication.tex','tab5_wide_backbone_v8.tex','tab6_dualres_ablation.tex']
def rows(source,name):
 with (SOURCES[source]/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(name,x):old.js(name,x)
def snapshot():return {str(p.relative_to(BASE)):old.sha(p) for folder in SOURCES.values() for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in ['.csv','.json','.md']}
def normalize(rr):
 out=[]
 for original in rr:
  r=dict(original);r['checkpoint']=r.get('checkpoint','wide_'+r.get('arm','')+'_73');r['arm']=r.get('arm',next((a for a,n in NAME.items() if n==r.get('method')),None))
  for dest,src in [('city1_mae','pems04_mae'),('city2_mae','pems08_mae')]:
   if src in r:r[dest]=r[src]
  for key in MET+['private_fraction','train_dev_seconds']:
   if key in r:r[key]=float(r[key]);assert math.isfinite(r[key])
  out.append(r)
 return out
def select_statistics():
 sources={'v7':rows('v7','statistics.csv'),'v8':rows('v8','statistics.csv')};plan=[]
 for a,b in [('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg')]:plan.append(('v7','04/08, 3 seeds','core_three_seed_mean','+'.join(old.core(a,s) for s in [73,74,75]),'+'.join(old.core(b,s) for s in [73,74,75]),a,b))
 for b in ['fedala','city','fedamp']:plan.append(('v7','04/08, seed 73','baseline_seed73','v3_dynspec_73','v7_'+b+'_73','dynspec',b))
 for a,b in [('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg')]:plan.append(('v7','03/07, seed 73','new_city_seed73','v5_'+a+'_73','v5_'+b+'_73',a,b))
 for a,b in [('dynspec','fedavg'),('dynspec','specres'),('dynspec','fedbn'),('specres','fedavg')]:plan.append(('v8','Wide, seed 73','wide_seed73','wide_'+a+'_73','wide_'+b+'_73',a,b))
 out=[]
 for i,(source,cohort,scenario,method,baseline,a,b) in enumerate(plan):
  match=[r for r in sources[source] if r['scenario']==scenario and r['method']==method and r['baseline']==baseline and r['group']=='All' and r['outcome']=='Mean12'];assert len(match)==1
  out.append(dict(match[0],id='sig'+str(i+1),source=source,cohort=cohort,arm=a,comparator=b))
 assert len(out)==13;return out
def load():
 d=old.load();assert json.loads((SOURCES['v7']/'completion.json').read_text())['complete'] and json.loads((SOURCES['v8']/'completion.json').read_text())['complete']
 d['v7']=normalize([r for r in rows('v7','expanded_test_table.csv') if r['checkpoint']!='v7_fedbn_73']);assert len(d['v7'])==12 and {r['arm'] for r in d['v7']}=={'persistence','temporal','local','fedprox','fedrep','ditto','fedavg','specres','dynspec','fedala','fedamp','city'}
 d['v8']=normalize(rows('v8','wide_test_table.csv'));assert len(d['v8'])==4;d['sig']=select_statistics();d['all_v8_stats']=rows('v8','statistics.csv');return d
def mark(meta,display,source):meta.update(display_number=display,source=source);return meta
def build_tables(d):
 common=r'Errors are in original flow units, equally averaged over eight clients. Lower is better; best/second-best distinct unrounded values are bold/underlined, including costs. Exact ties share rank. Metrics use three decimals; parameter counts are integers. '
 w=lambda a,b,m:old.wins(d,a,b,m)
 notes=common+r'Mean $\pm$ sample SD ($\mathrm{ddof}=1$), seeds 73/74/75; SD is not a confidence interval. '
 notes+=f"SpecRes versus FedAvg wins {w('specres','fedavg','mae')}/3 MAE, {w('specres','fedavg','rmse')}/3 RMSE and {w('specres','fedavg','h12')}/3 H12 comparisons. DynSpecRes versus SpecRes wins {w('dynspec','specres','mae')}/3 MAE, {w('dynspec','specres','rmse')}/3 RMSE and {w('dynspec','specres','h12')}/3 H12 comparisons, but only {w('dynspec','specres','scarce_mae')}/3 scarce-region comparisons. Seed summaries retain this tradeoff."
 result=[mark(old.latex_table(1,TABLE_FILES[0],'PeMS04 + PeMS08 TEST performance over three seeds.','tab:pems0408_3seed',d['cohort'],MET,notes,d,stats=True),1,'legacy')]
 notes=common+r'Seed 73. The original 26K backbone has no normalization layers: its degenerate FedBN row is excluded; genuine private-LayerNorm FedBN is evaluated in Table~\ref{tab:wide_backbone}. Uplink sums eight clients ($1\,\mathrm{kB}=1000$ bytes). FedALA includes an extra TRAIN epoch for aggregation weights. FedAMP has zero never-uploaded parameters but retains a personalized model/reference. Baselines are frozen configurations, not claims of universally optimized competitors.'
 result.append(mark(old.latex_table(2,TABLE_FILES[1],'PeMS04 + PeMS08: twelve effective baselines (seed 73).','tab:pems0408_baselines_v7',d['v7'],MET,notes,d,eff=True),2,'v7'))
 result.append(significance_table(d))
 cycle=next(r for r in d['t3'] if r['arm']=='cycle');notes=common+r'Frozen-protocol federated retraining on new cities, not zero-shot transfer. CycleDynSpecRes is an ablation; TEST does not reverse its failed DEV screen. '
 notes+=f"Cycle has {min(old.count_values(cycle))}/{max(old.count_values(cycle))} private parameters on scarce/rich clients; cost ranking uses their mean {old.cost(cycle,d):g}. "+r'Uplink sums eight clients, in decimal kB. TRAIN-only normalization and DEV-selected rounds are fixed.'
 result.append(mark(old.latex_table(3,TABLE_FILES[3],'PeMS03 + PeMS07 frozen new-city replication and ablation (seed 73).','tab:pems0307_replication',d['t3'],MET,notes,d,eff=True),4,'legacy'))
 notes=common+r'Wide-STGCN-LN has 191,852 backbone parameters, including real channel-wise LayerNorm. FedBN keeps LN affine parameters private; SpecRes/DynSpecRes share LN. Private fraction is private/(shared+private). Uplink sums eight clients; no extra adapter uplink is not zero total traffic. Timing includes training plus per-round DEV. Width and LayerNorm change together; differences from the small backbone are not a pure capacity effect. This is a seed-73 robustness check.'
 wide=mark(old.latex_table(5,TABLE_FILES[4],'Wide-STGCN-LN TEST accuracy and efficiency (seed 73).','tab:wide_backbone',d['v8'],MET,notes,d),5,'v8');efficiency_panel(wide,d['v8']);result.append(wide)
 notes=common+r'Original v2 SpecRes/DualRes matched cohorts, separately ranked within seeds 74 and 75; no substitution from later SpecRes checkpoints. DualRes adds private temporal FiLM to spatial residuals. This is a two-seed ablation.'
 result.append(mark(old.latex_table(4,TABLE_FILES[5],'Temporal FiLM ablation within the original PeMS04 + PeMS08 cohort.','tab:dualres_ablation',d['t4'],MET,notes,d,seed=True),6,'legacy'))
 for alias,target in [('tab2_pems0408_baselines.tex',TABLE_FILES[1]),('tab3_pems0307_replication.tex',TABLE_FILES[3]),('tab4_dualres_ablation.tex',TABLE_FILES[5])]:
  (HERE/'tables'/alias).write_text('% Compatibility alias; current table is '+target+'\n'+r'\input{paper3_assets/tables/'+target+'}\n',encoding='utf-8')
 return result
def efficiency_panel(meta,rr):
 columns=['shared','private','fraction','uplink','seconds'];headers=['Shared params','Private params/client','Private (\\%)','Uplink (kB/round)','Train + DEV (s)'];field={'shared':'shared_parameters','private':'private_parameters','fraction':'private_fraction','uplink':'up_bytes_per_round','seconds':'train_dev_seconds'}
 def value(r,k):return float(r[field[k]])*(100 if k=='fraction' else .001 if k=='uplink' else 1)
 lines=[r'\par\vspace{5pt}',r'\begin{tabular}{lrrrrr}',r'\toprule','Method & '+' & '.join(headers)+r' \\',r'\midrule']
 for r in rr:
  cells=[NAME[r['arm']]];parts=[]
  for k in columns:
   v=value(r,k);ranking=old.rank(v,[value(s,k) for s in rr]);cells.append(old.style(f'{int(v):,}' if k in ['shared','private'] else f'{v:.3f}',ranking));parts.append(dict(metric=k,values=[v],rank=ranking,cell_index=len(cells)-1))
  identifier='eff:'+r['checkpoint'];lines.append(' & '.join(cells)+r' \\ % row:'+identifier);meta['rows'].append(dict(row_id=identifier,arm=r['arm'],seed=None,cells=parts))
 lines += [r'\bottomrule',r'\end{tabular}'];path=HERE/meta['file'];path.write_text(path.read_text().replace(r'\par\vspace{2pt}','\n'.join(lines)+'\n'+r'\par\vspace{2pt}',1))
def ptext(value):
 if 0<value<.001:
  mantissa,exponent=f'{value:.3e}'.split('e');return r'$\mathbf{'+mantissa+r'\times10^{'+str(int(exponent))+'}}$'
 return old.style(f'{value:.3f}',0) if value<.05 else f'{value:.3f}'
def significance_table(d):
 lines=[r'% Frozen All/Mean12 contrasts; native Holm families retained.',r'\begin{table*}[t]',r'\centering',r'\caption{Paired TEST significance: thirteen representative comparisons.}',r'\label{tab:significance_summary}',r'\begingroup',r'\setlength{\tabcolsep}{3.2pt}',r'\renewcommand{\arraystretch}{1.12}',r'\footnotesize',r'\begin{tabular}{lllrrrr}',r'\toprule',r'Cohort & Method & Comparator & MAE gain & DM $z$ & Holm $p$ & Block-bootstrap 95\% CI \\',r'\midrule'];metadata=[]
 for r in d['sig']:
  cells=[r['cohort'],NAME[r['arm']],NAME[r['comparator']],f"{float(r['mean_mae_improvement']):.3f}",f"{float(r['dm_z']):.3f}",ptext(float(r['p_holm_global'])),f"[{float(r['ci95_low']):.3f}, {float(r['ci95_high']):.3f}]"]
  lines.append(' & '.join(cells)+r' \\ % row:'+r['id']);metadata.append(dict(row_id=r['id'],source=r['source'],arm=r['arm'],cells=[dict(metric=k,values=v,rank=None,cell_index=j) for k,v,j in [('mean_mae_improvement',[float(r['mean_mae_improvement'])],3),('dm_z',[float(r['dm_z'])],4),('p_holm_global',[float(r['p_holm_global'])],5),('ci',[float(r['ci95_low']),float(r['ci95_high'])],6)]]))
 notes=r'All-client Mean12 MAE: positive gain = comparator minus method. Rows are selected by scenario/method IDs, never by significance. Bold $p$ means Holm $p<0.05$; different hypotheses are not ranked best/second-best. Native families remain: v7 has 396 tests (first nine rows), v8 has 60 (last four); no correction is recomputed on this subset. Pointwise 95\% percentile CIs use 2,000 paired day-length circular-block resamples (288 five-minute origins); cities remain separate. Three-seed CIs condition on those seeds. Newey--West HAC and Andrews/Bartlett bandwidth match the frozen protocol. Tiny $p$ values use a three-decimal mantissa, not rounded zero. Full source CSVs retain all 456 comparisons and subgroup drawbacks.'
 lines += [r'\bottomrule',r'\end{tabular}',r'\par\vspace{2pt}',r'\begin{minipage}{\textwidth}',r'\footnotesize',notes,r'\end{minipage}',r'\endgroup',r'\end{table*}'];(HERE/'tables'/TABLE_FILES[2]).write_text('\n'.join(lines)+'\n');return dict(number=3,display_number=3,file='tables/'+TABLE_FILES[2],source='statistics',rows=metadata,seed=False,stats=False)
def md_tables(source):
 blocks=[];lines=(SOURCES[source]/'RESULTS.md').read_text(encoding='utf-8').splitlines();i=0
 while i<len(lines):
  if lines[i].startswith('|') and i+1<len(lines) and re.fullmatch(r'[| :\-]+',lines[i+1]):
   headers=lines[i].strip('|').split('|');i+=2;block=[]
   while i<len(lines) and lines[i].startswith('|'):block.append(dict(zip(headers,lines[i].strip('|').split('|'))));i+=1
   blocks.append(block)
  else:i+=1
 return blocks
NUMBER=r'[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?'
def numbers(cell,key):
 if key=='p_holm_global' and '\\times10^' in cell:
  m=re.search(r'([\d.]+)\\times10\^\{(-?\d+)\}',cell);return [float(m[1])*10**int(m[2])]
 return [float(s.replace(',','')) for s in re.findall(NUMBER,cell)]
def verify_md(values,cell):
 tokens=re.findall(NUMBER,cell);assert len(tokens)==len(values),(values,cell)
 for v,t in zip(values,tokens):
  t=t.replace(',','');mantissa=re.split('[eE]',t)[0];decimals=len(mantissa.split('.')[1]) if '.' in mantissa else 0;expected=float(f'{v:.{decimals}e}') if re.search('[eE]',t) else float(f'{v:.{decimals}f}');assert math.isclose(float(t),expected,rel_tol=1e-12,abs_tol=1e-300),(v,t,expected)
 return [float(t.replace(',','')) for t in tokens]
def verify_tables(metadata):
 fresh=load();checks=[];legacy=old.verify_tables([m for m in metadata if m['source']=='legacy']);checks.extend(legacy['checks']);blocks={s:md_tables(s) for s in ['v7','v8']}
 field={'mae':'MAE','rmse':'RMSE','h3':'H3','h6':'H6','h12':'H12','rich_mae':'Rich','scarce_mae':'Scarce','city1_mae':'PeMS04','city2_mae':'PeMS08','private':'私有参数/端','uplink':'上行B/轮(8端)'}
 for meta in metadata:
  if meta['source']=='legacy':continue
  tex=(HERE/meta['file']).read_text();assert all(s in tex for s in [r'\toprule',r'\midrule',r'\bottomrule',r'\begin{table*}']);lines={s.split('% row:')[1].strip():s.split('% row:')[0] for s in tex.splitlines() if '% row:' in s}
  for row in meta['rows']:
   source=row.get('source',meta['source']);stat=meta['source']=='statistics';rr=fresh['sig'] if stat else fresh[source];r=next(s for s in rr if (s['id']==row['row_id'] if stat else s['arm']==row['arm']));candidates=[s for block in blocks[source] for s in block]
   if stat:match=[s for s in candidates if s.get('方法')==r['method'] and s.get('对照',s.get('基线'))==r['baseline'] and s.get('组')=='All' and s.get('指标',s.get('跨度'))=='Mean12' and (source=='v8' or s.get('集合')==r['scenario'])]
   else:match=[s for s in candidates if s.get('方法')==r.get('method') and 'RMSE' in s and 'H12' in s]
   assert len(match)==1,(source,row['row_id'],len(match));doc=match[0];cells=lines[row['row_id']].split(' & ')
   for c in row['cells']:
    k=c['metric'];cell=cells[c['cell_index']]
    if stat:values=[float(r['ci95_low']),float(r['ci95_high'])] if k=='ci' else [float(r[k])];header={'mean_mae_improvement':'MAE改善','dm_z':'DM z','p_holm_global':'Holm p','ci':'日块95% CI'}[k]
    elif k in ['private','shared','fraction','uplink','seconds']:
     columns={'private':'private_parameters','shared':'shared_parameters','fraction':'private_fraction','uplink':'up_bytes_per_round','seconds':'train_dev_seconds'};values=[float(r[columns[k]])*(100 if k=='fraction' else .001 if k=='uplink' else 1)];header=field.get(k)
    else:values=[r[k]];header=field[k]
    actual=numbers(cell,k);expected=numbers(ptext(values[0]),k) if k=='p_holm_global' else values if k in ['private','shared'] else [float(f'{v:.3f}') for v in values]
    assert len(actual)==len(expected) and all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-300) for a,b in zip(actual,expected)),(meta['file'],row['row_id'],k,actual,expected)
    if stat and source=='v8' and k=='ci':mdvalues=verify_md(values,doc['CI低']+', '+doc['CI高'])
    else:
     if source=='v8':header={'private':'私有参数','shared':'共享参数','fraction':'私有占总量%','uplink':'8端上行B/轮','seconds':'训练+DEV秒'}.get(k,header)
     mdvalues=verify_md([v*1000 for v in values] if k=='uplink' else values,doc[header])
    if not stat:
     group=fresh[source];original=[float(s['private_parameters']) if k=='private' else float(s['shared_parameters']) if k=='shared' else float(s['private_fraction'])*100 if k=='fraction' else float(s['up_bytes_per_round'])/1000 if k=='uplink' else s['train_dev_seconds'] if k=='seconds' else s[k] for s in group];ranking=old.rank(values[0],original);assert (r'\textbf{' in cell)==(ranking==0) and (r'\underline{' in cell)==(ranking==1)
    checks.append(dict(table=meta['file'],row=row['row_id'],metric=k,csv_values=values,latex_values=actual,results_md_values=mdvalues,passed=True))
 return dict(passed=True,cells=len(checks),numeric_components=sum(len(s['latex_values']) for s in checks),checks=checks,statistics_rows=13,source_csv_reloaded=True,rounding='Three decimal metrics; scientific p has three-decimal mantissa; RESULTS verified at native precision')

BASE_SAVE=old.save
def save(fig,name,trace,annotations=None):
 for ax in fig.axes:
  for collection in ax.collections:collection.set_rasterized(False)
 return BASE_SAVE(fig,name,trace,annotations)
def value_labels(ax,bars):return list(ax.bar_label(bars,labels=[f'{b.get_height():.2f}' for b in bars],padding=3,fontsize=6.8,rotation=90))
def figure2(d):
 fig,axes=plt.subplots(1,2,figsize=(7.16,3.55));fig.subplots_adjust(left=.08,right=.985,top=.78,bottom=.17,wspace=.32);trace=[];labels=[]
 for panel,(ax,rr) in enumerate(zip(axes,[d['t2'],d['t3']])):
  arms=['local','fedavg','specres','dynspec']+(['cycle'] if panel else []);width=.75/len(arms)
  for i,arm in enumerate(arms):
   r=next(r for r in rr if r['arm']==arm);vals=[r['rich_mae'],r['scarce_mae']];bars=ax.bar(np.arange(2)+(i-(len(arms)-1)/2)*width,vals,width=width*.94,color=COLOR[arm],edgecolor='white',linewidth=.4,label=NAME[arm],zorder=3);labels+=value_labels(ax,bars);trace.append(dict(panel=panel,checkpoint=r['checkpoint'],arm=arm,rich_mae=vals[0],scarce_mae=vals[1],display_labels=[f'{v:.2f}' for v in vals]))
  ax.set_xticks([0,1],['Rich','3-day scarce']);ax.set_ylabel('TEST MAE');ax.set_ylim(0,max(max(r['rich_mae'],r['scarce_mae']) for r in trace if r['panel']==panel)*1.30);ax.set_title(('(a) PeMS04 + PeMS08' if panel==0 else '(b) PeMS03 + PeMS07')+' (seed 73)',loc='left');old.clean(ax)
 handles,names=axes[1].get_legend_handles_labels();fig.legend(handles,names,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,.99),columnspacing=1.,handlelength=1.)
 return save(fig,'fig2_rich_vs_scarce_tradeoff',dict(inputs=['final/table2.csv','final/table3.csv'],transformation='Matched seed73; zero-based bars with two-decimal vertical labels and headroom',values=trace),labels)
def figure3(d):
 fig,ax=plt.subplots(figsize=(7.16,4.1));fig.subplots_adjust(left=.09,right=.98,top=.95,bottom=.21)
 points=[dict(arm=r['arm'],private=int(r['private_parameters']),mae=r['mae'],checkpoint=r['checkpoint'],up_bytes=int(r['up_bytes_per_round'])) for r in d['v7']]
 front=[p for p in points if not any(q['private']<=p['private'] and q['mae']<=p['mae'] and (q['private']<p['private'] or q['mae']<p['mae']) for q in points)];front.sort(key=lambda r:r['private']);ax.plot([r['private'] for r in front],[r['mae'] for r in front],ls='--',color='#444444',lw=1,zorder=1)
 offsets={'persistence':(8,6),'temporal':(8,3),'fedprox':(8,0),'fedamp':(8,10),'fedavg':(9,17),'city':(9,-4),'specres':(-45,20),'dynspec':(8,-17),'fedrep':(5,7),'local':(-10,-10),'ditto':(-10,14),'fedala':(-7,8)};labels=[]
 for p in points:
  arm=p['arm'];ax.scatter(p['private'],p['mae'],s=36,marker='D' if arm in ['specres','dynspec'] else 'o',color=COLOR[arm],edgecolor='black' if p in front else 'white',linewidth=.65,zorder=4)
  labels.append(ax.annotate(NAME[arm],xy=(p['private'],p['mae']),xytext=offsets[arm],textcoords='offset points',fontsize=8,ha='right' if arm in ['local','ditto','fedala'] else 'left',va='center',arrowprops=dict(arrowstyle='-',lw=.55,color=COLOR[arm],shrinkA=2,shrinkB=3),bbox=dict(boxstyle='round,pad=.1',fc='white',ec='none',alpha=.92)))
 ax.set_xscale('symlog',linthresh=64,linscale=.5);ticks=sorted({r['private'] for r in points});ax.set_xticks(ticks,[f'{v:,}' for v in ticks],rotation=35,ha='right');ax.set_xlim(-20,max(ticks)*3);ys=[p['mae'] for p in points];span=max(ys)-min(ys);ax.set_ylim(min(ys)-.18*span,max(ys)+.18*span);ax.set_xlabel('Private parameters per client (symlog; zero retained)',labelpad=8);ax.set_ylabel('TEST MAE');old.clean(ax)
 avg=next(p for p in points if p['arm']=='fedavg');assert all(p['up_bytes']==avg['up_bytes'] for p in points if p['arm'] in ['specres','dynspec'])
 callout=ax.text(.46,.96,'Zero extra uplink: SpecRes / DynSpecRes\n'+f"{avg['up_bytes']/1000:.3f} kB/round (8 clients)",transform=ax.transAxes,va='top',fontsize=8,bbox=dict(boxstyle='round,pad=.3',fc='#f5f5f5',ec='#aaaaaa',lw=.5));labels.append(callout)
 return save(fig,'fig3_param_efficiency_pareto',dict(inputs=['v7/expanded_test_table.csv'],transformation='Twelve nondegenerate-method rows; exact dominance from unrounded CSV; symlog retains zero; label offsets only alter presentation',points=points,pareto_frontier=front,label_offsets_points=offsets),labels)
def figure4(d):
 def without_footer(fig,name,trace,annotations=None):
  removed=[]
  for text in list(fig.texts):
   if 'client-models:' in text.get_text():removed.append(text.get_text());text.remove()
  trace['removed_canvas_footer']=removed;return save(fig,name,trace,annotations)
 original=old.save;old.save=without_footer
 try:return old.figure4(d)
 finally:old.save=original
def figure6(d):
 fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.9));fig.subplots_adjust(left=.08,right=.985,top=.79,bottom=.24,wspace=.30);small={r['arm']:r for r in d['v7']};wide={r['arm']:r for r in d['v8']};trace=[];labels=[]
 scale=rows('v8','backbone_scale_comparison.csv');nsmall=int(scale[0]['old_shared']);nwide=int(wide['fedavg']['shared_parameters'])
 for arm in ['fedavg','specres','dynspec']:
  for key,ls,marker in [('mae','-','o'),('h12','--','s')]:
   values=[small[arm][key],wide[arm][key]];a.plot([0,1],values,color=COLOR[arm],ls=ls,marker=marker,ms=4,lw=1.4);trace.append(dict(arm=arm,metric=key,parameters=[nsmall,nwide],values=values))
 for key,marker in [('mae','o'),('h12','s')]:a.scatter(1,wide['fedbn'][key],color=COLOR['fedbn'],marker=marker,s=30,zorder=5);trace.append(dict(arm='fedbn',metric=key,parameters=[nwide],values=[wide['fedbn'][key]]))
 gains=[small['fedavg']['mae']-small['dynspec']['mae'],wide['fedavg']['mae']-wide['dynspec']['mae']];factor=gains[1]/gains[0]
 a.text(.04,.46,'Dyn gain over FedAvg (MAE)\n'+f'{gains[0]:.3f} to {gains[1]:.3f} ({factor:.2f}x)',transform=a.transAxes,fontsize=7.5,va='center',bbox=dict(fc='white',ec='#cccccc',lw=.4,alpha=.95))
 a.set_xticks([0,1],[f'{nsmall/1000:.1f}K\nSTGCN',f'{nwide/1000:.1f}K\nSTGCN-LN']);a.set_xlim(-.16,1.16);a.set_ylabel('TEST MAE');a.set_title('(a) Backbone scale: overall / H12',loc='left');old.clean(a)
 legend=a.legend([Line2D([],[],color='#444444',ls='-',marker='o',ms=3),Line2D([],[],color='#444444',ls='--',marker='s',ms=3)],['Overall','H12'],loc='lower left',bbox_to_anchor=(.02,.57),frameon=False,fontsize=7.3,ncol=2,columnspacing=.8,handlelength=1.4)
 arms=['fedavg','fedbn','specres','dynspec'];width=.18;bartrace=[]
 for i,arm in enumerate(arms):
  vals=[wide[arm]['rich_mae'],wide[arm]['scarce_mae']];bars=b.bar(np.arange(2)+(i-1.5)*width,vals,width*.94,color=COLOR[arm],edgecolor='white',lw=.4,zorder=3);labels+=value_labels(b,bars);bartrace.append(dict(arm=arm,rich_mae=vals[0],scarce_mae=vals[1],display_labels=[f'{v:.2f}' for v in vals]))
 b.set_xticks([0,1],['Rich','3-day scarce']);b.set_ylim(0,max(r['scarce_mae'] for r in bartrace)*1.34);b.set_ylabel('TEST MAE');b.set_title('(b) Wide backbone: history strata',loc='left');old.clean(b)
 fig.legend([Line2D([],[],color=COLOR[arm],lw=3) for arm in arms],[NAME[arm] for arm in arms],ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.52,.995),handlelength=1.2,columnspacing=1.)
 fig.canvas.draw();legend_box=legend.get_window_extent(fig.canvas.get_renderer());collisions=[i for i,line in enumerate(a.lines) if line.get_path().transformed(line.get_transform()).intersects_bbox(legend_box,filled=False)];assert not collisions
 return save(fig,'fig6_wide_backbone_scaling',dict(inputs=['v7/expanded_test_table.csv','v8/wide_test_table.csv','v8/backbone_scale_comparison.csv'],transformation='Matched seed73; no original degenerate FedBN point; width and LayerNorm change together; no uncertainty inferred across architectures',curves=trace,bars=bartrace,mae_gain_over_fedavg=gains,gain_ratio=factor,small_dyn_minus_static_scarce=small['dynspec']['scarce_mae']-small['specres']['scarce_mae'],wide_dyn_minus_static_scarce=wide['dynspec']['scarce_mae']-wide['specres']['scarce_mae'],legend_curve_intersections=collisions),labels)

CAPTIONS=dict(old.FIGURE_CAPTIONS)
CAPTIONS['fig2_rich_vs_scarce_tradeoff']+=' Every bar has a two-decimal value label and a zero baseline.'
CAPTIONS['fig3_param_efficiency_pareto']='Private-parameter efficiency on PeMS04 + PeMS08, seed 73, including FedALA, FedAMP and City-Cluster from v7. The exact Pareto frontier uses unrounded values. Parameter-free client-private state does not imply no personalized model state or no uplink. The symlog axis retains zero. SpecRes and DynSpecRes add no uplink beyond FedAvg; all-client communication is in decimal kB.'
CAPTIONS['fig6_wide_backbone_scaling']='Frozen seed-73 backbone robustness. (a) Overall and H12 MAE for the original STGCN and Wide-STGCN-LN; FedBN is shown only for the architecture with real LayerNorm. (b) Wide-backbone rich/scarce-region errors with zero-based bars. The observed dynamic-over-static scarce-region penalty disappears in this setting. Width and normalization change jointly; this is not a pure capacity experiment, a causal overfitting decomposition, or a multi-seed robustness claim.'
def preview_source(figures):
 lines=[r'\documentclass[journal]{IEEEtran}',r'\usepackage{booktabs,graphicx}',r'\begin{document}',r'\pagestyle{empty}']
 for name in TABLE_FILES:lines += [r'\input{tables/'+name+'}',r'\clearpage']
 for f in figures:
  name=f['name'];caption=CAPTIONS[name];environment='figure' if name=='fig5_dev_test_consistency' else 'figure*';width=r'\columnwidth' if environment=='figure' else r'\textwidth'
  if name=='fig4_gate_response_test':
   g=f['source_trace'];caption+=f" {g['fully_responsive_client_models']}/{g['n_client_models']} client-models respond in all {g['n_layer_order_components']} layer/order components."
  lines += [r'\begin{'+environment+'}[p]',r'\centering',r'\includegraphics[width='+width+']{figures/'+name+'.pdf}',r'\caption{'+caption+'}',r'\end{'+environment+'}',r'\clearpage']
 lines += [r'\end{document}'];(HERE/'preview.tex').write_text('\n'.join(lines)+'\n')
def readme(report):
 trace=next(f['source_trace'] for f in report['figures'] if f['name']=='fig6_wide_backbone_scaling');gate=next(f['source_trace'] for f in report['figures'] if f['name']=='fig4_gate_response_test')
 lines=['# 第三篇投稿版：六表六图','',
 'build.py只读解析fedst_traffic_final_test、v7_q2_baselines_sig、v8_wide_backbone冻结CSV/JSON；RESULTS.md仅作独立显示精度交叉核验。没有导入torch、加载模型/原始波形、重训、推理或重新计算统计检验；原实验目录均未写入。全部结果数字与图像数据直接来自CSV，出处和转换记录在verification.json。','',
 '## 自动复现','', '```bash','cd research/PhD_Study3/paper3_assets','python -B build.py','```','',
 '`build.py --check-only`复核已有文件；实际查看所有六图与编译PDF后，才可用`--check-only --visual-reviewed`登记视觉核验。build_v2.py为升级实现，legacy_build.py保留旧版函数并复用不变的图1/图5及数字校验。旧生成版本保留在qa/previous_version/，三个旧表文件名现在仅作兼容别名，当前论文入口以下列六表为准。','',
 '## 数值、统计与结论边界','',
 '- 指标统一三位小数，参数计数为整数，极小p使用三位小数的科学记数法尾数，绝不显示为0.000。均值±样本SD以优化种子为重复（ddof=1）。误差和成本的最优/次优由未舍入CSV计算；不同统计假设的DM/p/CI不作优劣排名，表3粗体p表示Holm p<0.05。',
 '- 表2明确剔除原26K无归一化层的退化FedBN，仅保留12个有效方法；真实LN私有FedBN见表5。FedALA额外聚合权重epoch、FedAMP完整个性化模型状态均在表注披露。',
 '- 表3固定13组All/Mean12：04/08三种子核心三组；seed73 Dyn对FedALA/City-Cluster/FedAMP三组；03/07核心三组；宽版Dyn对FedAvg/SpecRes/FedBN及SpecRes对FedAvg四组。按ID选择，不按显著性筛选，沿用v7全部396项/v8全部60项的原Holm校正，未在13项上重新校正。CI是2000次、288步日长循环块的逐项区间，城市不拼接；三种子CI条件于这些固定种子。',
 '- 图2与图6均保持匹配seed73；图2和图6(b)柱状图从0开始，柱顶数字两位小数。图4保留原TRAIN阈值与种子聚合定义，移除画布底部文字并转入图注。图5不因方向一致性而声称证明无泄漏。',
 f"- 图6：Dyn相对FedAvg的MAE改善由{trace['mae_gain_over_fedavg'][0]:.4f}增至{trace['mae_gain_over_fedavg'][1]:.4f}（{trace['gain_ratio']:.2f}倍）；Dyn减Spec的稀缺区MAE从{trace['small_dyn_minus_static_scarce']:+.4f}变为{trace['wide_dyn_minus_static_scarce']:+.4f}。这是本seed73配置的观察，宽度与LayerNorm同时变化，不能归因于单独扩容或证明过拟合机制。",
 '- 静态SpecRes对宽版FedAvg的总MAE改善未通过Holm；宽版FedBN在Rich上的MAE点估计略优于SpecRes，原26K的FedALA/City-Cluster也有局部优势。图表不隐藏这些权衡，不以当前结果保证分区或接收。','',
 '## LaTeX入口','',r'导言区：\usepackage{booktabs,graphicx}','']
 for meta in report['tables']:lines+=['```latex',r'\input{paper3_assets/'+meta['file']+'}','```','']
 for f in report['figures']:
  name=f['name'];caption=CAPTIONS[name]
  if name=='fig4_gate_response_test':caption+=f" {gate['fully_responsive_client_models']}/{gate['n_client_models']} client-models have numerical responses in all {gate['n_layer_order_components']} layer/order components."
  environment='figure' if name=='fig5_dev_test_consistency' else 'figure*';width=r'\columnwidth' if environment=='figure' else r'\textwidth'
  lines+=['```latex',r'\begin{'+environment+'}[t]',r'\centering',r'\includegraphics[width='+width+']{paper3_assets/figures/'+name+'.pdf}',r'\caption{'+caption+'}',r'\label{fig:'+name+'}',r'\end{'+environment+'}','```','']
 lines+=['## 全量自检','',f"LaTeX核验数字分量：{report['table_verification']['numeric_components']}；CSV重读与RESULTS原精度交叉核对：通过。六图全部导出矢量PDF与300 DPI PNG；输入SHA256前后相同。",'',
 'IEEEtran编译：'+str(report['latex_compile'])+'；自动版面检查：'+str(report['automatic_pass'])+'；人工视觉复核：'+str(report['visual_reviewed'])+'；完整通过：'+str(report['publication_qa_pass'])+'。',
 '', 'qa/preview.pdf含六表六图的实际IEEEtran排版预览；qa/current/page-*.png为当前12页渲染，qa/preview.txt和font_report.txt保留文本/字体证据。旧表别名不计入六张当前主表。']
 (HERE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def compiled_tokens(report):
 executable=shutil.which('pdftotext')
 if not executable:return dict(passed=False,reason='pdftotext unavailable')
 subprocess.run([executable,'-layout',str(HERE/'qa/preview.pdf'),str(HERE/'qa/preview.txt')],check=True,timeout=30);pages=(HERE/'qa/preview.txt').read_text().replace('\u2212','-').split('\f');checks=[]
 for i,meta in enumerate(report['tables']):
  text=pages[i];assert 'TABLE' in text,(i,text[:100])
  tex=(HERE/meta['file']).read_text();lines={s.split('% row:')[1].strip():s.split('% row:')[0] for s in tex.splitlines() if '% row:' in s};needed={}
  for row in meta['rows']:
   cells=lines[row['row_id']].split(' & ')
   for c in row['cells']:
    cell=cells[c['cell_index']];k=c['metric']
    if k=='p_holm_global' and '\\times10^' in cell:tokens=[re.search(r'([\d.]+)\\times10',cell)[1]]
    else:tokens=re.findall(NUMBER,cell)
    for token in tokens:needed[token]=needed.get(token,0)+1
  for token,count in needed.items():
   found=len(re.findall(r'(?<![\d.,])'+re.escape(token)+r'(?![\d.]|,\d)',text));assert found>=count,(meta['file'],token,count,found);checks.append(dict(table=meta['file'],token=token,expected_occurrences=count,compiled_occurrences=found))
 return dict(passed=True,table_pages=6,compiled_pdf_pages=len([p for p in pages if p.strip()]),checks=checks)
def finalize(report,visual):
 assert snapshot()==report['input_sha256'],'Frozen input changed';report['table_verification']=verify_tables(report['tables']);images=[]
 for f in report['figures']:
  png=HERE/'figures'/(f['name']+'.png');assert png.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
  with Image.open(png) as im:
   dpi=im.info.get('dpi');assert dpi and all(abs(x-300)<.2 for x in dpi);assert im.width>=1000 and im.height>=900;images.append(dict(file=str(png.relative_to(HERE)),pixels=list(im.size),dpi=list(dpi)))
 report['image_checks']=images;report['visual_reviewed']=visual or report.get('visual_reviewed',False);report['latex_compile']=json.loads((HERE/'qa/latex_status.json').read_text());log=(HERE/'qa/preview.log').read_text(errors='replace');report['latex_overfull_hboxes']=re.findall(r'Overfull \\hbox[^\n]*',log);report['latex_overfull_vboxes']=re.findall(r'Overfull \\vbox[^\n]*',log)
 font=(HERE/'qa/font_report.txt').read_text(errors='replace');embedding=re.findall(r'\s+(yes|no)\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',font,re.M);report['pdf_fonts_all_embedded']=bool(embedding) and all(v=='yes' for v in embedding);report['pdf_font_type3_detected']='Type 3' in font;report['compiled_numeric_presence']=compiled_tokens(report) if report['latex_compile']['compiled'] else dict(passed=False)
 report['preserved_png_checks']={name:old.sha(HERE/'figures'/(name+'.png'))==old.sha(HERE/'qa/previous_version/figures'/(name+'.png')) for name in ['fig1_horizon_scaling','fig5_dev_test_consistency']};assert all(report['preserved_png_checks'].values())
 vector=[]
 for f in report['figures']:
  listing=subprocess.run(['pdfimages','-list',str(HERE/'figures'/(f['name']+'.pdf'))],check=True,capture_output=True,text=True,timeout=30).stdout;embedded=[s for s in listing.splitlines() if re.match(r'^\s*\d+\s+\d+\s+(?:image|mask|smask)\b',s)];vector.append(dict(figure=f['name'],embedded_raster_images=len(embedded),passed=not embedded))
 report['vector_pdf_checks']=vector;report['visual_review_evidence']=dict(figure_count=6,compiled_preview_pages=12,render_directory='qa/current',contact_sheets=['qa/current_tables.png','qa/current_figures.png']) if report['visual_reviewed'] else None
 report['input_files_unchanged']=True;report['automatic_pass']=not any(f['outside_text'] or f['annotation_overlaps'] for f in report['figures']) and not report['latex_overfull_hboxes'] and not report['latex_overfull_vboxes'] and report['pdf_fonts_all_embedded'] and not report['pdf_font_type3_detected'] and report['compiled_numeric_presence']['passed'] and all(s['passed'] for s in vector);report['publication_qa_pass']=report['automatic_pass'] and report['visual_reviewed'] and report['latex_compile']['compiled']
 readme(report);report['generator_sha256']={n:old.sha(HERE/n) for n in ['build.py','build_v2.py','legacy_build.py']};report['outputs_sha256']={str(p.relative_to(HERE)):old.sha(p) for p in [HERE/'tables'/n for n in TABLE_FILES]+[HERE/'figures'/(f['name']+'.'+ext) for f in report['figures'] for ext in ['pdf','png']]};js('verification.json',report)
 print(json.dumps(dict(tables=6,figures=6,numeric_components=report['table_verification']['numeric_components'],automatic_pass=report['automatic_pass'],publication_qa_pass=report['publication_qa_pass'],out_of_canvas={f['name']:f['outside_text'] for f in report['figures'] if f['outside_text']},annotation_overlaps={f['name']:f['annotation_overlaps'] for f in report['figures'] if f['annotation_overlaps']},latex_compile=report['latex_compile'],overfull=report['latex_overfull_hboxes']),ensure_ascii=False))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');parser.add_argument('--visual-reviewed',action='store_true');args=parser.parse_args()
 for n in ['tables','figures','qa']:(HERE/n).mkdir(exist_ok=True)
 if args.check_only:finalize(json.loads((HERE/'verification.json').read_text()),args.visual_reviewed);return
 started=time.perf_counter();before=snapshot();d=load();tables=build_tables(d);check=verify_tables(tables);old.setup_plot();old.save=save
 figures=[f(d) for f in [old.figure1,figure2,figure3,figure4,old.figure5,figure6]];preview_source(figures);old.compile_tex();(HERE/'qa/current').mkdir(exist_ok=True)
 subprocess.run(['pdftoppm','-r','130','-png',str(HERE/'qa/preview.pdf'),str(HERE/'qa/current/page')],check=True,timeout=120)
 report=dict(schema_version=2,figure_type='RESULT',readiness='RENDER_READY',input_directories={k:str(v) for k,v in SOURCES.items()},input_sha256=before,tables=tables,table_verification=check,figures=figures,software=dict(python=__import__('sys').version,numpy=np.__version__,matplotlib=old.matplotlib.__version__),execution_seconds=time.perf_counter()-started,visual_reviewed=False);finalize(report,args.visual_reviewed)
if __name__=='__main__':main()
