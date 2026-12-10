"""Generate publication assets from frozen CSV/JSON only; no model or raw-data imports."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'fedst_traffic_final_test'
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig')
import argparse,csv,json,hashlib,re,math,statistics,time,subprocess,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from PIL import Image

MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','city1_mae','city2_mae']
NAME={'persistence':'Persistence','temporal':'Temporal-Only','local':'Local','fedprox':'FedProx','fedrep':'FedRep','ditto':'Ditto','fedavg':'FedAvg','specres':'SpecRes','dynspec':'DynSpecRes','dualres':'DualRes','cycle':'CycleDynSpecRes'}
COLOR={'local':'#777777','fedavg':'#333333','specres':'#0072B2','dynspec':'#D55E00','cycle':'#009E73','temporal':'#56B4E9','fedprox':'#CC79A7','fedrep':'#E69F00','ditto':'#999999','persistence':'#AAAAAA'}
def read(name):return json.loads((SOURCE/name).read_text(encoding='utf-8-sig'))
def csvread(name):
 with (SOURCE/name).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(name,x):(HERE/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def snapshot():return {p.name:sha(p) for p in sorted(SOURCE.iterdir()) if p.is_file() and (p.suffix in ['.csv','.json'] or p.name=='RESULTS.md')}
def core(arm,seed):return 'v1_fedavg_73' if arm=='fedavg' and seed==73 else f'v2_fedavg_{seed}' if arm=='fedavg' else f'v3_{arm}_73' if seed==73 else f'v4_{arm}_{seed}'
def score_rows(name):
 rr=csvread(name)
 for r in rr:
  for m in MET:
   if m in r:r[m]=float(r[m]);assert math.isfinite(r[m])
  if 'seed' in r:r['seed']=int(r['seed'])
 return rr
def load():
 assert read('completion.json')['complete'] and read('summary.json')['final_csv_verification_passed']
 allrows=score_rows('test_metrics.csv');allmap={r['checkpoint']:r for r in allrows};cohort=[]
 frozen={r['arm']:r for r in csvread('table1_core_3seed.csv')}
 for arm in ['fedavg','specres','dynspec']:
  rr=[allmap[core(arm,s)] for s in [73,74,75]];z=dict(arm=arm,id=arm,seed=None,n=len(rr))
  for m in MET:
   z[m]=statistics.mean(r[m] for r in rr);z[m+'_std']=statistics.stdev(r[m] for r in rr)
   assert math.isclose(z[m],float(frozen[arm][m+'_mean']),abs_tol=1e-12) and math.isclose(z[m+'_std'],float(frozen[arm][m+'_sample_std']),abs_tol=1e-12)
  cohort.append(z)
 return dict(all=allmap,cohort=cohort,t2=score_rows('table2.csv'),t3=score_rows('table3.csv'),t4=score_rows('table4_dual_ablation.csv'),gates=csvread('test_gate_diagnostics.csv'),directions=csvread('table5_dev_test_direction.csv'))
def count_values(r):return [int(x) for x in str(r['private_parameters']).split('/')]
def cost(r,data):
 values=count_values(r)
 if len(values)==1:return values[0]
 active={int(g['client']) for g in data['gates'] if g['checkpoint']==r['checkpoint']};total=len([c for c in csvread('test_clients.csv') if c['checkpoint']==r['checkpoint']]);assert total==8
 return (min(values)*(total-len(active))+max(values)*len(active))/total
def rank(value,values):
 unique=sorted(set(values));return unique.index(value)
def style(text,which):return r'\textbf{'+text+'}' if which==0 else r'\underline{'+text+'}' if which==1 else text
def wins(data,method,base,metric):return sum(data['all'][core(method,s)][metric]<data['all'][core(base,s)][metric] for s in [73,74,75])

def latex_table(num,filename,title,label,rr,metrics,notes,data,stats=False,eff=False,seed=False):
 cols=[m for m in metrics]+(['private','uplink'] if eff else [])
 headers={'mae':'MAE','rmse':'RMSE','h3':'H3','h6':'H6','h12':'H12','rich_mae':r'\shortstack{Rich\\MAE}','scarce_mae':r'\shortstack{Scarce\\MAE}','city1_mae':'PeMS04' if num!=3 else 'PeMS03','city2_mae':'PeMS08' if num!=3 else 'PeMS07','private':r'\shortstack{Private\\params/client}','uplink':r'\shortstack{Uplink\\(kB/round)}'}
 lines=[r'% Generated from frozen CSV; edit build.py, never the numeric cells.',r'\begin{table*}[t]',r'\centering',r'\caption{'+title+'}',r'\label{'+label+'}',r'\begingroup',r'\setlength{\tabcolsep}{3.0pt}',r'\renewcommand{\arraystretch}{1.15}',r'\footnotesize',r'\begin{tabular}{l'+('r' if seed else '')+'r'*len(cols)+'}',r'\toprule','Method'+(' & Seed' if seed else '')+' & '+' & '.join(headers[k] for k in cols)+r' \\',r'\midrule'];meta=[]
 for r in rr:
  group=[s for s in rr if not seed or s['seed']==r['seed']];cells=[NAME[r['arm']]]+([str(r['seed'])] if seed else []);rowmeta=[]
  for key in cols:
   if key=='private':
    value=cost(r,data);values=[cost(z,data) for z in group];nums=count_values(r);text='/'.join(f'{n:,}' for n in nums);component=nums
   elif key=='uplink':value=int(r['up_bytes_per_round'])/1000;values=[int(z['up_bytes_per_round'])/1000 for z in group];text=f'{value:.3f}';component=[value]
   else:value=r[key];values=[z[key] for z in group];text=f'{value:.3f}';component=[value]
   ranking=rank(value,values);rendered=style(text,ranking)
   if stats:
    component.append(r[key+'_std']);rendered=r'\shortstack[r]{'+rendered+r'\\{\footnotesize$\pm '+f"{r[key+'_std']:.3f}"+'$}}'
   cells.append(rendered);rowmeta.append(dict(metric=key,values=component,rank=ranking,cell_index=len(cells)-1))
  id=r.get('checkpoint',r.get('id'));lines.append(' & '.join(cells)+r' \\ % row:'+id);meta.append(dict(row_id=id,arm=r['arm'],seed=r.get('seed'),cells=rowmeta))
 lines += [r'\bottomrule',r'\end{tabular}',r'\par\vspace{2pt}',r'\begin{minipage}{\textwidth}',r'\footnotesize',notes,r'\end{minipage}',r'\endgroup',r'\end{table*}'];(HERE/'tables'/filename).write_text('\n'.join(lines)+'\n',encoding='utf-8')
 return dict(number=num,file='tables/'+filename,rows=meta,stats=stats,seed=seed)
def build_tables(d):
 common=r'Metrics are in original flow units, averaged equally across eight clients; lower is better. Bold and underlined entries denote the best and second-best distinct unrounded values within a cohort; exact ties share rank. Metrics and decimal kB use three decimals; parameter counts are integers. SpecRes and DynSpecRes denote FedST-SpecRes and FedST-DynSpecRes. '
 w=lambda a,b,m:wins(d,a,b,m)
 notes1=common+r'Each cell gives the mean with $\pm$ sample standard deviation ($\mathrm{ddof}=1$) on the second line over seeds 73/74/75. '
 notes1+=f"SpecRes versus FedAvg wins {w('specres','fedavg','mae')}/3, {w('specres','fedavg','rmse')}/3 and {w('specres','fedavg','h12')}/3 seeds on MAE/RMSE/H12; DynSpecRes versus SpecRes wins {w('dynspec','specres','mae')}/3, {w('dynspec','specres','rmse')}/3 and {w('dynspec','specres','h12')}/3. DynSpecRes improves scarce-region MAE in only {w('dynspec','specres','scarce_mae')}/3 seeds versus SpecRes: the dynamic gain trades off scarce-region accuracy. Seed variation is not a confidence interval."
 m=[latex_table(1,'tab1_pems0408_3seed.tex','Frozen TEST performance on PeMS04 + PeMS08 over three seeds.','tab:pems0408_3seed',d['cohort'],MET,notes1,d,stats=True)]
 notes2=common+r'Frozen seed-73 checkpoints; no TEST selection or baseline retuning. Private counts include the complete Local/Ditto private model and the FedRep readout head. Uplink is the total for all eight clients per round, with $1\,\mathrm{kB}=1000$ bytes. Local and Persistence do not communicate. Efficiency columns are also ranked lower-is-better. Full-precision frozen CSV and four-decimal RESULTS are retained.'
 m.append(latex_table(2,'tab2_pems0408_baselines.tex','Frozen PeMS04 + PeMS08 baselines and communication costs (seed 73).','tab:pems0408_baselines',d['t2'],['mae','rmse','h12','rich_mae','scarce_mae'],notes2,d,eff=True))
 cycle=next(r for r in d['t3'] if r['arm']=='cycle');private_mean=cost(cycle,d)
 notes3=common+r'New-city federated retraining followed by frozen TEST evaluation (seed 73), not zero-shot transfer. CycleDynSpecRes is an ablation only; TEST does not reverse its failed DEV screen. '
 notes3+=f"Cycle private counts are {min(count_values(cycle))} on cold-start clients and {max(count_values(cycle))} on rich clients; its parameter-cost ranking uses the client mean ({private_mean:g}). "
 notes3+=r'Uplink is summed over eight clients, in decimal kB. Static and dynamic residuals are never uploaded. Original TRAIN normalization and DEV-selected checkpoints are fixed.'
 m.append(latex_table(3,'tab3_pems0307_replication.tex','Frozen new-city replication and ablations on PeMS03 + PeMS07 (seed 73).','tab:pems0307_replication',d['t3'],MET,notes3,d,eff=True))
 notes4=common+r'Paired within each seed using the original v2 SpecRes/DualRes cohort, not the later v4\_full SpecRes checkpoints. DualRes adds private temporal FiLM to spatial residuals. Best/second-best ranks are computed separately for seeds 74 and 75. This is a two-seed ablation, without seed-73 substitution.'
 m.append(latex_table(4,'tab4_dualres_ablation.tex','Within-cohort temporal FiLM ablation on PeMS04 + PeMS08.','tab:dualres_ablation',d['t4'],MET,notes4,d,seed=True))
 return m

def result_tables():
 text=(SOURCE/'RESULTS.md').read_text(encoding='utf-8');out={}
 for n in range(1,5):
  section=text.split(f'## 表{n}：',1)[1];lines=section.splitlines();start=next(i for i,l in enumerate(lines) if l.startswith('|方法|'));block=[]
  for line in lines[start:]:
   if not line.startswith('|'):break
   block.append([x.strip() for x in line.strip('|').split('|')])
  out[n]=[dict(zip(block[0],r)) for r in block[2:]]
 return out
def verify_tables(metadata):
 markdown=result_tables();checks=[];highlights=[]
 field={'mae':'MAE','rmse':'RMSE','h3':'H3','h6':'H6','h12':'H12','rich_mae':'富区','scarce_mae':'稀缺区','private':'每端私有参数','uplink':'8端每轮上行B'}
 for table in metadata:
  text=(HERE/table['file']).read_text();assert all(s in text for s in [r'\toprule',r'\midrule',r'\bottomrule',r'\begin{table*}'])
  lines={line.split('% row:',1)[1].strip():line.split('% row:',1)[0] for line in text.splitlines() if '% row:' in line}
  for r in table['rows']:
   source=next(z for z in markdown[table['number']] if z['方法']==NAME[r['arm']] and (not table['seed'] or int(z['seed'])==r['seed']))
   cells=lines[r['row_id']].split(' & ')
   for c in r['cells']:
    cell=cells[c['cell_index']];actual=re.findall(r'\d[\d,]*(?:\.\d+)?',cell);actual=[float(x.replace(',','')) for x in actual];key=c['metric']
    assert len(actual)==len(c['values']),(table['file'],r['row_id'],key,cell,actual)
    expected=[float(f'{v:.3f}') for v in c['values']] if key!='private' else c['values'];assert actual==expected
    header='PeMS04' if table['number']!=3 else 'PeMS03'
    if key=='city2_mae':header='PeMS08' if table['number']!=3 else 'PeMS07'
    elif key not in ['city1_mae','city2_mae']:header=field[key]
    original=[float(x.replace(',','')) for x in re.findall(r'\d[\d,]*(?:\.\d+)?',source[header])]
    if key=='uplink':original=[original[0]/1000]
    assert len(original)==len(actual)
    for v,a,b in zip(c['values'],actual,original):
     if key not in ['private','uplink']:assert f'{v:.4f}'==f'{b:.4f}'
     assert abs(a-b)<= (0 if key=='private' else .000550001)
    expected_rank=c['rank'];ok=(r'\textbf{' in cell)==(expected_rank==0) and (r'\underline{' in cell)==(expected_rank==1);assert ok
    checks.append(dict(table=table['file'],row=r['row_id'],metric=key,csv_values=c['values'],latex_values=actual,results_md_values=original,passed=True));highlights.append(ok)
 return dict(passed=True,cells=len(checks),numeric_components=sum(len(z['latex_values']) for z in checks),rounding_rule='LaTeX directly rounded from CSV to 3 decimals; RESULTS independently checked at its 4 decimals; combined rounding tolerance 0.00055',checks=checks,highlight_checks=len(highlights))

def setup_plot():
 plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8.4,'axes.labelsize':8.4,'axes.titlesize':8.4,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavuserif','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'grid.linewidth':.4,'savefig.dpi':300,'figure.dpi':150,'axes.unicode_minus':False})
def clean(ax):ax.grid(axis='y',color='#dddddd',zorder=0);ax.set_axisbelow(True)
def save(fig,name,trace,annotations=None):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();bbox=fig.bbox;outside=[]
 all_tick_labels=set();drawn_tick_labels=set()
 for ax in fig.axes:
  for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
   lower,upper=sorted(limits)
   for tick in axis.get_major_ticks()+axis.get_minor_ticks():
    all_tick_labels.update([tick.label1,tick.label2])
    if lower-1e-10<=tick.get_loc()<=upper+1e-10:drawn_tick_labels.update([tick.label1,tick.label2])
 for artist in fig.findobj(Text):
  if artist in all_tick_labels and artist not in drawn_tick_labels:continue
  if artist.get_visible() and artist.get_text():
   b=artist.get_window_extent(renderer)
   if b.width>0 and b.height>0 and (b.x0<bbox.x0-2 or b.y0<bbox.y0-2 or b.x1>bbox.x1+2 or b.y1>bbox.y1+2):outside.append(artist.get_text())
 overlaps=[]
 if annotations:
  boxes=[(a.get_text(),Text.get_window_extent(a,renderer)) for a in annotations]
  for i,(a,x) in enumerate(boxes):
   for b,y in boxes[i+1:]:
    if x.overlaps(y):overlaps.append([a,b])
 for extension in ['pdf','png']:fig.savefig(HERE/'figures'/f'{name}.{extension}',dpi=300,facecolor='white')
 size=list(fig.get_size_inches());plt.close(fig)
 return dict(name=name,width_inches=size[0],height_inches=size[1],dpi=300,outside_text=outside,annotation_overlaps=overlaps,source_trace=trace)

def figure1(d):
 fig,axes=plt.subplots(1,2,figsize=(7.16,3.1));fig.subplots_adjust(left=.08,right=.985,top=.79,bottom=.22,wspace=.32);trace=[]
 for panel,(ax,family) in enumerate(zip(axes,['0408','0307'])):
  for arm in ['fedavg','specres','dynspec']:
   rr=[d['all'][core(arm,s)] for s in [73,74,75]] if family=='0408' else [next(r for r in d['t3'] if r['arm']==arm)]
   y=np.array([statistics.mean(r[m] for r in rr) for m in ['h3','h6','h12']]);sd=np.array([statistics.stdev(r[m] for r in rr) if len(rr)>1 else 0 for m in ['h3','h6','h12']]);x=np.array([15,30,60])
   ax.plot(x,y,marker={'fedavg':'s','specres':'o','dynspec':'^'}[arm],markersize=4,color=COLOR[arm],linewidth=1.5,label=NAME[arm])
   if len(rr)>1:ax.fill_between(x,y-sd,y+sd,color=COLOR[arm],alpha=.14,linewidth=0)
   trace.append(dict(panel=panel,family=family,arm=arm,n=len(rr),horizons_minutes=x.tolist(),mae=y.tolist(),sample_std=sd.tolist(),checkpoints=[r['checkpoint'] for r in rr]))
  ax.set_xticks(x,['H3\n15 min','H6\n30 min','H12\n60 min']);ax.set_xlabel('Forecast horizon');ax.set_ylabel('TEST MAE');ax.set_title('(a) PeMS04 + PeMS08' if panel==0 else '(b) PeMS03 + PeMS07',loc='left');clean(ax)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.52,.99))
 return save(fig,'fig1_horizon_scaling',dict(inputs=['test_metrics.csv','table3.csv'],transformation='0408: mean +/- sample SD over 3 optimization seeds; 0307: seed73 only',values=trace))
def figure2(d):
 fig,axes=plt.subplots(1,2,figsize=(7.16,3.2));fig.subplots_adjust(left=.08,right=.985,top=.78,bottom=.18,wspace=.32);trace=[]
 for panel,(ax,rr) in enumerate(zip(axes,[d['t2'],d['t3']])):
  arms=['local','fedavg','specres','dynspec']+(['cycle'] if panel else []);width=.75/len(arms)
  for i,arm in enumerate(arms):
   r=next(r for r in rr if r['arm']==arm);vals=[r['rich_mae'],r['scarce_mae']];ax.bar(np.arange(2)+(i-(len(arms)-1)/2)*width,vals,width=width*.94,color=COLOR[arm],edgecolor='white',linewidth=.4,label=NAME[arm],zorder=3);trace.append(dict(panel=panel,checkpoint=r['checkpoint'],arm=arm,rich_mae=vals[0],scarce_mae=vals[1]))
  ax.set_xticks([0,1],['Rich','3-day scarce']);ax.set_ylabel('TEST MAE');ax.set_ylim(0,max(z['scarce_mae'] for z in trace if z['panel']==panel)*1.12);ax.set_title(('(a) PeMS04 + PeMS08' if panel==0 else '(b) PeMS03 + PeMS07')+' (seed 73)',loc='left');clean(ax)
 handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,.99),columnspacing=1.0,handlelength=1.0)
 return save(fig,'fig2_rich_vs_scarce_tradeoff',dict(inputs=['table2.csv','table3.csv'],transformation='Both panels use matched seed73; no mixed-seed Local comparison; bars start at zero',values=trace))
def figure3(d):
 fig,ax=plt.subplots(figsize=(7.16,3.8));fig.subplots_adjust(left=.09,right=.98,top=.95,bottom=.23);rr=d['t2'];points=[dict(arm=r['arm'],private=count_values(r)[0],mae=r['mae'],checkpoint=r['checkpoint'],up_bytes=int(r['up_bytes_per_round'])) for r in rr]
 front=[p for p in points if not any(q['private']<=p['private'] and q['mae']<=p['mae'] and (q['private']<p['private'] or q['mae']<p['mae']) for q in points)];front.sort(key=lambda x:x['private']);ax.plot([p['private'] for p in front],[p['mae'] for p in front],ls='--',color='#444444',lw=1,zorder=1)
 placements={'persistence':(.03,.93),'temporal':(.03,.34),'fedprox':(.03,.61),'fedavg':(.045,.205),'specres':(.36,.19),'dynspec':(.64,.035),'fedrep':(.72,.69),'local':(.86,.37),'ditto':(.84,.52)};annotations=[]
 for p in points:
  ax.scatter(p['private'],p['mae'],s=36,marker='o' if p['arm'] not in ['specres','dynspec'] else 'D',color=COLOR[p['arm']],edgecolor='black' if p in front else 'white',linewidth=.65,zorder=4)
  annotations.append(ax.annotate(NAME[p['arm']],xy=(p['private'],p['mae']),xytext=placements[p['arm']],textcoords='axes fraction',fontsize=8.3,ha='left',va='center',arrowprops=dict(arrowstyle='-',lw=.55,color=COLOR[p['arm']]),bbox=dict(boxstyle='round,pad=.1',fc='white',ec='none',alpha=.9)))
 ax.set_xscale('symlog',linthresh=64,linscale=.5);ticks=sorted({p['private'] for p in points});ax.set_xticks(ticks,[f'{n:,}' for n in ticks],rotation=35,ha='right');ax.set_xlim(-20,max(ticks)*2.8);ys=[p['mae'] for p in points];span=max(ys)-min(ys);ax.set_ylim(min(ys)-.12*span,max(ys)+.14*span);ax.set_xlabel('Private parameters per client (symlog; zero retained)',labelpad=8);ax.set_ylabel('TEST MAE');clean(ax)
 avg=next(p for p in points if p['arm']=='fedavg');assert all(p['up_bytes']==avg['up_bytes'] for p in points if p['arm'] in ['specres','dynspec'])
 ax.text(.46,.95,'No extra uplink for SpecRes / DynSpecRes\n'+f"{avg['up_bytes']/1000:.3f} kB/round, all 8 clients",transform=ax.transAxes,va='top',fontsize=8,bbox=dict(boxstyle='round,pad=.3',fc='#f5f5f5',ec='#aaaaaa',lw=.5))
 return save(fig,'fig3_param_efficiency_pareto',dict(inputs=['table2.csv'],transformation='Exact non-dominated set on private parameters and TEST MAE; symlog has linear interval around zero; ranks use full precision',points=points,pareto_frontier=front),annotations)
def gate_values(d):
 gates=[g for g in d['gates'] if g['checkpoint'] in {core('dynspec',s) for s in [73,74,75]}|{'v5_dynspec_73'}];clients=[]
 for city in ['PEMS04','PEMS08','PEMS03','PEMS07']:
  ids=sorted({int(g['client']) for g in gates if g['city']==city})
  for cid in ids:
   rr=[g for g in gates if g['city']==city and int(g['client'])==cid];byseed=[]
   for seed in sorted({int(g['seed']) for g in rr}):
    ss=[g for g in rr if int(g['seed'])==seed];assert len(ss)==6;byseed.append(statistics.mean(abs(float(g['high_minus_low'])) for g in ss))
   clients.append(dict(city=city,client=cid,region=cid%4,cold=rr[0]['cold']=='True',n=len(byseed),mean=statistics.mean(byseed),std=statistics.stdev(byseed) if len(byseed)>1 else 0))
 heat=[];rowlabels=[];group=[]
 for city in ['PEMS04','PEMS08','PEMS03','PEMS07']:
  means={}
  for cold in [False,True]:
   rr=[g for g in gates if g['city']==city and (g['cold']=='True')==cold];heat.append([statistics.mean(abs(float(g['high_minus_low'])) for g in rr if int(g['block'])==b and int(g['order'])==k) for b in [0,1] for k in [0,1,2]]);rowlabels.append('P'+city[-2:]+(' cold' if cold else ' rich'));means['cold' if cold else 'rich']=statistics.mean(abs(float(g['high_minus_low'])) for g in rr)
  group.append(dict(city=city,rich_mean_abs=means['rich'],cold_mean_abs=means['cold'],cold_larger=means['cold']>means['rich']))
 return clients,np.array(heat),rowlabels,group
def figure4(d):
 clients,heat,labels,group=gate_values(d);fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.65),gridspec_kw=dict(width_ratios=[1.35,1]));fig.subplots_adjust(left=.075,right=.93,top=.78,bottom=.22,wspace=.46)
 for index,r in enumerate(clients):a.errorbar(index,r['mean'],yerr=r['std'] if r['n']>1 else None,fmt='^' if r['cold'] else 'o',ms=4,color='#D55E00' if r['cold'] else '#0072B2',capsize=2,elinewidth=.7)
 a.set_xticks(range(len(clients)),[str(r['region']) for r in clients]);a.set_xlim(-.8,len(clients)-.2);a.set_ylabel('Mean |high - low gate|');a.set_ylim(bottom=0);clean(a)
 for i,city in enumerate(['PeMS04','PeMS08','PeMS03','PeMS07']):
  if i:a.axvline(i*4-.5,color='#cccccc',lw=.6)
  a.text((i*4+1.5+.8)/(len(clients)+.6),-.20,city+'\n'+('3 seeds' if i<2 else 'seed 73'),transform=a.transAxes,ha='center',va='top',fontsize=8)
 a.set_title('(a) Client response on held-out TEST',loc='left',pad=27)
 mesh=b.pcolormesh(np.arange(7)-.5,np.arange(9)-.5,heat,cmap='cividis',vmin=0,vmax=float(heat.max()),shading='flat',rasterized=False);b.set_ylim(7.5,-.5);b.set_xticks(range(6),['k0','k1','k2']*2);b.set_yticks(range(8),labels);b.tick_params(axis='both',labelsize=8,length=0);b.axvline(2.5,color='white',lw=1.3);b.text(1,1.025,'b0',transform=b.get_xaxis_transform(),ha='center',fontsize=8);b.text(4,1.025,'b1',transform=b.get_xaxis_transform(),ha='center',fontsize=8);b.set_title('(b) Layer / order response',loc='left',pad=27);bar=fig.colorbar(mesh,ax=b,fraction=.048,pad=.035);bar.ax.tick_params(labelsize=8);bar.outline.set_linewidth(.4)
 fig.legend([Line2D([],[],marker='o',color='#0072B2',ls='None',ms=4),Line2D([],[],marker='^',color='#D55E00',ls='None',ms=4)],['Rich','3-day cold-start'],loc='upper center',bbox_to_anchor=(.5,.995),ncol=2,frameon=False)
 selected=[g for g in d['gates'] if g['checkpoint'] in {core('dynspec',s) for s in [73,74,75]}|{'v5_dynspec_73'}];models={(g['checkpoint'],g['client']) for g in selected};components={(g['block'],g['order']) for g in selected}
 fully_responsive=sum(all(abs(float(g['high_minus_low']))>1e-6 and float(g['gate_std'])>1e-6 for g in selected if (g['checkpoint'],g['client'])==key) for key in models)
 fig.text(.5,.012,f'{fully_responsive}/{len(models)} client-models: {len(components)}/{len(components)} responsive layer-order components',ha='center',va='bottom',fontsize=8)
 return save(fig,'fig4_gate_response_test',dict(inputs=['test_gate_diagnostics.csv'],transformation='DynSpecRes only: exclude Cycle to avoid mixing mechanisms; absolute high/low contrast per client, mean +/- sample SD for 3 seeds in 04/08; single seed in 03/07; heatmap averages within city/history and component; original TRAIN thresholds',clients=clients,heatmap=heat.tolist(),heatmap_rows=labels,group_contrasts=group,fully_responsive_client_models=fully_responsive,n_client_models=len(models),n_layer_order_components=len(components)))
def figure5(d):
 rr=[r for r in d['directions'] if r['metric']=='mae'];coreids={core(a,s) for a in ['fedavg','specres','dynspec'] for s in [73,74,75]};groups={'core':[],'baselines':[],'new_city':[],'dual':[]}
 for r in rr:
  key='dual' if r['method'].startswith('v2_dualres') else 'new_city' if r['family']=='0307' else 'core' if r['method'] in coreids and r['baseline'] in coreids else 'baselines';groups[key].append(r)
 fig,ax=plt.subplots(figsize=(3.5,3.5));fig.subplots_adjust(left=.19,right=.97,bottom=.19,top=.97);allvals=[float(r[k]) for r in rr for k in ['dev_improvement','test_improvement']];pad=(max(allvals)-min(allvals))*.1;lo=min(allvals)-pad;hi=max(allvals)+pad
 ax.plot([lo,hi],[lo,hi],ls='--',color='#999999',lw=.8,zorder=0);ax.axhline(0,color='#777777',lw=.55);ax.axvline(0,color='#777777',lw=.55)
 for key,color,marker,label in [('core','#0072B2','o','04/08 core'),('baselines','#D55E00','s','04/08 baselines'),('new_city','#009E73','D','03/07 + Cycle'),('dual','#CC79A7','^','DualRes ablation')]:
  zz=groups[key];ax.scatter([float(r['dev_improvement']) for r in zz],[float(r['test_improvement']) for r in zz],s=22,color=color,marker=marker,edgecolor='white',linewidth=.4,label=label,zorder=3)
 ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_xlabel('DEV MAE improvement');ax.set_ylabel('TEST MAE improvement');ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='none',framealpha=.97,fontsize=8,handletextpad=.3,borderpad=.2,labelspacing=.35)
 agree=sum(r['direction_agrees']=='True' for r in rr);allagree=sum(r['direction_agrees']=='True' for r in d['directions']);ax.text(.98,.03,f"MAE signs: {agree}/{len(rr)}\nAll metrics: {allagree}/{len(d['directions'])}",transform=ax.transAxes,ha='right',va='bottom',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.9));clean(ax)
 return save(fig,'fig5_dev_test_consistency',dict(inputs=['table5_dev_test_direction.csv'],transformation='All pre-specified paired MAE contrasts; positive means lower error; shared checkpoints make contrasts dependent; y=x is a reference, not a fitted regression; agreement is not evidence of no leakage',mae_agreement=agree,n_mae=len(rr),all_metric_agreement=allagree,n_all_metrics=len(d['directions']),points=[dict(method=r['method'],baseline=r['baseline'],seed=int(r['seed']),dev=float(r['dev_improvement']),test=float(r['test_improvement'])) for r in rr]))

FIGURE_CAPTIONS={
 'fig1_horizon_scaling':'Forecast-horizon scaling on frozen TEST data. (a) PeMS04 + PeMS08: mean and sample standard deviation over three optimization seeds. (b) PeMS03 + PeMS07: seed 73. Shading in (a) is sample SD, not a confidence interval.',
 'fig2_rich_vs_scarce_tradeoff':'Rich versus three-day scarce-region accuracy at matched seed 73. Both panels use single-seed frozen checkpoints, including Local. Bars start at zero. The contrast describes a quality tradeoff and does not identify a causal decomposition of local overfitting and shared-backbone drift.',
 'fig3_param_efficiency_pareto':'Private-parameter efficiency on PeMS04 + PeMS08, seed 73. The dashed frontier is computed from unrounded MAE and parameter counts. A symmetric-log axis retains zero with a linear neighborhood. Communication is the total for all eight clients; zero extra uplink means the adapters add no bytes beyond FedAvg, not zero total traffic.',
 'fig4_gate_response_test':'State-dependent gate response on held-out TEST traffic, using original TRAIN high/low thresholds. (a) Per-client mean absolute high/low difference over six layer-order components. Error bars are sample SD for three seeds in PeMS04/08; PeMS03/07 has one seed. (b) City/history-stratum averages for two spatial blocks and three Chebyshev orders. DynSpecRes only; Cycle is excluded to avoid mixing variants. Numerical response is not statistical significance or causal evidence.',
 'fig5_dev_test_consistency':'DEV versus TEST paired MAE improvements for the pre-specified frozen comparisons. Positive values indicate lower error than the comparator. The dashed diagonal is a reference, not a regression. Contrasts share checkpoints and are not independent replicates; directional agreement alone does not establish absence of data leakage.'}

def preview_source():
 lines=[r'\documentclass[journal]{IEEEtran}',r'\usepackage{booktabs,graphicx}',r'\begin{document}',r'\pagestyle{empty}']
 for i,n in enumerate(['tab1_pems0408_3seed','tab2_pems0408_baselines','tab3_pems0307_replication','tab4_dualres_ablation']):
  lines.append(r'\input{tables/'+n+'}')
  if i%2==1:lines.append(r'\clearpage')
 lines.append(r'\end{document}');(HERE/'preview.tex').write_text('\n'.join(lines)+'\n')
def compile_tex():
 candidates=sorted(Path('/mnt/c/texlive').glob('*/bin/windows/pdflatex.exe')) if Path('/mnt/c/texlive').exists() else []
 executable=shutil.which('pdflatex') or (str(candidates[-1]) if candidates else None);status=dict(available=bool(executable),compiled=False)
 if executable:
  directory=Path(executable).parent
  with (HERE/'qa/compile_stdout.txt').open('wb') as log:
   for _ in range(2):
    result=subprocess.run([executable,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-output-directory=qa','preview.tex'],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    if result.returncode:break
  status.update(exit_code=result.returncode,compiled=result.returncode==0)
  if status['compiled']:
   def tool(name):return shutil.which(name) or str(directory/(name+'.exe')) if (directory/(name+'.exe')).exists() else shutil.which(name)
   raster=tool('pdftoppm');fonts=tool('pdffonts')
   if raster:subprocess.run([raster,'-r','130','-png','qa/preview.pdf','qa/tables'],cwd=HERE,check=True,timeout=120)
   if fonts:
    with (HERE/'qa/font_report.txt').open('wb') as log:
     for p in list((HERE/'figures').glob('*.pdf'))+[HERE/'qa/preview.pdf']:
      log.write((str(p.relative_to(HERE))+'\n').encode());log.flush();subprocess.run([fonts,str(p.relative_to(HERE))],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
 js('qa/latex_status.json',status)
def readme(report):
 n=report['table_verification']['numeric_components'];g=next(f for f in report['figures'] if f['name']=='fig4_gate_response_test');larger=[r['city'] for r in g['source_trace']['group_contrasts'] if r['cold_larger']]
 lines=['# 第三篇论文冻结图表资产','', '全部表格与像素数值由build.py只读读取fedst_traffic_final_test/冻结CSV计算。JSON用于元数据/完成状态；RESULTS.md仅用于独立交叉核对。没有加载模型、原始NPZ、训练或推理；没有读取其他历史结果或改写任何输入。','',
  '## 复现与依赖','', '已用本地Python（numpy、matplotlib、Pillow）生成。完整自动入口（检测并调用本机TeX及Poppler；）为：','', '```bash', 'python -B build.py','```','',
  '`python -B build.py --check-only` 只复查已生成文件；不得编辑TeX数字来修正检查。每次重新生成会重置视觉核验状态；逐图查看后才可执行 `python -B build.py --check-only --visual-reviewed` 记录已审阅。字体为嵌入TrueType的DejaVu Serif；所有图内文字为英文，PDF保留矢量线条、面和文字，PNG为300 DPI。',
  '', '## 数字、样本与表格约定','', '四表均用IEEEtran的table*通栏、booktabs，指标与十进制kB统一三位小数；计数为整数。均值/样本标准差上下两行显示，统计重复为优化种子（ddof=1），不是客户端或城市独立重复。最佳/次佳由未舍入均值计算，分别加粗/下划线；精确同值共享名次，表4按种子分别排名，标准差不参与排名。数据完整精度来自CSV，原RESULTS保留四位小数。',
  '', '通信按全部8端每轮上行计算，1 kB=1000 bytes；不得将本方法的“零额外上行”写成“零总上行”。Local/Ditto私有参数包含整模型；Cycle的混合私有参数按CSV保留区间，效率排名用8端平均成本。',
  '', '图2两图都使用seed73，避免单种子Local与其他方法三种子均值混用。图4对04/08逐客户端以三种子聚合，03/07为单种子；仅比较同一DynSpecRes变体。稀缺端高低差并非四城普遍更大，实际仅在 '+', '.join(larger)+' 更大；其余城市按CSV如实绘制。图2不能单独证明本地过拟合与共享主干偏移的因果拆解。图5方向一致性不能证明无泄漏；防泄漏证据应另引冻结评估的访问审计。',
  '', '## LaTeX引用','', '导言区加入：','', '```latex',r'\usepackage{booktabs,graphicx}','```','']
 for m in report['tables']:
  lines+=['```latex',r'\input{paper3_assets/'+m['file']+'}','```','']
 for f in report['figures']:
  name=f['name'];environment='figure' if name=='fig5_dev_test_consistency' else 'figure*';width=r'\columnwidth' if environment=='figure' else r'\textwidth'
  lines += ['```latex',r'\begin{'+environment+'}[t]',r'\centering',r'\includegraphics[width='+width+']{paper3_assets/figures/'+name+'.pdf}',r'\caption{'+FIGURE_CAPTIONS[name]+'}',r'\label{fig:'+name.removeprefix('fig')+'}',r'\end{'+environment+'}','```','']
 lines+=['## 核验与预览','',f'自动核对 {n} 个LaTeX数字分量：TeX必须等于CSV直接三位舍入；CSV同时逐项核对RESULTS四位表示，TeX与RESULTS比较允许两者显示精度之和。排名、来源文件SHA256、PDF/PNG格式与DPI、边界检查详见verification.json。',
  '', 'IEEEtran编译状态：'+str(report['latex_compile'])+'。实际排版预览位于qa/preview.pdf及qa/tables-*.png；脚本保留编译输出与字体清单。图像检查状态：'+str(report['visual_reviewed'])+'。',
  '', '5张PDF及PNG在figures/；4个独立TeX在tables/；preview.tex仅供编译预览，不属于论文新增结果。README中的图注可直接用于论文，插入前应按目标版面尺寸复核。']
 (HERE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def finalize(report,visual):
 assert snapshot()==report['input_sha256'],'Frozen inputs changed'
 report['table_verification']=verify_tables(report['tables']);image_checks=[]
 for f in report['figures']:
  png=HERE/'figures'/(f['name']+'.png');pdf=png.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF-')
  with Image.open(png) as im:
   dpi=im.info.get('dpi');assert dpi and all(abs(x-300)<.2 for x in dpi);assert im.width>=1000 and im.height>=900
   image_checks.append(dict(file=str(png.relative_to(HERE)),pixels=list(im.size),dpi=list(dpi),format=im.format))
 report['image_checks']=image_checks;report['visual_reviewed']=visual or report.get('visual_reviewed',False)
 status=HERE/'qa/latex_status.json';report['latex_compile']=json.loads(status.read_text(encoding='utf-8-sig')) if status.exists() else dict(available=None,compiled=False,status='not_yet_run')
 logfile=HERE/'qa/preview.log';log=logfile.read_text(errors='replace') if logfile.exists() else '';report['latex_overfull_hboxes']=re.findall(r'Overfull \\hbox[^\n]*',log);report['latex_overfull_vboxes']=re.findall(r'Overfull \\vbox[^\n]*',log)
 fontfile=HERE/'qa/font_report.txt';font=fontfile.read_text(errors='replace') if fontfile.exists() else '';report['pdf_font_type3_detected']='Type 3' in font if font else None
 embedding=re.findall(r'\s+(yes|no)\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',font,re.M);report['pdf_fonts_all_embedded']=bool(embedding) and all(e=='yes' for e in embedding);report['pdf_font_records_checked']=len(embedding)
 report['input_files_unchanged']=True;report['automatic_pass']=not any(f['outside_text'] or f['annotation_overlaps'] for f in report['figures']) and not report['latex_overfull_hboxes'] and not report['latex_overfull_vboxes'] and report['pdf_font_type3_detected'] is not True and report['pdf_fonts_all_embedded']
 report['publication_qa_pass']=report['automatic_pass'] and report['visual_reviewed'] and report['latex_compile'].get('compiled',False)
 readme(report)
 report['outputs_sha256']={str(p.relative_to(HERE)):sha(p) for folder in ['tables','figures'] for p in sorted((HERE/folder).iterdir()) if p.is_file()}
 report['generator_sha256']=sha(HERE/'build.py');report['expert_contract']=dict(contract_version='1.0',expert_skill='sci-skills-scientific-figures',project_id=None,paper_family=None,stage_id=None,task_id=None,task_status='COMPLETE' if report['publication_qa_pass'] else 'PROVISIONAL',inputs_reviewed=list(report['input_sha256']),outputs=list(report['outputs_sha256']),evidence_status=['VERIFIED_USER_MATERIAL','EXECUTED_LOCAL'],assumptions=['Optimization seeds are statistical replicates; paired contrasts share checkpoints.'],author_input_needed=[],manual_actions=[],quality_checks=['CSV to TeX to RESULTS numeric checks','Frozen input SHA256 before/after','PDF and PNG 300DPI','IEEEtran compilation','Final-size visual review'],conflicts=[],conflict_resolution_status='NOT_REQUIRED',merge_permission='orchestrator_only',recommended_next_action='Review assets at final manuscript size before insertion.',stage_acceptance_recommendation='PASS_CANDIDATE' if report['publication_qa_pass'] else 'REPAIR')
 js('verification.json',report);print(json.dumps(dict(automatic_pass=report['automatic_pass'],publication_qa_pass=report['publication_qa_pass'],numeric_components=report['table_verification']['numeric_components'],out_of_canvas={f['name']:f['outside_text'] for f in report['figures'] if f['outside_text']},annotation_overlaps={f['name']:f['annotation_overlaps'] for f in report['figures'] if f['annotation_overlaps']},latex_compile=report['latex_compile'],overfull_hboxes=report['latex_overfull_hboxes']),ensure_ascii=False))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');parser.add_argument('--visual-reviewed',action='store_true');args=parser.parse_args()
 for name in ['tables','figures','qa']:(HERE/name).mkdir(exist_ok=True)
 if args.check_only:report=json.loads((HERE/'verification.json').read_text());finalize(report,args.visual_reviewed);return
 started=time.perf_counter();before=snapshot();d=load();tables=build_tables(d);check=verify_tables(tables);setup_plot();figures=[f(d) for f in [figure1,figure2,figure3,figure4,figure5]];preview_source();compile_tex()
 report=dict(schema_version=1,figure_type='RESULT',readiness='RENDER_READY',input_directory=str(SOURCE),input_sha256=before,tables=tables,table_verification=check,figures=figures,software=dict(python=__import__('sys').version,numpy=np.__version__,matplotlib=matplotlib.__version__),execution_seconds=time.perf_counter()-started,visual_reviewed=False,latex_compile=dict(compiled=False))
 finalize(report,args.visual_reviewed)
if __name__=='__main__':main()
