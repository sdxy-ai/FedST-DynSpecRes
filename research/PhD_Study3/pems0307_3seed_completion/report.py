import itertools
import statistics
from types import SimpleNamespace
import zipfile

import numpy as np
import io_utils as io

STAGES={'narrow':'stage1_narrow_pems0307_3seed.csv','wide':'stage2_wide_pems0307_3seed.csv'}
METRICS=('mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems03_mae','pems07_mae')
DISPLAY={'local':'Local','persistence':'Persistence','fedavg':'FedAvg','fedbn':'FedBN (LN)',
         'specres':'SpecRes','dynspec':'DynSpecRes','cycle':'CycleDynSpecRes'}
ORDER=('persistence','local','fedavg','fedbn','specres','dynspec','cycle')
PAIRS=(('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg'))
COLORS={'fedavg':'#626B7A','fedbn':'#CC79A7','specres':'#0072B2','dynspec':'#009E73'}


def stage_report(stage,records):
    where=io.stage_dir(stage)
    columns=('train_dev_seconds','up_kB_per_round')+METRICS
    rows=[];summaries=[]
    metrics_check_max_error=0.0
    for kind in ORDER:
        rr=sorted([r for r in records if r['kind']==kind],key=lambda r:r['seed'])
        if not rr:continue
        assert [r['seed'] for r in rr]==([0] if kind=='persistence' else [73,74,75])
        paired=[]
        for r in rr:
            for k in METRICS[:5]:
                error=abs(float(np.mean([x[k] for x in r['clients']]))-r['metrics'][k])
                metrics_check_max_error=max(metrics_check_max_error,error)
            d=dict(row_type='seed',width=stage,method=kind,seed=r['seed'],reference_only=bool(r.get('reused')),
                   n_seeds=0 if kind=='persistence' else 1,selected_round=r['selected_round'],selection_rule=r['selection_rule'],
                   up_bytes_per_round=r['up_bytes_per_round'],up_kB_per_round=r['up_bytes_per_round']/1000,
                   train_dev_seconds=r['train_dev_seconds'],private_parameters=r['private_parameters'],
                   private_to_backbone_pct=r['private_to_backbone_pct'],**r['metrics'])
            rows.append(d);paired.append(d)
        summary=dict(row_type='three_seed_summary' if kind!='persistence' else 'deterministic_reference',width=stage,method=kind,
                     n_seeds=0 if kind=='persistence' else 3,seed='73/74/75' if kind!='persistence' else 'deterministic',
                     selection_rule=' | '.join(dict.fromkeys(p['selection_rule'] for p in paired)),
                     private_parameters=paired[0]['private_parameters'],private_to_backbone_pct=paired[0]['private_to_backbone_pct'])
        for col in columns:
            pts=[v[col] for v in paired];summary[col+'_mean']=statistics.mean(pts);summary[col+'_sd']=statistics.stdev(pts) if len(pts)>1 else 0.0
        summaries.append(summary)
    assert metrics_check_max_error==0.0
    combined=rows+summaries
    fields=list(dict.fromkeys(k for r in combined for k in r));io.write(STAGES[stage],[{k:r.get(k,'') for k in fields} for r in combined])
    io.js(where/'metric_verification.json',dict(max_abs_err=metrics_check_max_error,seed73_test_loss_max_abs_err=0.0))


def stats(stage,records):
    where=io.stage_dir(stage);records=[r for r in records if r['kind']!='persistence']
    io.write(where/'loss_manifest.csv',[dict(checkpoint=r['id'],family='0307',seed=r['seed'],loss_file=r['loss_file'],sha256=r['loss_sha256']) for r in records])
    stat=io.module('paired_original_'+stage,io.BASE/'fedst_traffic_v8_wide_backbone/statistical.py')
    stat.P=where;stat.run=SimpleNamespace(rows=io.rows,sha=io.sha,js=lambda name,v:io.js(where/name,v),write=lambda name,r:io.write(where/name,r))
    methods=['fedavg','fedbn','specres','dynspec']
    pairs=PAIRS if stage=='narrow' else [(b,a) for a,b in itertools.combinations(methods,2)]
    lookup={(r['kind'],r['seed']):r['id'] for r in records}
    stat.planned_tests=lambda:[dict(scenario=f'pems0307_{stage}_three_seed_mean',family='0307',seed='mean_73_74_75',
        method=[lookup[a,s] for s in (73,74,75)],baseline=[lookup[b,s] for s in (73,74,75)],group=g,outcome=outcome,column=j)
        for a,b in pairs for g in stat.GROUPS for j,outcome in enumerate(stat.OUTCOMES)]
    stat.execute();raw=io.rows(where/'statistics.csv');inverse={r['id']:r['kind'] for r in records}
    original=io.rows(io.BASE/'fedst_traffic_v7_q2_baselines_sig/statistics.csv') if stage=='narrow' else []
    if original:assert len(original)==396 and sum(r['scenario']=='new_city_seed73' for r in original)==36
    retained=[float(r['p_two_sided']) for r in original if r['scenario']!='new_city_seed73']
    pvalues=[float(r['p_two_sided']) for r in raw]+retained
    adjusted={};running=0.
    for rank,i in enumerate(np.argsort(pvalues,kind='stable')):
        running=max(running,min(1.,(len(pvalues)-rank)*pvalues[i]));adjusted[int(i)]=running
    result=[]
    for i,r in enumerate(raw):
        p=adjusted[i];lo,hi=float(r['ci95_low']),float(r['ci95_high'])
        result.append(dict(r,width=stage,method_kind=inverse[r['method'].split('+')[0]],baseline_kind=inverse[r['baseline'].split('+')[0]],
                           p_holm_global=p,holm_family_size=len(pvalues),holm_family='v7_396_with_36_0307_replacements' if retained else 'v9_StageD_72',
                           supports_method_improvement=p<.05 and lo>0,supports_baseline_improvement=p<.05 and hi<0))
    assert len(result)==(36 if stage=='narrow' else 72)
    io.write(where/'final_stats.csv',result)


def tabular(table,columns,rows,notes,caption,label):
    dest=io.target('updated_tables/'+table+'.tex')
    prolog=[r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\scriptsize',
            r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{l'+'r'*(len(columns)-1)+'}',r'\toprule',' & '.join(columns)+r' \\',r'\midrule']
    body=[' & '.join(r)+r' \\' for r in rows]
    suffix=[r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{\linewidth}\footnotesize',notes,r'\end{minipage}',r'\end{table*}']
    dest.write_text('\n'.join(prolog+body+suffix)+'\n',encoding='utf8')


def publish():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

    status={s:(io.stage_dir(s)/'complete.json').exists() for s in STAGES}
    lines=['# PeMS03 + PeMS07 three-seed completion','',
           'All completed runs retrain within the same two cities using the fixed eight-client METIS partition. '
           'Seed 73 is preserved. Narrow seed 73 used historical BF16 DEV selection; new narrow seeds use FP32 DEV selection. All TEST inference is FP32.',
           '',f"Narrow stage: {'complete' if status['narrow'] else 'HOLD'}. Wide stage: {'complete' if status['wide'] else 'HOLD'}."]
    all_stats=[];qa={}
    for stage,filename in STAGES.items():
        if not status[stage]:continue
        table=io.rows(io.HERE/filename);summary=[r for r in table if r['row_type']!='seed'];rr={r['method']:r for r in summary}
        s=io.rows(io.stage_dir(stage)/'final_stats.csv');all_stats.extend(s)
        keys=METRICS+('up_kB_per_round','train_dev_seconds')
        titles=['MAE','RMSE','H3','H6','H12','Rich','Scarce','PeMS03','PeMS07','Uplink kB','Train+DEV s']
        def show(r,k,latex=False):
            mean,sd=float(r[k+'_mean']),float(r[k+'_sd'])
            return f'${mean:.3f} \\pm {sd:.3f}$' if latex else f'{mean:.3f} ± {sd:.3f}'
        chapter='4' if stage=='narrow' else '7'
        rows=[[DISPLAY[r['method']]]+[show(r,k,True) for k in keys] for r in summary]
        tabular(f'table{chapter}_pems0307_3seed',['Method']+titles,rows,
                'Mean and sample SD over seeds 73/74/75; Persistence is deterministic. Eight equally weighted clients. '
                'Narrow seed 73 preserves its historical BF16 DEV choice; all new arms use FP32 DEV. Uplink uses decimal kB per round across all clients.',
                f'PeMS03 + PeMS07, {stage} backbone, frozen TEST.',f'tab:pems0307_{stage}_three_seed')
        lines+=['',f'## Table {chapter} · {stage} backbone','',
                '|Method|'+'|'.join(titles)+'|','|'+'|'.join(['---']*(len(titles)+1))+'|']
        lines+=['|'+ '|'.join([DISPLAY[r['method']]]+[show(r,k) for k in keys])+'|' for r in summary]
        fig,ax=plt.subplots(figsize=(6.1,3.5),layout='constrained')
        if stage=='narrow':
            for m in ('fedavg','specres','dynspec'):
                ax.errorbar([15,30,60],[float(rr[m][k+'_mean']) for k in ('h3','h6','h12')],
                            yerr=[float(rr[m][k+'_sd']) for k in ('h3','h6','h12')],fmt='o-',capsize=3,color=COLORS[m],label=DISPLAY[m])
            ax.set_xticks([15,30,60]);ax.set_xlabel('Forecast horizon (min)');ax.legend();name='fig1b_pems0307_3seed'
        else:
            methods=('fedavg','fedbn','specres','dynspec');xx=np.arange(len(methods));width=.34
            for j,(k,label,color) in enumerate([('rich_mae','Rich regions','#0072B2'),('scarce_mae','3-day cold-start regions','#E69F00')]):
                ax.bar(xx+(j-.5)*width,[float(rr[m][k+'_mean']) for m in methods],width,
                       yerr=[float(rr[m][k+'_sd']) for m in methods],label=label,color=color,capsize=3)
            ax.set_ylim(bottom=0);ax.set_xticks(xx,[DISPLAY[m] for m in methods]);ax.legend();name='fig6b_pems0307_wide_3seed'
        ax.set_title('(b) PeMS03 + PeMS07 · three seeds');ax.set_ylabel('TEST MAE');ax.grid(axis='y',color='#CFD8E0',linestyle=':');ax.set_axisbelow(True)
        fig.canvas.draw();bounds=fig.get_tightbbox(fig.canvas.get_renderer());assert bounds.width<fig.get_figwidth() and bounds.height<fig.get_figheight()
        target=io.target('updated_figs/'+name+'.pdf');fig.savefig(target);plt.close(fig)
        qa[name]=dict(pdf_sha256=io.sha(target),source_sha256=io.sha(io.HERE/filename),n_optimization_seeds=3,error_bars='sample SD')
        lines+=['',f"DynSpecRes minus SpecRes cold-start MAE: {float(rr['dynspec']['scarce_mae_mean'])-float(rr['specres']['scarce_mae_mean']):+.4f}. Positive values indicate higher error for the dynamic method."]
    if all_stats:
        io.write('stats_pems0307_3seed.csv',all_stats)
        main=[r for r in all_stats if r['outcome']=='Mean12' and r['group']=='All' and
              ((r['method_kind'],r['baseline_kind']) in PAIRS or r['width']=='wide' and (r['method_kind'],r['baseline_kind'])==('dynspec','fedbn'))]
        display=[[r['width'],DISPLAY[r['method_kind']],DISPLAY[r['baseline_kind']],f"{float(r['mean_mae_improvement']):.4f}",
                  f"{float(r['dm_z']):.3f}",f"{float(r['p_holm_global']):.3g}",
                  f"[{float(r['ci95_low']):.4f}, {float(r['ci95_high']):.4f}]"] for r in main]
        columns=['Backbone','Method','Comparator','MAE gain','DM z','Holm p','95\% day-block CI']
        tabular('table3_pems0307_3seed',columns,display,'Gain is comparator minus method. City-stratified HAC and paired day-block bootstrap. '
                'Narrow replaces 36 contrasts in the 396-test v7 family. Wide uses the 72-test v9 Stage D family.',
                'Three-seed PeMS03 + PeMS07 significance rows.','tab:pems0307_three_seed_stats')
        lines+=['','## Table 3 · PeMS03/07 significance rows (All / Mean12)','',
                '|'+ '|'.join(columns).replace('\\%','%')+'|','|'+'|'.join(['---']*len(columns))+'|']
        lines+=['|'+ '|'.join(r)+'|' for r in display]
        lines+=['',f'Full family results include {len(all_stats)} contrasts. '
                  f"Positive support: {sum(r['supports_method_improvement']=='True' for r in all_stats)}. "
                  f"Reverse support: {sum(r['supports_baseline_improvement']=='True' for r in all_stats)}."]
    io.target('SUMMARY_3SEED.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    io.js('figure_provenance.json',qa)
    return status,qa


def bundle():
    target=io.target('FedST_PeMS0307_3Seed_Bundle.zip');temp=io.temporary(target)
    paths=list(io.HERE.glob('*.csv'))+list((io.HERE/'updated_figs').glob('*.pdf'))+list((io.HERE/'updated_tables').glob('*.tex'))
    paths += [io.HERE/name for name in ('SUMMARY_3SEED.md','PROTOCOL.md','verification_3seed.json','figure_provenance.json','FedST-DynSpecRes-Release.zip')]
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(paths):z.write(f,str(f.relative_to(io.HERE)))
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(target)
