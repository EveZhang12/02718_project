"""Render English scientific figures from the proposal-aligned result tables."""
from pathlib import Path
import json
import sys
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
CORE=ROOT/'results/core'
EXP=ROOT/'results/exploratory'
COLORS={'model1':'#738497','model2':'#087E8B','model3':'#D56A36','drug_mean':'#9A9A9A'}
LABELS={'model1':'Ridge','model2':'Fingerprint MLP','model3':'Molecular GNN','drug_mean':'Drug mean'}
CONTEXTS=['gdsc2_test','ctrp_heldout','ctrp_natural']
TITLES=['GDSC2 held-out cells','CTRPv2 held-out shared cells','CTRPv2 naturally new cells']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'svg.fonttype':'none','figure.dpi':120,'savefig.dpi':220,'axes.titleweight':'bold'})
CAPTIONS={}


def save(fig,name,caption):
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig);CAPTIONS[name]=caption


def main():
    summary=pd.read_csv(CORE/'metrics_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for j,(context,title) in enumerate(zip(CONTEXTS,TITLES)):
        s=summary.loc[summary.context.eq(context)&summary.aggregation.eq('per_drug_macro')]
        for i,metric in enumerate(['rmse','spearman']):
            ax=axes[i,j]
            for x,m in enumerate(COLORS):
                r=s.loc[s.method.eq(m)].iloc[0]
                if pd.isna(r[metric]):continue
                ci=ast.literal_eval(r[metric+'_ci95'])
                ax.errorbar(x,r[metric],yerr=[[r[metric]-ci[0]],[ci[1]-r[metric]]],fmt='o',color=COLORS[m],capsize=4,ms=7)
            ax.set_xticks(range(4),[LABELS[m] for m in COLORS],rotation=23,ha='right')
            ax.set_ylabel('Per-drug macro '+('RMSE' if i==0 else 'Spearman rho'))
            if i==0:ax.set_title(title+f'\n{int(s.iloc[0].n_drugs)} drugs')
            ax.grid(axis='y',alpha=.18)
    save(fig,'01_primary_performance','Per-drug macro metrics with 95% paired cell-bootstrap intervals (1,000 replicates). Panels contain different drug sets. Drug-mean within-drug Spearman is undefined.')
    fig,axes=plt.subplots(1,3,figsize=(13,8),layout='constrained')
    for ax,context,title in zip(axes,CONTEXTS,TITLES):
        t=pd.read_csv(CORE/context/'per_drug_paired_intervals.csv')
        t=t.loc[t['first'].eq('model2')&t['second'].eq('model3')].sort_values('rmse_difference')
        y=np.arange(len(t));x=t.rmse_difference.to_numpy()
        lo=t.rmse_difference_ci_lower.to_numpy();hi=t.rmse_difference_ci_upper.to_numpy()
        ax.hlines(y,lo,hi,color='#A6B5BC',lw=.7)
        ax.scatter(x,y,s=8,color=np.where(x<0,COLORS['model2'],COLORS['model3']))
        ax.axvline(0,color='black',lw=.8);ax.set_title(title);ax.set_xlabel('RMSE: MLP - GNN')
        ax.set_yticks([]);ax.set_ylabel(f'{len(t)} drugs, sorted by difference')
    save(fig,'02_all_drug_differences','Every eligible drug is shown. Negative RMSE differences favor the fingerprint MLP. Intervals are marginal 95% paired cell-bootstrap intervals, not simultaneous significance bands.')
    drug_wins=pd.read_csv(EXP/'per_drug_wins.csv')
    cell_metrics=pd.read_csv(EXP/'per_cell_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,frame,unit in [(axes[0],drug_wins,'Drugs'),(axes[1],cell_metrics.groupby(['context','best_model_rmse']).size().rename('n_drugs').reset_index(),'Cell lines')]:
        bottom=np.zeros(3)
        for m in list(COLORS)[:3]:
            values=[frame.loc[frame.context.eq(c)&frame.best_model_rmse.eq(m),'n_drugs'].sum() for c in CONTEXTS]
            ax.bar(np.arange(3),values,bottom=bottom,label=LABELS[m],color=COLORS[m])
            for x,v,b in zip(range(3),values,bottom):
                if v:ax.text(x,b+v/2,str(int(v)),ha='center',va='center',color='white')
            bottom+=values
        ax.set_xticks(range(3),['GDSC2','CTRPv2 shared','CTRPv2 new']);ax.set_ylabel(unit);ax.set_title('Lowest-RMSE model by '+unit.lower())
    axes[1].legend(loc='upper left',bbox_to_anchor=(1,1))
    save(fig,'03_model_heterogeneity','Counts of the lowest observed RMSE among three models. These are descriptive winners, not statistically significant wins. Cell-level drug panels vary; each cell has at least ten eligible drugs.')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,metric in zip(axes,['rmse','spearman']):
        for m in list(COLORS)[:3]:
            vals=[summary.loc[summary.context.eq(c)&summary.aggregation.eq('per_drug_macro')&summary.method.eq(m),metric].iloc[0] for c in ['matched_gdsc2','matched_ctrp']]
            ax.plot([0,1],vals,'o-',color=COLORS[m],label=LABELS[m])
        ax.set_xticks([0,1],['GDSC2 labels','CTRPv2 labels']);ax.set_ylabel('Macro '+metric.upper());ax.set_title('Identical 2,298 pairs / 41 drugs')
        ax.grid(axis='y',alpha=.2)
    axes[1].legend()
    save(fig,'04_matched_transfer','Predictions and features are identical across screens on the same 2,298 pairs. Increased RMSE is supported by the joint corrected tests; a consistent change in ranking correlation is not supported.')
    controls_path=ROOT/'results/new_analysis/retrained_control_metrics.csv'
    controls=pd.read_csv(controls_path) if controls_path.exists() else pd.read_csv(EXP/'expression_controls_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,c,title in zip(axes,CONTEXTS,TITLES):
        for x,v in enumerate(['full','drug_only','shuffled']):
            a=controls.loc[controls.context.eq(c)&controls.variant.eq(v),'macro_rmse'].to_numpy()
            if not len(a):continue
            ax.scatter(np.full(len(a),x)+np.linspace(-.07,.07,len(a)),a,color=['#087E8B','#9A9A9A','#925EA8'][x],s=40)
            ax.plot([x-.18,x+.18],[a.mean(),a.mean()],color='black',lw=1)
        ax.set_xticks([0,1,2],['Full\n3 seeds','Drug only\n3 seeds','Shuffled\n1 seed']);ax.set_title(title);ax.set_ylabel('Per-drug macro RMSE')
    save(fig,'05_expression_controls','Each dot is one full-data training seed. Full-expression and drug-only models use seeds 718/1718/2718. The additional shuffled-profile model uses seed 718 and one fixed evaluation permutation; it is a post-hoc supplement.')
    tissue=pd.read_csv(EXP/'tissue_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,6),layout='constrained')
    for ax,c,title in zip(axes,CONTEXTS,TITLES):
        g=tissue.loc[tissue.context.eq(c)].sort_values('model2_mean_skill')
        y=np.arange(len(g))
        for shift,m in zip([-.2,0,.2],list(COLORS)[:3]):
            x=g[m+'_mean_skill'].to_numpy();lo=g[m+'_skill_ci_lower'].to_numpy();hi=g[m+'_skill_ci_upper'].to_numpy()
            ax.errorbar(x,y+shift,xerr=[x-lo,hi-x],fmt='o',ms=4,capsize=2,color=COLORS[m],label=LABELS[m])
        ax.set_yticks(y,[f'{r.tissue} (n={r.n_cells})' for _,r in g.iterrows()],fontsize=8)
        ax.axvline(0,color='gray',lw=.7);ax.set_title(title);ax.set_xlabel('Mean per-cell MSE skill vs drug mean')
    save(fig,'06_tissue_heterogeneity','MSE skill = 1 - model MSE / training-drug-mean MSE, calculated per cell and then averaged. Tissues require at least ten cells; intervals resample cells. Drug coverage and lineage are confounded, so this is exploratory.')
    p=pd.read_csv(EXP/'matched_pathway_transfer.csv')
    names=p.loc[p.method.eq('model2')].sort_values('rmse_increase').pathway.tolist()
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for shift,m in zip([-.2,0,.2],list(COLORS)[:3]):
        g=p.loc[p.method.eq(m)].set_index('pathway').loc[names]
        ci=np.array([ast.literal_eval(v) for v in g.rmse_increase_ci95])
        x=g.rmse_increase.to_numpy()
        ax.errorbar(x,np.arange(len(g))+shift,xerr=[x-ci[:,0],ci[:,1]-x],fmt='o',capsize=3,color=COLORS[m],label=LABELS[m])
    counts=p.loc[p.method.eq('model2')].set_index('pathway').n_drugs
    ax.set_yticks(range(len(names)),[f'{n} ({counts[n]} drugs)' for n in names]);ax.axvline(0,color='gray',lw=.8)
    ax.set_xlabel('Matched macro RMSE: CTRPv2 - GDSC2');ax.set_title('Drug-class transfer on identical pairs');ax.legend()
    save(fig,'07_drug_class_transfer','Only annotated classes with at least three matched drugs are displayed. Intervals resample matched cells, not drugs. Class ordering is descriptive and does not establish a population-wide class ranking.')
    t=pd.read_csv(EXP/'interaction_rectangle_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,screen in zip(axes,['gdsc','ctrp']):
        s=t.loc[t.screen.eq(screen)]
        for x,m in enumerate(list(COLORS)[:3]):
            r=s.loc[s.method.eq(m)].iloc[0]
            ax.bar(x,r.mse_skill_vs_zero_interaction,color=COLORS[m])
        ax.set_xticks(range(3),[LABELS[m] for m in list(COLORS)[:3]],rotation=15)
        ax.set_title('GDSC2' if screen=='gdsc' else 'CTRPv2');ax.set_ylabel('Four-pair interaction MSE skill');ax.axhline(0,color='gray',lw=.7)
    save(fig,'08_interaction_diagnostics','Four-pair differencing removes additive cell and drug main effects. Neural interaction prediction is weaker on CTRPv2; its marginal MSE-difference intervals include zero externally. The additive ridge model has zero interaction by construction.')
    (OUT/'captions.json').write_text(json.dumps(CAPTIONS,indent=2)+'\n',encoding='utf-8')
    print(f'Generated {len(CAPTIONS)} figure pairs.')


if __name__=='__main__':
    main()
