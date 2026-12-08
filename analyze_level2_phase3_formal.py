"""Frozen-plan Phase3 statistics and plots. Never imports or calls a model.

--compute resumes per-Tweet random checkpoints; --report runs frozen statistics
after all245 Tweets are complete. Refuses overwriting final tables/summary.
"""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np
from scipy import stats

from level2_phase3_protocol import ROOT,OUT,LEVEL1,PILOT,PHASE2,LABEL,CATS,EXPECTED,PLAN
from run_level2_phase1_pairs import require,sha,read_csv,write_json,verify_level1
from analyze_level2_phase2_joint_faithfulness import rho,pair_sums,structured_random,describe

B=10000


def write_csv(path,rows):
    require(bool(rows),'No silent empty CSV')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def peak_bytes():
    x=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return x if sys.platform=='darwin' else x*1024


def verify_plan():
    manifest=json.loads((OUT/'manifest.json').read_text());p=json.loads((OUT/'analysis_plan.json').read_text())
    require(sha(OUT/'analysis_plan.json')==manifest['analysis_plan_sha256'],'Analysis plan altered')
    for k,v in PLAN.items():require(p[k]==v,'Protocol no longer equals frozen plan')
    for name,h in manifest['source_code_sha256'].items():require(sha(ROOT/name)==h,'Validated source changed: '+name)
    for name,h in manifest['protected_prior_sha256'].items():require(sha(ROOT/name)==h,'Prior research changed: '+name)
    return manifest


def compute():
    m=verify_plan();require(len(list((OUT/'tweet_checkpoints').glob('*.json')))==245,'Joint inference incomplete')
    code_path=OUT/'analysis_implementation.json'
    if code_path.exists():require(json.loads(code_path.read_text())['analyzer_sha256']==sha(Path(__file__)),'Analyzer changed after analysis began')
    else:write_json(code_path,{'analyzer_sha256':sha(Path(__file__)),'frozen_before_F2_results':True,'plan_sha256':sha(OUT/'analysis_plan.json')})
    t0=time.perf_counter();new=0;reused=0
    for s in m['sample']:
        idx=s['test_index'];dest=OUT/f'random_checkpoints/{idx}.json';path=OUT/f'pairs/{idx}.jsonl'
        cp=json.loads((OUT/f'tweet_checkpoints/{idx}.json').read_text());require(cp['pairs_sha256']==sha(path),'Pair checkpoint hash differs')
        if dest.exists():
            saved=json.loads(dest.read_text());require(saved['pairs_sha256']==sha(path),'Random checkpoint pair mismatch')
            if saved['random_scores_sha256'] is not None:require(sha(OUT/f'random_distributions/{idx}.csv')==saved['random_scores_sha256'],'Random scores changed')
            reused+=1;continue
        started=time.perf_counter();inp=json.loads((OUT/f'inputs/{idx}.json').read_text());d=inp['level1'];singles=inp['single_mask_records']
        require(json.loads((LEVEL1/f'checkpoints/{idx}.json').read_text())==d,'Level1 checkpoint differs')
        verify_level1(d,singles)
        for p,h in inp['source_sha256'].items():require(sha(ROOT/p)==h,'Source hash differs')
        records=[json.loads(x) for x in path.read_text().splitlines()]
        a=np.asarray(d['word_attributions'],float);e=np.asarray(d['masking_logit_differences'],float)
        pairs=np.asarray(list(itertools.combinations(range(len(a)),2)),int)
        require(len(records)==len(pairs)==s['planned_pair_queries'],'Pair coverage differs')
        f1,reason1=rho(a,e);require(reason1 is None and abs(f1-d['faithfulness_spearman'])<1e-12,'F1 Level1 mismatch')
        joint=np.asarray([r['delta_ij'] for r in records],float);sums=pair_sums(a,pairs)
        for r,(i,j) in zip(records,pairs):
            require((r['unit_i_index'],r['unit_j_index'])==(int(i),int(j)),'Pair identity mismatch')
            require(r['tweet_index']==idx and r['tweet_text']==d['tweet_text'] and r['irony_category']==d['current_label'],'Record metadata mismatch')
            require(r['lig_i']==a[i] and r['lig_j']==a[j] and r['delta_i']==e[i] and r['delta_j']==e[j],'Signed reuse mismatch')
            require(math.isfinite(r['joint_masked_logit']) and abs(r['delta_ij']-(r['original_logit']-r['joint_masked_logit']))<1e-12,'Joint sign/value mismatch')
        f2,reason=rho(sums,joint)
        orders,scores,rerr=structured_random(a,pairs,joint,idx)
        require(reason==rerr,'F2/random validity mismatch')
        randomsha=None;maxgap=None
        if f2 is not None:
            require(abs(f2-float(stats.spearmanr(sums,joint).statistic))<1e-12,'Actual Spearman differs from scipy')
            maxgap=0.
            for k in [0,1,4999,9999]:
                av=a[orders[k]]
                value=float(stats.spearmanr([av[i]+av[j] for i,j in pairs],joint).statistic)
                maxgap=max(maxgap,abs(value-scores[k]))
            require(maxgap<1e-12,'Random score differs from independent scipy')
            scorepath=OUT/f'random_distributions/{idx}.csv'
            require(not scorepath.exists(),'Uncheckpointed random score file exists; report rather than overwrite')
            write_csv(scorepath,[{'iteration_0based':k,'random_F2':float(v)} for k,v in enumerate(scores)])
            randomsha=sha(scorepath);rd=describe(scores)
            pos={'proportion_random_ge_F2':float(np.mean(scores>=f2)),
                 'proportion_random_lt_F2':float(np.mean(scores<f2)),
                 'proportion_random_le_F2':float(np.mean(scores<=f2))}
        else:
            rd={key:None for key in ['mean','median','sd','p025','p975','min','max']}
            pos={key:None for key in ['proportion_random_ge_F2','proportion_random_lt_F2','proportion_random_le_F2']}
        result={'test_index':idx,'tweet_text':d['tweet_text'],'current_label':d['current_label'],'unit_count':len(a),'pair_count':len(pairs),
                'mapping_valid':d['mapping_valid'],'strict_residual_pass':d['strict_residual_pass'],'absolute_delta':d['run']['absolute_delta'],
                'relative_delta':d['run']['relative_delta'],'denominator_warning':d['denominator_warning'],'near_zero_logit_difference':d['near_zero_logit_difference'],
                'boundary_approximation':d['boundary_approximation'],'F1':d['faithfulness_spearman'],'F1_recomputed_gap':abs(f1-d['faithfulness_spearman']),
                'F2':f2,'D':f2-d['faithfulness_spearman'] if f2 is not None else None,'metric_reason':reason,
                **{'random_'+key:rd[key] for key in ['mean','median','sd','p025','p975','min','max']},**pos,
                'F2_minus_random_mean':f2-rd['mean'] if f2 is not None else None,'random_seed':20261127,'random_stream_index':idx,
                'random_permutations':len(scores) if scores is not None else 0,'random_scores_sha256':randomsha,'pairs_sha256':sha(path),
                'random_scipy_maxgap':maxgap,'analysis_seconds':time.perf_counter()-started}
        write_json(dest,result);new+=1
        print(f'F2/random complete {new+reused}/245 index={idx}',flush=True)
        del orders,scores,records
    write_json(OUT/f'random_session_{len(list(OUT.glob("random_session_*.json")))+1:03d}.json',
               {'new_Tweets':new,'reused_Tweets':reused,'seconds':time.perf_counter()-t0,'peak_rss_bytes':peak_bytes(),'model_queries':0})


def holm(p):
    a=np.asarray(p,float);order=np.argsort(a,kind='stable')
    result=np.empty(len(a));result[order]=np.minimum(1,np.maximum.accumulate(a[order]*(len(a)-np.arange(len(a)))))
    return result


def adjust(rows,family):
    corrected=holm([r['p_raw'] if r['p_raw'] is not None else 1. for r in rows])
    for r,p in zip(rows,corrected):r.update(p_holm=float(p) if r['p_raw'] is not None else None,p_family=family)


def rng_for(key):
    text=json.dumps(key,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    number=int.from_bytes(hashlib.sha256(text).digest()[:8],'little')
    return np.random.default_rng(np.random.SeedSequence([20261127,number&0xffffffff,number>>32]))


def ci(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return (float(np.quantile(a,.025)),float(np.quantile(a,.975)),len(a)) if len(a) else (None,None,0)


def biserial(d):
    d=np.asarray(d,float);nz=d[d!=0]
    if not len(nz):return None
    ranks=stats.rankdata(abs(nz),method='average')
    return float((ranks*np.sign(nz)).sum()/ranks.sum())


def bootstrap_group(group,key):
    values=np.array([[r['F1'],r['F2'],r['D'],r['F2_minus_random_mean']] for r in group],float)
    require(len(values)>0,'Empty bootstrap group')
    rng=rng_for(['paired_descriptive',key]);means=[];medians=[];effects=[]
    for start in range(0,B,256):
        count=min(256,B-start);draw=values[rng.integers(0,len(values),size=(count,len(values)))]
        means.append(draw.mean(axis=1));medians.append(np.median(draw,axis=1))
        d=draw[:,:,2];nz=d!=0;ranks=stats.rankdata(abs(d),axis=1,method='average')
        ranks=np.where(nz,ranks-(~nz).sum(axis=1,keepdims=True),0.)
        den=ranks.sum(axis=1);num=(ranks*np.sign(d)).sum(axis=1)
        effects.append(np.divide(num,den,out=np.full(len(den),np.nan),where=den!=0))
    mean=np.concatenate(means);median=np.concatenate(medians);effect=np.concatenate(effects)
    result={}
    for j,field in enumerate(['F1','F2','D','F2_minus_random_mean']):
        result[field]=describe(values[:,j])
        for name,boots in [('mean',mean[:,j]),('median',median[:,j])]:
            low,high,n=ci(boots);result[field].update({name+'_ci_low':low,name+'_ci_high':high,name+'_bootstrap_valid':n})
    low,high,n=ci(effect)
    result['rank_biserial']={'estimate':biserial(values[:,2]),'ci_low':low,'ci_high':high,'bootstrap_valid':n}
    return result


def sign_result(d,tol=0.):
    a=np.asarray(d,float);wins=int((a>tol).sum());loss=int((a< -tol).sum());zero=len(a)-wins-loss
    p=float(stats.binomtest(wins,wins+loss,.5,alternative='two-sided').pvalue) if wins+loss else None
    return {'wins':wins,'losses':loss,'zero_ties':zero,'nonzero_n':wins+loss,'statistic':wins,'p_raw':p,
            'zero_tolerance':tol,'null':'P(positive | nonzero)=0.5'}


def wilcoxon_result(d):
    a=np.asarray(d,float)
    if not np.any(a!=0):return {'statistic':0.,'p_raw':1.,'zero_ties':len(a),'note':'allzero convention; effect NA'}
    value=stats.wilcoxon(a,zero_method='wilcox',correction=False,alternative='two-sided',method='asymptotic')
    return {'statistic':float(value.statistic),'p_raw':float(value.pvalue),'zero_ties':int((a==0).sum()),
            'note':'Symmetric difference-distribution null centered on0; not a general test of meanD=0'}


def kw_result(values):
    if len(set(np.concatenate(values)))<2:return {'statistic':0.,'p_raw':1.,'effect_size':0.,'effect_name':'epsilon_H_squared','note':'all values identical'}
    r=stats.kruskal(*values);n=sum(map(len,values))
    return {'statistic':float(r.statistic),'p_raw':float(r.pvalue),'df':2,
            'effect_size':max(0.,float((r.statistic-2)/(n-3))),'effect_name':'epsilon_H_squared'}


def cliff(x,y):
    x=np.asarray(x);y=np.asarray(y);r=stats.rankdata(np.concatenate([x,y]),method='average')
    u=r[:len(x)].sum()-len(x)*(len(x)+1)/2
    return float(2*u/(len(x)*len(y))-1)


def stats_tables(rows):
    descriptives=[];tests=[];effects=[];composition=[];cache={};major_by_mode={};reference=[]
    for mode in ['Primary','Sensitivity']:
        eligible=[r for r in rows if mode=='Primary' or r['strict_residual_pass']]
        valid=[r for r in eligible if r['F2'] is not None]
        cache[mode]={};major=[];supp=[];random_tests=[]
        for cat in ['all_three']+CATS:
            selected=[r for r in eligible if cat=='all_three' or r['current_label']==cat]
            g=[r for r in selected if r['F2'] is not None]
            require(len(g)>0,'Empty formal group')
            bs=bootstrap_group(g,[mode,cat]);cache[mode][cat]=bs
            row={'analysis':mode,'category':cat,'eligible_n':len(selected),'paired_valid_n':len(g),'undefined_n':len(selected)-len(g)}
            for field in ['F1','F2','D','F2_minus_random_mean']:
                row.update({field+'_'+k:v for k,v in bs[field].items()})
            row.update({'random_mean_Tweet_average':float(np.mean([r['random_mean'] for r in g])),
                        'random_median_Tweet_average':float(np.mean([r['random_median'] for r in g]))})
            d=[r['D'] for r in g];sign=sign_result(d)
            for key in ['wins','losses','zero_ties']:
                row['D_'+key]=sign[key];row['D_'+key+'_proportion']=sign[key]/len(g)
            row['F2_above_random_mean_n']=sum(r['F2']>r['random_mean'] for r in g)
            row['F2_above_random_p975_n']=sum(r['F2']>r['random_p975'] for r in g)
            row['F2_above_random_mean_proportion']=row['F2_above_random_mean_n']/len(g)
            row['F2_above_random_p975_proportion']=row['F2_above_random_p975_n']/len(g)
            row.update({'paired_rank_biserial':bs['rank_biserial']['estimate'],'paired_rank_biserial_ci_low':bs['rank_biserial']['ci_low'],
                        'paired_rank_biserial_ci_high':bs['rank_biserial']['ci_high'],'paired_rank_biserial_bootstrap_valid':bs['rank_biserial']['bootstrap_valid']})
            descriptives.append(row)
            base={'analysis':mode,'group1':cat,'group2':'','n1':len(g),'metric':'D'}
            w=dict(base,section='paired_F2_minus_F1',test='Wilcoxon_two_sided_asymptotic',**wilcoxon_result(d),
                   effect_name='paired_rank_biserial',effect_size=bs['rank_biserial']['estimate'],
                   ci_low=bs['rank_biserial']['ci_low'],ci_high=bs['rank_biserial']['ci_high'])
            (major if cat=='all_three' else supp).append(w)
            supp.append(dict(base,section='paired_F2_minus_F1',test='exact_paired_sign',**sign,
                             effect_name='positive_probability_among_nonzero',effect_size=sign['wins']/sign['nonzero_n'] if sign['nonzero_n'] else None))
            gap=bs['F2_minus_random_mean']
            rand=dict(base,section='matched_random',metric='F2_minus_random_mean',test='exact_paired_sign',
                      **sign_result([r['F2_minus_random_mean'] for r in g],tol=1e-12),
                      effect_name='mean_paired_F2_minus_random_mean',effect_size=gap['mean'],ci_low=gap['mean_ci_low'],ci_high=gap['mean_ci_high'],
                      note='sign p tests win probability, CI is for paired mean gap; permutations are not independent Tweets')
            random_tests.append(rand)
        for field in ['F2','D']:
            vals=[np.array([r[field] for r in valid if r['current_label']==c],float) for c in CATS]
            major.append(dict(analysis=mode,section='category_omnibus',metric=field,group1='three_categories',group2='',n1=len(valid),
                              test='Kruskal_Wallis',**kw_result(vals)))
        adjust(major,mode+':3 major tests');adjust(supp,mode+':7 paired supplementary tests');adjust(random_tests,mode+':4 paired random sign tests')
        tests.extend(major+supp+random_tests);major_by_mode[mode]=major
        f1values=[np.array([r['F1'] for r in eligible if r['current_label']==c],float) for c in CATS]
        ref=dict(analysis=mode,section='F1_reference_omnibus',metric='F1',group1='three_categories',group2='',n1=len(eligible),test='Kruskal_Wallis',**kw_result(f1values))
        reference.append(ref)
        for c in CATS:
            p=[r for r in rows if r['current_label']==c];ss=[r for r in p if r['strict_residual_pass']]
            if mode=='Primary':composition.append({'category':c,'Primary_n':len(p),'Sensitivity_n':len(ss),'retention_fraction':len(ss)/len(p),
                                                   'Primary_share':len(p)/len(rows),'Sensitivity_share':len(ss)/sum(r['strict_residual_pass'] for r in rows),
                                                   'share_change_percentage_points':100*(len(ss)/sum(r['strict_residual_pass'] for r in rows)-len(p)/len(rows))})
    adjust(reference,'2 supplementary F1 KW across overlapping analyses');tests.extend(reference)
    for mode in ['Primary','Sensitivity']:
        eligible=[r for r in rows if mode=='Primary' or r['strict_residual_pass']]
        for field in ['F1','F2','D']:
            gate=next(r for r in reference if r['analysis']==mode) if field=='F1' else next(r for r in major_by_mode[mode] if r['metric']==field and r['test']=='Kruskal_Wallis')
            opened=gate['p_holm'] is not None and gate['p_holm']<.05
            pairtests=[]
            for i,j in itertools.combinations(range(3),2):
                x=[r[field] for r in eligible if r['current_label']==CATS[i] and r[field] is not None]
                y=[r[field] for r in eligible if r['current_label']==CATS[j] and r[field] is not None]
                row={'analysis':mode,'section':'category_pairwise','metric':field,'group1':CATS[i],'group2':CATS[j],
                     'n1':len(x),'n2':len(y),'effect_name':'Cliffs_delta_first_minus_second','effect_size':cliff(x,y),
                     'gate_open':opened,'omnibus_p_holm':gate['p_holm'],'test':'MWU_two_sided_asymptotic' if opened else 'not_run_gate_closed',
                     'statistic':None,'p_raw':None,'p_holm':None,'p_family':mode+':3 posthoc pairs for '+field,
                     'note':'Cliff descriptive for every pair; inferential MWU only if pre-specified adjusted omnibus gate opens'}
                if opened:
                    res=stats.mannwhitneyu(x,y,alternative='two-sided',method='asymptotic',use_continuity=True)
                    row.update(statistic=float(res.statistic),p_raw=float(res.pvalue));pairtests.append(row)
                effects.append(row)
            if opened:adjust(pairtests,mode+':3 posthoc pairs for '+field)
    tests.extend(effects)
    return descriptives,tests,effects,composition


def stream_pairs_csv(manifest):
    path=OUT/'all_pair_results.csv';require(not path.exists(),'Pair CSV already exists')
    total=0
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=None
        for s in manifest['sample']:
            idx=s['test_index'];d=json.loads((OUT/f'inputs/{idx}.json').read_text())['level1']
            data=[json.loads(x) for x in (OUT/f'pairs/{idx}.jsonl').read_text().splitlines()]
            a=np.asarray(d['word_attributions'],float)
            p=np.array([(r['unit_i_index'],r['unit_j_index']) for r in data])
            sums=pair_sums(a,p);ra=stats.rankdata(sums,method='average');re=stats.rankdata([r['delta_ij'] for r in data],method='average')
            for k,r in enumerate(data):
                r.update(additive_joint_attribution=float(sums[k]),joint_attribution_ascending_midrank=float(ra[k]),joint_effect_ascending_midrank=float(re[k]))
                if w is None:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
                w.writerow(r);total+=1
    require(total==manifest['planned_new_joint_forwards'],'Export pair count mismatch')
    return total


def make_plots(rows,descriptives):
    os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='phase3_plot_')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    colors=['#356c99','#b56e3c','#3d8369'];names=['Polarity','Situational','Other verbal']
    groups=[[r for r in rows if r['F2'] is not None and (mode=='Primary' or r['strict_residual_pass'])] for mode in ['Primary','Sensitivity']]
    def save(fig,name):
        fig.savefig(OUT/f'figures/{name}.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/f'figures/{name}.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.6),sharex=True,sharey=True)
    for ax,mode,group in zip(axes,['Primary','Sensitivity'],groups):
        ax.plot([-1,1],[-1,1],ls='--',color='gray',lw=1,label='F2 = F1')
        for c,n,color in zip(CATS,names,colors):
            g=[r for r in group if r['current_label']==c]
            ax.scatter([r['F1'] for r in g],[r['F2'] for r in g],color=color,alpha=.55,s=25,label=n,edgecolors='none')
        ax.set(xlim=(-1.03,1.03),ylim=(-1.03,1.03),xlabel='F1: single-unit Spearman',title=f'{mode} (n={len(group)} Tweets)');ax.set_aspect('equal');ax.grid(alpha=.15)
    axes[0].set_ylabel('F2: additive-pair Spearman');axes[1].legend(frameon=False,loc='lower right',fontsize=9)
    fig.suptitle('Held-out evaluation: single-unit vs. additive-pair faithfulness');fig.tight_layout();save(fig,'F1_vs_F2_paired_scatter')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
    for ax,mode,group in zip(axes,['Primary','Sensitivity'],groups):
        for j,c in enumerate(CATS):
            g=[r for r in group if r['current_label']==c]
            jitter=np.linspace(-.075,.075,len(g))
            for field,offset,color in [('F1',-.17,'#3676a5'),('F2',.17,'#d58b3a')]:
                vals=[r[field] for r in g]
                ax.boxplot([vals],positions=[j+offset],widths=.24,showfliers=False,patch_artist=True,boxprops={'facecolor':color,'alpha':.25},medianprops={'color':color})
                ax.scatter(j+offset+jitter,vals,color=color,s=9,alpha=.35,edgecolors='none',zorder=3)
        ax.set_xticks(range(3),[f'{n}\nn={sum(r["current_label"]==c for r in group)}' for c,n in zip(CATS,names)])
        ax.set(title=f'{mode} (n={len(group)})',ylim=(-1.05,1.05));ax.axhline(0,color='gray',lw=.7)
    axes[0].set_ylabel('Faithfulness Spearman');axes[1].legend(handles=[Line2D([],[],color='#3676a5',marker='o',ls='',label='F1'),Line2D([],[],color='#d58b3a',marker='o',ls='',label='F2')],frameon=False)
    fig.suptitle('Category distributions; each dot is one Tweet');fig.tight_layout();save(fig,'category_F1_F2_distributions')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
    limit=max(.1,max(abs(r['D']) for r in rows if r['D'] is not None)*1.15)
    for ax,mode,group in zip(axes,['Primary','Sensitivity'],groups):
        for j,(c,color) in enumerate(zip(CATS,colors)):
            g=[r for r in group if r['current_label']==c];vals=[r['D'] for r in g]
            ax.boxplot([vals],positions=[j],widths=.45,showfliers=False,patch_artist=True,boxprops={'facecolor':color,'alpha':.25},medianprops={'color':color})
            ax.scatter(j+np.linspace(-.17,.17,len(g)),vals,color=color,s=12,alpha=.5,edgecolors='none')
        ax.axhline(0,color='#444444',ls='--',lw=1);ax.set(ylim=(-limit,limit),title=f'{mode} (n={len(group)})')
        ax.set_xticks(range(3),[f'{n}\nn={sum(r["current_label"]==c for r in group)}' for c,n in zip(CATS,names)])
    axes[0].set_ylabel('D = F2 − F1');fig.suptitle('Paired change under joint perturbation');fig.tight_layout();save(fig,'category_D_distributions')
    fig,axes=plt.subplots(1,2,figsize=(12,5.7),sharex=True,sharey=False)
    for ax,mode,group in zip(axes,['Primary','Sensitivity'],groups):
        for j,c in enumerate(CATS):
            g=[r for r in group if r['current_label']==c];off=np.linspace(-.10,.10,len(g))
            for field,dy,color,marker in [('F2',.16,'#326f9b','o'),('random_mean',-.16,'#d6872e','D')]:
                ax.scatter([r[field] for r in g],j+dy+off,color=color,s=14,alpha=.35,marker=marker,edgecolors='none')
            ds=next(r for r in descriptives if r['analysis']==mode and r['category']==c)
            mean=ds['F2_mean'];rm=ds['random_mean_Tweet_average'];low=ds['F2_mean_ci_low'];high=ds['F2_mean_ci_high']
            ax.plot([rm,mean],[j,j],color='#888888',lw=1)
            ax.errorbar(mean,j,xerr=[[mean-low],[high-mean]],color='#326f9b',fmt='o',ms=7,capsize=3,zorder=5)
            ax.scatter(rm,j,color='#d6872e',marker='D',s=45,zorder=5)
        ax.set(xlim=(-1.03,1.03),xlabel='Joint faithfulness Spearman',title=f'{mode} (n={len(group)} Tweets)')
        ax.set_yticks(range(3),[f'{n}\nn={sum(r["current_label"]==c for r in group)}' for c,n in zip(CATS,names)])
        ax.axvline(0,color='gray',lw=.7,ls='--');ax.grid(axis='x',alpha=.15)
    for ax in axes:ax.invert_yaxis()
    fig.suptitle('Actual F2 vs. structured random baseline\n10,000 unit permutations per Tweet; faded dots are Tweet-level scores')
    fig.legend(handles=[Line2D([],[],color='#326f9b',marker='o',label='F2 mean + 95% Tweet bootstrap CI'),Line2D([],[],color='#d6872e',marker='D',ls='',label='Mean of per-Tweet random means (no CI shown)')],loc='lower center',ncol=2,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.92));save(fig,'F2_vs_structured_random')


def report_text(rows,descs,tests,composition,resources):
    f=lambda v: 'NA' if v is None else f'{v:.4g}'
    lines=['# Level 2 Phase 3：正式联合 Faithfulness 定量实验','',
           '## 实验与数据核对','',
           f'正式样本245条：Polarity147、Situational45、Other53；全部排除30条pilot，不含uncertain。新增37442次联合masking，复用800步signed LIG、原句logit与single-mask；没有重算LIG或单mask。F1与Level1原始记录逐条一致。F2定义成功{sum(r["F2"] is not None for r in rows)}条。',
           '', 'Aij=Ai+Aj，Δij=f(x)−f(mask_ij)，F2=Spearman(Aij,Δij)，D=F2−F1。用全部合法无序对，保留v0.1边界和signed数值。每Tweet10000次置换原单位归因值，再按原对索引求和；共享单位结构不变。统计单位始终是Tweet。',
           '', '## F1与F2的差异','',
           '| 分析 | 类别 | n | F1 mean / median | F2 mean / median | D mean [95% CI] | D median | D>0 / <0 / =0 |',
           '|---|---|---:|---|---|---|---:|---|']
    for d in descs:
        lines.append(f'| {d["analysis"]} | {d["category"]} | {d["paired_valid_n"]} | {d["F1_mean"]:.4f} / {d["F1_median"]:.4f} | {d["F2_mean"]:.4f} / {d["F2_median"]:.4f} | {d["D_mean"]:+.4f} [{d["D_mean_ci_low"]:+.4f}, {d["D_mean_ci_high"]:+.4f}] | {d["D_median"]:+.4f} | {d["D_wins"]}/{d["D_losses"]}/{d["D_zero_ties"]} |')
    lines += ['', '完整SD、分布分位数、mean/median bootstrap CI和比例见group_statistics.csv。CI均为按Tweet重采样10000次的pointwise95% percentile区间，不是多重比较校正后的同时区间。','',
              '| 分析 | 检验 | 范围/指标 | raw p | Holm p | 效应量 | 结论（按各自预设检验族） |',
              '|---|---|---|---:|---:|---:|---|']
    for t in tests:
        if t['section']=='category_pairwise' or (t['section']=='paired_F2_minus_F1' and t['group1']!='all_three'):continue
        if t['section']=='matched_random' and t['group1']!='all_three':continue
        sig='显著' if t.get('p_holm') is not None and t['p_holm']<.05 else '未达到显著'
        lines.append(f'| {t["analysis"]} | {t["test"]} | {t["group1"]}/{t["metric"]} | {f(t["p_raw"])} | {f(t.get("p_holm"))} | {f(t.get("effect_size"))} | {sig} |')
    lines += ['', '总体Wilcoxon(D)、KW(F2)、KW(D)在每套分析中组成Holm3主要检验族。Wilcoxon涉及差异分布对称性，不称为一般均值检验；exact sign检验是补充，检验非零差异的正向概率。配对效应量为rank-biserial，正值表示偏向F2；其CI和每类配对检验见CSV。','',
              '## 类别差异与Level1结论','',
              '| 分析 | 指标 | 对照 | Cliff δ（前者−后者） | Holm p | 总体门控 |',
              '|---|---|---|---:|---:|---|']
    for t in tests:
        if t['section']=='category_pairwise':
            lines.append(f'| {t["analysis"]} | {t["metric"]} | {t["group1"]} vs {t["group2"]} | {t["effect_size"]:+.4f} | {f(t["p_holm"])} | {"开放" if t["gate_open"] else "关闭，未做MWU"} |')
    lines += ['', '先以相应总体检验经预设校正后的p<0.05开放门控，才做3个双尾MWU并Holm校正。门控关闭时仅列描述性Cliff δ，不运行MWU；空p不是0。Cliff正值表示前一类别的值通常较大，不代表因果影响。',
              '', '本批同时报告同一245条的F1类别检验，避免直接将全量Level1与较小正式样本的p值作对比。Level1原统计保留于outputs/full800_statistical_analysis/，其整体现象与本批F2是否保留需看本批对应比较；不能把“一处显著另一处不显著”当作二者差异显著。D的KW直接检验类别变化分布是否不同。','',
              '### 主要问题的直接回答','']
    for mode in ['Primary','Sensitivity']:
        d=next(r for r in descs if r['analysis']==mode and r['category']=='all_three')
        w=next(r for r in tests if r['analysis']==mode and r['section']=='paired_F2_minus_F1' and r['group1']=='all_three' and r['test'].startswith('Wilcoxon'))
        sign=next(r for r in tests if r['analysis']==mode and r['section']=='paired_F2_minus_F1' and r['group1']=='all_three' and r['test']=='exact_paired_sign')
        kwd=next(r for r in tests if r['analysis']==mode and r['section']=='category_omnibus' and r['metric']=='D')
        kwf=next(r for r in tests if r['analysis']==mode and r['section']=='category_omnibus' and r['metric']=='F2')
        lines.append(f'- {mode}：D均值{d["D_mean"]:+.4f}、中位数{d["D_median"]:+.4f}；总体Wilcoxon校正p={f(w["p_holm"])}，'+('达到' if w['p_holm']<.05 else '未达到')+f'0.05。补充符号检验校正p={f(sign["p_holm"])}。配对rank-biserial={f(w["effect_size"])}，95%CI [{f(w["ci_low"])}, {f(w["ci_high"])}]。')
        lines.append(f'- {mode}类别变化：D的KW校正p={f(kwd["p_holm"])}，'+('支持至少一类的D分布不同，具体见门控两两比较。' if kwd['p_holm']<.05 else '没有足够证据确认三类D分布不同；均值有差别不等于显著差别。'))
        lines.append(f'- {mode}联合评价：F2的KW校正p={f(kwf["p_holm"])}。')
        sigpairs=[r for r in tests if r['analysis']==mode and r['section']=='category_pairwise' and r['metric']=='F2' and r.get('p_holm') is not None and r['p_holm']<.05]
        if sigpairs:
            for r in sigpairs:
                lines.append(f'  - {r["group1"]} vs {r["group2"]}仍有分布差异：Cliff δ={r["effect_size"]:+.4f}，Holm p={f(r["p_holm"])}。')
        else:lines.append('  - 本套没有达到预设门控与校正要求的F2两两显著比较。')
    old=read_csv(ROOT/'outputs/full800_statistical_analysis/statistical_results.csv')
    oldrows=[r for r in old if r.get('section')=='pairwise_category' and r.get('analysis')=='Primary' and r.get('p_holm')]
    lines += ['', '历史Level1 Primary（275条明确类别）的已保存两两比较仅作来源对照：']
    for r in oldrows:
        lines.append(f'- {r["group1"]} vs {r["group2"]}：Cliff δ={float(r["effect_size"]):+.4f}，Holm p={float(r["p_holm"]):.4g}。')
    lines += ['', '正式联合分析使用独立于pilot的245条；上述历史对照与本批并非相同样本集。本批同样本F1检验已单列，不能把不同范围的p值差异当作方法差异。','',
              '## 随机基线与质量筛选','',
              '| 分析 | 类别 | F2>random mean | F2>random97.5% | mean(F2−random mean) [95% CI] |',
              '|---|---|---|---|---|']
    for d in descs:
        lines.append(f'| {d["analysis"]} | {d["category"]} | {d["F2_above_random_mean_n"]}/{d["paired_valid_n"]} | {d["F2_above_random_p975_n"]}/{d["paired_valid_n"]} | {d["F2_minus_random_mean_mean"]:.4f} [{d["F2_minus_random_mean_mean_ci_low"]:.4f}, {d["F2_minus_random_mean_mean_ci_high"]:.4f}] |')
    lines += ['', '随机比较沿用Level1：每Tweet实际F2减该Tweet随机均值，配对Tweet bootstrap均值/中位数差CI，并以exact sign检验非零配对差的正向概率；每分析all+3类共4项Holm校正。随机分布97.5%分位数的超出比例另作描述，不能当成独立样本检验或忽略逐Tweet多重性。',
              '', 'Sensitivity严格沿用absolute≤0.005且relative≤0.01，共170条（104/29/37）；没有自动删掉Primary中的75条残差未通过样本。两套分析重叠，Sensitivity不是独立验证。','',
              '| 类别 | Primary n | Sensitivity n | 保留率 | 类别份额变化（百分点） |','|---|---:|---:|---:|---:|']
    for r in composition:lines.append(f'| {r["category"]} | {r["Primary_n"]} | {r["Sensitivity_n"]} | {r["retention_fraction"]:.1%} | {r["share_change_percentage_points"]:+.2f} |')
    lines += ['', '## 计算资源与产物','',
              f'联合推理实测{resources["joint_inference_seconds"]:.1f}秒，模型进程峰值RSS约{resources["inference_peak_rss_bytes"]/1e9:.2f}GB；random计算{resources["random_seconds"]:.1f}秒。资源JSON保存实际进程峰值和文件字节数，RSS不是系统总内存。逐Tweet/逐pair checkpoint支持恢复，未保存大型随机置换索引，仅保留确定性seed/rule与每次随机分数。',
              '', '- analysis_plan.json和manifest.json：推理前冻结的方案、SHA、样本和预算；formal_sample_indices.csv：245条正式清单。',
              '- pairs/<index>.jsonl：原始逐词对数据；all_pair_results.csv：37442条完整原字段、Aij及两套midrank；inputs/和tweet_checkpoints/保存复用来源与完整性。',
              '- random_distributions/<index>.csv：每Tweet10000次随机分数；random_checkpoints/<index>.json：F1/F2/D、质量、分位数、随机位置和来源hash。',
              '- per_tweet_results.csv、group_statistics.csv、statistical_tests.csv、category_pairwise.csv、quality_composition.csv、exceptions.csv和summary.json：主要结果、检验、效应和异常。',
              '- figures/：四组PNG/SVG，分别为F1_vs_F2_paired_scatter、category_F1_F2_distributions、category_D_distributions、F2_vs_structured_random；图表底层数值均保存于CSV。',
              '- 根目录脚本：level2_phase3_protocol.py、run_level2_phase3_formal.py、analyze_level2_phase3_formal.py；测试：test_level2_phase3_statistics.py。',
              '- 复现顺序（在同源干净副本中，目标目录不存在）：既有.venv/bin/python -B run_level2_phase3_formal.py --prepare；--run；analyze_level2_phase3_formal.py --compute；--report。真正中断时推理--run --resume；random --compute检查并跳过已完成checkpoint。不要覆盖历史目录。',
              '', '## 结论边界','',
              '本阶段比较原LIG加性求和在两种扰动规模下的排序一致性，没有新归因方法。F2更高不能直接说解释已识别跨词机制；本报告不分析原因、不做定性研究，也不进入Level3。没有按结果修改组合规则、筛选阈值或检验方向。',
              '', '方法来源：[Ancona et al. §4.1](https://arxiv.org/html/1711.06104v4#S4.SS1)的组归因求和思想；本项目是Spearman、<mask>和全二元组的操作化，并非原文零替换/Pearson实证的逐字复现。[Wilcoxon说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)。']
    return '\n'.join(lines)+'\n'


def report():
    require(not (OUT/'summary.json').exists(),'Formal report already exists; never overwrite')
    t0=time.perf_counter();m=verify_plan()
    require(json.loads((OUT/'analysis_implementation.json').read_text())['analyzer_sha256']==sha(Path(__file__)),'Analyzer changed')
    rows=[json.loads((OUT/f'random_checkpoints/{s["test_index"]}.json').read_text()) for s in m['sample']]
    require(len(rows)==245 and sum(r['pair_count'] for r in rows)==37442,'Final coverage mismatch')
    for r in rows:
        if r['random_scores_sha256'] is not None:require(sha(OUT/f'random_distributions/{r["test_index"]}.csv')==r['random_scores_sha256'],'Random file modified')
    descs,tests,effects,composition=stats_tables(rows)
    write_csv(OUT/'per_tweet_results.csv',rows);write_csv(OUT/'group_statistics.csv',descs)
    write_csv(OUT/'statistical_tests.csv',tests);write_csv(OUT/'category_pairwise.csv',effects);write_csv(OUT/'quality_composition.csv',composition)
    anomalies=[]
    for r in rows:
        if r['metric_reason'] or not r['strict_residual_pass'] or r['boundary_approximation'] or r['denominator_warning']:
            anomalies.append({k:r[k] for k in ['test_index','current_label','metric_reason','strict_residual_pass','absolute_delta','relative_delta','boundary_approximation','denominator_warning']})
    if anomalies:write_csv(OUT/'exceptions.csv',anomalies)
    count=stream_pairs_csv(m)
    sessions=[json.loads(p.read_text()) for p in (OUT/'sessions').glob('*.json')]
    random_sessions=[json.loads(p.read_text()) for p in OUT.glob('random_session_*.json')]
    resources={'joint_inference_seconds':sum(s['inference_wall_seconds'] for s in sessions),'model_load_seconds':sum(s['model_load_seconds'] for s in sessions),
               'inference_peak_rss_bytes':max(s['peak_rss_bytes'] for s in sessions),'new_joint_forwards':sum(s['new_joint_forwards'] for s in sessions),
               'random_seconds':sum(s['seconds'] for s in random_sessions),'random_peak_rss_bytes':max(s['peak_rss_bytes'] for s in random_sessions)}
    make_plots(rows,descs)
    with (OUT/'report_zh.md').open('x',encoding='utf-8') as f:f.write(report_text(rows,descs,tests,composition,resources))
    write_json(OUT/'summary.json',{'analysis_plan_sha256':sha(OUT/'analysis_plan.json'),'counts':{'formal_Tweets':245,'pairs':count,'Sensitivity':sum(r['strict_residual_pass'] for r in rows),
                                                                                            'defined_F2':sum(r['F2'] is not None for r in rows),'random_scores':sum(r['random_permutations'] for r in rows)},
                                 'groups':descs,'tests':tests,'quality_composition':composition,'resources':resources})
    verify_plan()
    resources.update(statistics_plotting_seconds=time.perf_counter()-t0,statistics_peak_rss_bytes=peak_bytes(),disk_bytes_before_seal=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    write_json(OUT/'resources.json',resources)
    write_json(OUT/'verification.json',{'prior_files_unchanged':True,'protected_prior_file_count':len(m['protected_prior_sha256']),
                                      'plan_frozen_before_joint_inference':True,'all_F1_Level1_gaps_below_1e_minus12':all(r['F1_recomputed_gap']<1e-12 for r in rows),
                                      'all_pair_coverage_validated':True,'no_pilot_overlap':not (set(r['test_index'] for r in rows)&set(m['excluded_pilot_indices'])),
                                      'random_scipy_spotchecks':4*sum(r['F2'] is not None for r in rows),'new_original_single_LIG_calls':0})
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    with (OUT/'SHA256SUMS.txt').open('x') as f:f.write(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in files))
    print(json.dumps({'completed':True,'counts':json.loads((OUT/'summary.json').read_text())['counts'],'resources':resources}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--compute',action='store_true');g.add_argument('--report',action='store_true');a=p.parse_args()
    compute() if a.compute else report()
