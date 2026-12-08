"""Formal analysis of immutable full800 observations; no model imports.

NumPy/SciPy implement rank tests, fixed-seed Tweet bootstrap and OLS-HC3.
No new attribution ranks or masking; existing random_mean is read verbatim.
"""
import csv
from datetime import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy import stats

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'outputs/full311_faithfulness_800'
OUT=ROOT/'outputs/full800_statistical_analysis'
CATS=['polarity_contrast','situational_irony','other_verbal_irony','uncertain']
MAIN=CATS[:3]
SEED=20261101
B=10000
PLAN={
 'scope':{'Primary':{'all_mapping_valid':310,'main_three':275,'uncertain_separate':35},
          'Sensitivity':{'all_mapping_valid':215,'main_three':191,'uncertain_separate':24}},
 'alpha':.05,'bootstrap':{'repetitions':B,'seed':SEED,'unit':'Tweet','interval':'two-sided95% percentile, linear quantiles; pointwise, not multiplicity-adjusted',
                       'resampling':'Within category with replacement for category/Cliff effects; paired Tweet indices for LIG-random and covariate correlations'},
 'kw':'SciPy tie-corrected Kruskal-Wallis, main three only; all pairwise comparisons reported regardless omnibus p',
 'kw_effect':'epsilon_H_squared=max(0,(H-k+1)/(N-k)); descriptive omnibus rank effect',
 'pairwise':'MWU two-sided asymptotic, tie correction, continuity correction; Holm family of3 within each analysis',
 'cliff':'delta=P(first>second)-P(first<second)=2*U_first/(n_first*n_second)-1; ties zero; stratified Tweet bootstrap95%CI',
 'random':'Use ONLY saved per-Tweet random_mean; paired mean/median differences bootstrap; two-sided exact sign/binomial test of P(positive difference | nonzero)=0.5; Holm family4 categories per analysis; tolerance1e-12 for zero',
 'confounders':'unit_count; historical baseline predicted correctness (gold-irony conditional recall); saved original raw class1 logit',
 'association':'Spearman rho with paired-Tweet bootstrap CI; no small-sample asymptotic correlation p interpretation',
 'regression':{'outcome':'Faithfulness Spearman on original scale',
               'reference_category':'polarity_contrast','main_three_only':True,
               'model_A':'1 + situational + other + z(log1p(unit_count)) + baseline_correct + z(original_logit)',
               'model_B':'1 + situational + other + z(log1p(unit_count)) + z(original_logit)',
               'both_models_always_reported':True,'standardization':'within each analysis main-three, population SD ddof0',
               'inference':'OLS HC3 sandwich; asymptotic normal95%CI and z p; joint2df category Wald chi-square',
               'multiplicity':'three adjusted category contrasts Holm per model/analysis; joint tests and coefficient p explicitly exploratory unadjusted'},
 'no_new_model_inference':True,'no_new_random_rank_permutations':True,
 'no_p_value_based_choice':'No group, filter, model, CI or test selection after inspecting p values',
 'cross_analysis':'Sensitivity overlaps Primary; not an independent replication. No pooled two-sample Primary-vs-Sensitivity test.'}
REFERENCES={
 'KW':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html',
 'MWU':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html',
 'Bootstrap':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html',
 'Holm':'https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html',
 'HC3':'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.cov_HC3.html',
 'Sign_test':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html'}


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_json(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def write_csv(p,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def holm(values):
    p=np.asarray(values,float);order=np.argsort(p,kind='stable')
    corrected=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result=np.empty_like(corrected);result[order]=corrected;return result


def rng_for(*parts):
    raw='|'.join(map(str,parts)).encode()
    number=int.from_bytes(hashlib.sha256(raw).digest()[:8],'little')
    return np.random.default_rng(np.random.SeedSequence([SEED,number&0xffffffff,number>>32]))


def ci(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if not len(a):return None,None
    return tuple(float(v) for v in np.quantile(a,[.025,.975],method='linear'))


def desc(a):
    a=np.asarray(a,float)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'sd':float(a.std(ddof=1)) if len(a)>1 else None,'min':float(a.min()),'max':float(a.max())}


def bootstrap_descriptive(values,key):
    values=np.asarray(values,float);draws=values[rng_for('descriptive',key).integers(0,len(values),size=(B,len(values)))];point=desc(values)
    result={}
    for name,boot in [('mean',draws.mean(axis=1)),('median',np.median(draws,axis=1)),('sd',draws.std(axis=1,ddof=1))]:
        low,high=ci(boot);result[name]={'estimate':point[name],'ci_low':low,'ci_high':high,'bootstrap_valid':int(np.isfinite(boot).sum())}
    return result


def cliff(a,b):
    a=np.asarray(a);b=np.asarray(b)
    rank=stats.rankdata(np.concatenate([a,b]),method='average')
    u=rank[:len(a)].sum()-len(a)*(len(a)+1)/2
    return float(2*u/(len(a)*len(b))-1)


def bootstrap_cliff(a,b,key):
    a=np.asarray(a);b=np.asarray(b);rng=rng_for('cliff',key);values=[]
    for start in range(0,B,500):
        n=min(500,B-start)
        x=a[rng.integers(0,len(a),size=(n,len(a)))];y=b[rng.integers(0,len(b),size=(n,len(b)))]
        ranks=stats.rankdata(np.concatenate([x,y],axis=1),axis=1,method='average')
        u=ranks[:,:len(a)].sum(axis=1)-len(a)*(len(a)+1)/2
        values.extend(2*u/(len(a)*len(b))-1)
    return ci(values)


def paired_correlation(x,y,key):
    x=np.asarray(x,float);y=np.asarray(y,float);value=float(stats.spearmanr(x,y).statistic)
    rng=rng_for('paired-correlation',key);boot=[]
    for start in range(0,B,500):
        n=min(500,B-start);idx=rng.integers(0,len(x),size=(n,len(x)))
        rx=stats.rankdata(x[idx],axis=1);ry=stats.rankdata(y[idx],axis=1)
        rx-=rx.mean(axis=1,keepdims=True);ry-=ry.mean(axis=1,keepdims=True)
        denom=np.sqrt(np.sum(rx*rx,axis=1)*np.sum(ry*ry,axis=1))
        out=np.divide(np.sum(rx*ry,axis=1),denom,out=np.full(n,np.nan),where=denom>0)
        boot.extend(out)
    low,high=ci(boot)
    return {'rho':value,'ci_low':low,'ci_high':high,'bootstrap_valid':int(np.sum(np.isfinite(boot)))}


def fit_hc3(X,y):
    X=np.asarray(X,float);y=np.asarray(y,float);n,k=X.shape
    require(np.linalg.matrix_rank(X)==k,'Regression design rank deficient; do not silently drop variables')
    beta=np.linalg.lstsq(X,y,rcond=None)[0];bread=np.linalg.inv(X.T@X)
    residual=y-X@beta;leverage=np.einsum('ij,jk,ik->i',X,bread,X)
    require(np.max(leverage)<1,'Undefined HC3 leverage')
    adjusted=residual/(1-leverage)
    covariance=bread@(X.T@((adjusted**2)[:,None]*X))@bread
    se=np.sqrt(np.diag(covariance));z=np.divide(beta,se,out=np.full(k,np.nan),where=se>0)
    p=2*stats.norm.sf(np.abs(z));q=stats.norm.ppf(.975)
    rsq=1-float(residual@residual)/float(np.sum((y-y.mean())**2))
    vifs=[]
    for j in range(1,k):
        other=np.delete(X,j,axis=1);target=X[:,j];prediction=other@np.linalg.lstsq(other,target,rcond=None)[0]
        r2=1-np.sum((target-prediction)**2)/np.sum((target-target.mean())**2)
        vifs.append(float(1/(1-r2)))
    return {'beta':beta,'cov':covariance,'se':se,'p':p,'ci_low':beta-q*se,'ci_high':beta+q*se,
            'n':n,'k':k,'r_squared':rsq,'adjusted_r_squared':1-(1-rsq)*(n-1)/(n-k),
            'max_leverage':float(leverage.max()),'condition_number':float(np.linalg.cond(X)),
            'vif_non_intercept':vifs,'predictions_outside_minus1_plus1':int(np.sum(np.abs(X@beta)>1))}


def preprocess(text):
    words=[]
    for word in text.split(' '):
        if word.startswith('@') and len(word)>1:word='@user'
        elif word.startswith('http'):word='http'
        words.append(word)
    return ' '.join(words)


def load():
    for line in (SOURCE/'SHA256SUMS.txt').read_text().splitlines():
        expected,name=line.split('  ',1);require(sha(SOURCE/name)==expected,'Historical full800 seal mismatch: '+name)
    raw=read_csv(SOURCE/'analysis_001/full311_faithfulness_800.csv');base=read_csv(ROOT/'baseline_results.csv')
    summary=json.loads((SOURCE/'analysis_001/summary.json').read_text())
    mapping=json.loads((ROOT/'outputs/full_dataset_preflight/mapping_preflight_311.json').read_text())
    require(not any(r['validation']['would_truncate_at_baseline_128'] for r in mapping),'Historical truncation path differs')
    data=[]
    for r in raw:
        i=int(r['test_index']);old=base[i]
        require(r['tweet_text']==old['text'] and old['true_label']=='1','Prediction/text alignment differs')
        require(preprocess(r['tweet_text'])==r['tweet_text'],'Historical preprocessing changes input; correctness needs separate treatment')
        if r['mapping_valid']!='True':continue
        require(r['status']=='success' and r['n_steps']=='800','Unexpected undefined metric; do not fill')
        good=int(old['predicted_label'])==1
        require(good==(old['correct'].lower()=='true'),'Historical correctness inconsistent')
        data.append({'test_index':i,'category':r['current_label'],'faith':float(r['faithfulness_spearman']),
                     'random_mean':float(r['random_mean']),'random_median':float(r['random_median']),
                     'units':int(r['unit_count']),'correct':int(good),'raw_logit':float(r['original_logit']),
                     'sensitivity':r['strict_residual_pass']=='True'})
    for mode in PLAN['scope']:
        group=[r for r in data if mode=='Primary' or r['sensitivity']]
        require(len(group)==PLAN['scope'][mode]['all_mapping_valid'],'Analysis count mismatch')
        for c in CATS:
            v=[r['faith'] for r in group if r['category']==c];g=summary['groups'][mode]['categories'][c]
            require(len(v)==g['n_defined'] and abs(np.mean(v)-g['lig']['mean'])<1e-12,'Category mean/count mismatch')
    return data


def main():
    require(not OUT.exists(),'Output exists; refusing overwrite')
    data=load();protected={};skip={'.git','.venv','venv','node_modules','__pycache__','.pytest_cache','.cache'}
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in skip]
        for name in files:
            p=Path(folder)/name;protected[str(p.relative_to(ROOT))]=sha(p)
    OUT.mkdir()
    write_json(OUT/'analysis_plan.json',{'recorded_at_local':datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
        'plan':PLAN,'references':REFERENCES,'protected_sha256':protected,
        'recorded_before_inferential_tests':True,'baseline_caveat':'Preprocessing changes0/310; all inputs below128 tokens. Prediction correctness comes from existing baseline; its snapshot revision was not pinned in that file. No new predictions inferred from a class1-logit threshold.'})
    tests=[];conf=[];descriptives={};regressions={};unit_correlations={};omnibus={};pairs={};randoms={}
    for mode in PLAN['scope']:
        group=[r for r in data if mode=='Primary' or r['sensitivity']]
        main_group=[r for r in group if r['category'] in MAIN]
        descriptives[mode]={};pairs[mode]=[];randoms[mode]=[];regressions[mode]={}
        for c in CATS:
            g=[r for r in group if r['category']==c];values=[r['faith'] for r in g]
            d=bootstrap_descriptive(values,(mode,c,'faith'));descriptives[mode][c]=d
            for metric,v in d.items():tests.append({'analysis':mode,'section':'descriptive','group1':c,'group2':'',
                'n1':len(g),'test':'Tweet_percentile_bootstrap_'+metric,'estimate':v['estimate'],
                'ci_low':v['ci_low'],'ci_high':v['ci_high'],'ci_method':'10000 Tweet percentile bootstrap, pointwise95%',
                'seed':SEED,'bootstrap_repetitions':B})
            for var,key in [('linguistic_unit_count','units'),('original_class1_logit','raw_logit'),('baseline_correctness','correct')]:
                values=[r[key] for r in g];ds=desc(values);dci=bootstrap_descriptive(values,(mode,c,var))
                for metric in ['mean','median','sd']:
                    conf.append({'analysis':mode,'section':'category_covariate_distribution','model':'',
                        'current_label':c,'variable':var,'term':metric,'n':len(g),
                        'estimate':ds[metric],'ci_low':dci[metric]['ci_low'],'ci_high':dci[metric]['ci_high'],
                        'ci_method':'Tweet percentile bootstrap95%','min':ds['min'],'max':ds['max']})
            delta=np.array([r['faith']-r['random_mean'] for r in g]);dc=bootstrap_descriptive(delta,(mode,c,'paired_random_diff'))
            wins=int(np.sum(delta>1e-12));loss=int(np.sum(delta< -1e-12));zero=len(delta)-wins-loss
            result=stats.binomtest(wins,wins+loss,.5,alternative='two-sided') if wins+loss else None
            row={'analysis':mode,'section':'matched_random','group1':c,'group2':'existing_matched_random_mean',
                 'n1':len(g),'n2':len(g),'test':'paired_exact_sign_binomial','statistic':wins,
                 'p_raw':float(result.pvalue) if result else None,'p_family':'4 matched-random category tests within '+mode,
                 'effect_name':'mean_paired_LIG_minus_random_mean','effect_size':float(delta.mean()),
                 'ci_low':dc['mean']['ci_low'],'ci_high':dc['mean']['ci_high'],
                 'median_paired_difference':float(np.median(delta)),
                 'median_ci_low':dc['median']['ci_low'],'median_ci_high':dc['median']['ci_high'],
                 'sd_paired_difference':float(delta.std(ddof=1)), 'wins':wins,'losses':loss,'zero_ties':zero,
                 'note':'p tests win probability0.5 among nonzero pairs, NOT a mean-difference null;CI is pointwise paired-mean bootstrap',
                 'ci_method':'Tweet paired percentile bootstrap95%','seed':SEED,'bootstrap_repetitions':B}
            randoms[mode].append(row);tests.append(row)
        values=[np.array([r['faith'] for r in main_group if r['category']==c]) for c in MAIN]
        kw=stats.kruskal(*values);N=sum(map(len,values));eps=max(0.,(kw.statistic-2)/(N-3))
        row={'analysis':mode,'section':'category_omnibus','group1':'three_defined_irony_categories','group2':'',
             'n1':N,'test':'Kruskal_Wallis_tie_corrected','statistic':float(kw.statistic),'df':2,
             'p_raw':float(kw.pvalue),'effect_name':'epsilon_H_squared','effect_size':float(eps),
             'note':'uncertain excluded;rank-distribution interpretation;not automatically a pure median test under unequal shapes'}
        tests.append(row);omnibus[mode]=row
        for j,k in itertools.combinations(range(3),2):
            x,y=values[j],values[k];u=stats.mannwhitneyu(x,y,alternative='two-sided',method='asymptotic',use_continuity=True)
            low,high=bootstrap_cliff(x,y,(mode,MAIN[j],MAIN[k]))
            row={'analysis':mode,'section':'pairwise_category','group1':MAIN[j],'group2':MAIN[k],
                 'n1':len(x),'n2':len(y),'test':'MWU_two_sided_asymptotic_tie_continuity_corrected',
                 'statistic':float(u.statistic),'p_raw':float(u.pvalue),'p_family':'3 MWU pairs within '+mode,
                 'effect_name':'Cliffs_delta_first_minus_second','effect_size':cliff(x,y),
                 'ci_low':low,'ci_high':high,'ci_method':'within-category Tweet bootstrap95%, pointwise',
                 'seed':SEED,'bootstrap_repetitions':B}
            pairs[mode].append(row);tests.append(row)
        for family in [pairs[mode],randoms[mode]]:
            adjusted=holm([r['p_raw'] for r in family])
            for r,p in zip(family,adjusted):r['p_holm']=float(p)
        # Covariate category differences: exploratory KW, predeclared family2.
        category_cov_tests=[]
        for var in ['units','raw_logit']:
            result=stats.kruskal(*[[r[var] for r in main_group if r['category']==c] for c in MAIN])
            entry={'analysis':mode,'section':'covariate_category_KW','model':'','current_label':'main_three',
                   'variable':var,'term':'Kruskal_Wallis','n':len(main_group),'statistic':float(result.statistic),
                   'p_raw':float(result.pvalue),'p_family':'2 exploratory covariate KW within '+mode}
            conf.append(entry);category_cov_tests.append(entry)
        for r,p in zip(category_cov_tests,holm([r['p_raw'] for r in category_cov_tests])):r['p_holm']=float(p)
        unit_correlations[mode]={}
        for c in ['main_three',*CATS]:
            g=main_group if c=='main_three' else [r for r in group if r['category']==c]
            assoc=paired_correlation([r['units'] for r in g],[r['faith'] for r in g],(mode,c,'units_vs_faith'))
            unit_correlations[mode][c]=assoc
            conf.append({'analysis':mode,'section':'unit_count_Faithfulness_association','model':'',
                         'current_label':c,'variable':'units_vs_faith','term':'Spearman','n':len(g),
                         'estimate':assoc['rho'],'ci_low':assoc['ci_low'],'ci_high':assoc['ci_high'],
                         'ci_method':'paired-Tweet percentile bootstrap95%','note':'No asymptotic correlation p used'})
        # Both regression specifications are ALWAYS run, never chosen by p.
        log_units=np.log1p([r['units'] for r in main_group]);logits=np.array([r['raw_logit'] for r in main_group]);y=np.array([r['faith'] for r in main_group])
        z_u=(log_units-log_units.mean())/log_units.std(ddof=0);z_l=(logits-logits.mean())/logits.std(ddof=0)
        basic=[np.ones(len(y)),np.array([r['category']=='situational_irony' for r in main_group],float),
               np.array([r['category']=='other_verbal_irony' for r in main_group],float),z_u]
        for model in ['A_with_baseline_correct','B_without_baseline_correct']:
            columns=basic.copy();names=['Intercept','Situational_minus_Polarity','Other_minus_Polarity','z_log1p_unit_count']
            if model.startswith('A_'):
                columns.append(np.array([r['correct'] for r in main_group],float));names.append('historical_baseline_correct')
            columns.append(z_l);names.append('z_original_class1_logit');X=np.column_stack(columns)
            fit=fit_hc3(X,y)
            meta={k:fit[k] for k in ['n','k','r_squared','adjusted_r_squared','condition_number','max_leverage','vif_non_intercept','predictions_outside_minus1_plus1']}
            meta.update(terms=names,log1p_units_mean=float(log_units.mean()),log1p_units_sd=float(log_units.std(ddof=0)),logit_mean=float(logits.mean()),logit_sd=float(logits.std(ddof=0)),coefficients=[])
            for j,name in enumerate(names):
                row={'analysis':mode,'section':'OLS_HC3_coefficient','model':model,'current_label':'main_three',
                     'variable':'Faithfulness','term':name,'n':len(y),'estimate':float(fit['beta'][j]),
                     'standard_error_HC3':float(fit['se'][j]),'ci_low':float(fit['ci_low'][j]),'ci_high':float(fit['ci_high'][j]),
                     'p_raw':float(fit['p'][j]),'ci_method':'HC3 sandwich asymptotic normal95%, pointwise',
                     'note':'Exploratory coefficient p unadjusted;category contrasts Holm in separate rows'}
                conf.append(row);meta['coefficients'].append(row)
            b=fit['beta'][1:3];cov=fit['cov'][1:3,1:3];W=float(b@np.linalg.solve(cov,b))
            joint={'analysis':mode,'section':'adjusted_category_joint_Wald','model':model,'current_label':'main_three',
                   'variable':'Faithfulness','term':'both_category_coefficients_zero','n':len(y),'statistic':W,'df':2,
                   'p_raw':float(stats.chi2.sf(W,2)),'note':'Exploratory joint category Wald;not causal;unadjusted p'}
            conf.append(joint);meta['joint_category_test']=joint
            contrasts=[]
            for label,a,bindex in [('Situational_minus_Polarity',1,None),('Other_minus_Polarity',2,None),('Situational_minus_Other',1,2)]:
                R=np.zeros(len(names));R[a]=1
                if bindex is not None:R[bindex]=-1
                value=float(R@fit['beta']);se=float(np.sqrt(R@fit['cov']@R))
                row={'analysis':mode,'section':'adjusted_category_contrast','model':model,'current_label':'main_three',
                     'variable':'Faithfulness','term':label,'n':len(y),'estimate':value,'standard_error_HC3':se,
                     'ci_low':value-stats.norm.ppf(.975)*se,'ci_high':value+stats.norm.ppf(.975)*se,
                     'p_raw':float(2*stats.norm.sf(abs(value/se))),'ci_method':'HC3 normal95%, pointwise',
                     'p_family':'3 adjusted category contrasts within '+mode+'/'+model}
                contrasts.append(row);conf.append(row)
            for r,p in zip(contrasts,holm([r['p_raw'] for r in contrasts])):r['p_holm']=float(p)
            meta['contrasts']=contrasts;regressions[mode][model]=meta
    write_csv(OUT/'statistical_results.csv',tests);write_csv(OUT/'confounder_analysis.csv',conf)
    summary={'plan':PLAN,'sample_counts':{mode:{c:sum(r['category']==c and (mode=='Primary' or r['sensitivity']) for r in data) for c in CATS} for mode in PLAN['scope']},
             'descriptives':descriptives,'omnibus':omnibus,'pairwise':pairs,'random_comparisons':randoms,
             'unit_correlations':unit_correlations,'regressions':regressions,
             'software':{'numpy':np.__version__,'scipy':scipy.__version__,'statsmodels_installed':False,'OLS_implementation':'NumPy least squares and documented HC3 formula, no installation'},
             'baseline_preprocess_changed_rows':0,'baseline_snapshot_limit':'Historical prediction revision not pinned;do not reconstruct predictions from class1 logit sign',
             'no_new_model_queries':True,'no_new_random_rank_permutations':True}
    write_json(OUT/'summary.json',summary)
    make_figures(data,summary)
    write_report(summary,conf)
    require(all(sha(ROOT/name)==h for name,h in protected.items()),'Historical file changed')
    write_json(OUT/'verification.json',{'counts_match_prior_summary':True,'all_historical_sha256_unchanged':True,
        'input_preprocessing_identical_for310':True,'all_input_lengths_below128':True,
        'bootstrap_unit':'Tweet','random_baseline_reused_without_rank_simulation':True,
        'analysis_script_sha256':sha(Path(__file__))})
    with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for path in sorted(OUT.iterdir()):
            if path.name!='SHA256SUMS.txt':f.write(f'{sha(path)}  {path.name}\n')
    print(json.dumps({'omnibus':omnibus,'pairwise':pairs,'regression_joint':{mode:{model:r['joint_category_test'] for model,r in mm.items()} for mode,mm in regressions.items()}},ensure_ascii=False,indent=2))


def make_figures(data,s):
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='full800-stats-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    short=['Polarity','Situational','Other verbal','Uncertain\n(separate)']
    colors={'Primary':'#32698c','Sensitivity':'#b7643e'}
    fig,ax=plt.subplots(figsize=(9.5,5))
    for j,mode in enumerate(['Primary','Sensitivity']):
        for i,c in enumerate(CATS):
            d=s['descriptives'][mode][c]['mean'];x=i+(-.1 if j==0 else .1)
            ax.errorbar(x,d['estimate'],yerr=[[d['estimate']-d['ci_low']],[d['ci_high']-d['estimate']]],fmt='o',capsize=4,color=colors[mode],label=mode if i==0 else None)
    ax.axvline(2.5,color='gray',ls='--',lw=.8);ax.axhline(0,color='gray',lw=.8)
    ax.set_xticks(range(4),short);ax.set_ylabel('Mean Faithfulness Spearman (95% Tweet bootstrap CI)')
    ax.set_title('Category association persists descriptively after residual screening')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(OUT/'category_mean_bootstrap_ci.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,mode in zip(axes,['Primary','Sensitivity']):
        g=[r for r in data if (mode=='Primary' or r['sensitivity']) and r['category'] in MAIN]
        for c,color in zip(MAIN,['#5c87ad','#b67b54','#6f9c80']):
            a=[r for r in g if r['category']==c];ax.scatter([r['units'] for r in a],[r['faith'] for r in a],s=15,alpha=.55,label=c.replace('_irony','').replace('_',' '),color=color)
        ax.set_title(mode);ax.set_xlabel('Number of linguistic units');ax.axhline(0,color='gray',lw=.6);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Faithfulness Spearman');axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Unit count and Faithfulness: exploratory association, not causation')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'unit_count_confounder.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True)
    for ax,mode in zip(axes,['Primary','Sensitivity']):
        terms=s['regressions'][mode]['A_with_baseline_correct']['contrasts']
        for i,r in enumerate(terms):
            ax.errorbar(r['estimate'],i,xerr=[[r['estimate']-r['ci_low']],[r['ci_high']-r['estimate']]],fmt='o',capsize=4,color=colors[mode])
        ax.set_yticks(range(3),['Situational − Polarity','Other − Polarity','Situational − Other']);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--',lw=.8)
        ax.set_title(mode);ax.set_xlabel('Adjusted mean difference (HC3 pointwise 95% CI)');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Exploratory adjusted category contrasts; reference: Polarity')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'adjusted_category_contrasts.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.5,5))
    for j,mode in enumerate(['Primary','Sensitivity']):
        for i,r in enumerate(s['random_comparisons'][mode]):
            x=i+(-.1 if j==0 else .1);v=r['effect_size']
            ax.errorbar(x,v,yerr=[[v-r['ci_low']],[r['ci_high']-v]],fmt='o',capsize=4,color=colors[mode],label=mode if i==0 else None)
    ax.axhline(0,color='gray',ls='--',lw=.8);ax.axvline(2.5,color='gray',ls='--',lw=.8);ax.set_xticks(range(4),short)
    ax.set_ylabel('Paired LIG − stored Random mean (95% Tweet bootstrap CI)')
    ax.set_title('LIG advantage over matched random ranking; Tweet is the unit')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(OUT/'matched_random_paired_advantage.png',dpi=200);plt.close(fig)


def write_report(s,conf):
    f=lambda v:f'{v:.4g}'
    desc_lines=[];pair_lines=[];reg_lines=[];random_lines=[];cov_lines=[]
    for mode in PLAN['scope']:
        for c,d in s['descriptives'][mode].items():
            n=s['sample_counts'][mode][c];v=d['mean'];med=d['median'];sd=d['sd']
            desc_lines.append(f"| {mode} | {c} | {n} | {v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}] | {med['estimate']:.4f} [{med['ci_low']:.4f}, {med['ci_high']:.4f}] | {sd['estimate']:.4f} [{sd['ci_low']:.4f}, {sd['ci_high']:.4f}] |")
        for r in s['pairwise'][mode]:
            sig='显著' if r['p_holm']<.05 else '不显著'
            pair_lines.append(f"| {mode} | {r['group1']} vs {r['group2']} | {f(r['p_raw'])} | {f(r['p_holm'])} | {r['effect_size']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {sig} |")
        for model,meta in s['regressions'][mode].items():
            for r in meta['contrasts']:
                reg_lines.append(f"| {mode} | {model} | {r['term']} | {r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {f(r['p_raw'])} | {f(r['p_holm'])} |")
        for r in s['random_comparisons'][mode]:
            random_lines.append(f"| {mode} | {r['group1']} | {r['effect_size']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {r['wins']}/{r['wins']+r['losses']} | {f(r['p_raw'])} | {f(r['p_holm'])} |")
        for c in CATS:
            def v(var):return {r['term']:r for r in conf if r['analysis']==mode and r['section']=='category_covariate_distribution' and r['current_label']==c and r['variable']==var}
            u=v('linguistic_unit_count');l=v('original_class1_logit');correct=v('baseline_correctness')['mean']
            cov_lines.append(f"| {mode} | {c} | {u['mean']['estimate']:.2f} / {u['median']['estimate']:.1f} | {correct['estimate']:.1%} [{correct['ci_low']:.1%}, {correct['ci_high']:.1%}] | {l['mean']['estimate']:.3f} / {l['median']['estimate']:.3f} / {l['sd']['estimate']:.3f} |")
    conclusions=[]
    for mode in PLAN['scope']:
        kw=s['omnibus'][mode];conclusions.append(f"- {mode}：Kruskal–Wallis H={kw['statistic']:.4f}、df=2、p={f(kw['p_raw'])}，epsilon_H²={kw['effect_size']:.4f}。")
        sig=[r['group1']+' vs '+r['group2'] for r in s['pairwise'][mode] if r['p_holm']<.05]
        nonsig=[r['group1']+' vs '+r['group2'] for r in s['pairwise'][mode] if r['p_holm']>=.05]
        conclusions.append(f"- {mode} Holm后显著的MWU比较：{'; '.join(sig) or '无'}；不显著：{'; '.join(nonsig) or '无'}。不显著不等于两类等同。")
        for model,r in s['regressions'][mode].items():
            p=r['joint_category_test']['p_raw'];conclusions.append(f"- {mode}/{model}：调整后的类别联合Wald p={f(p)}；{'在该探索性设定下仍有类别关联' if p<.05 else '在该探索性设定下未检出联合类别关联'}，不能作因果结论。")
    assoc_lines=[]
    for mode,dd in s['unit_correlations'].items():
        for c,r in dd.items():assoc_lines.append(f"| {mode} | {c} | {r['rho']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |")
    joint_lines=[]
    for mode,mm in s['regressions'].items():
        for model,r in mm.items():joint_lines.append(f"| {mode} | {model} | {r['n']} | {r['r_squared']:.3f} | {r['joint_category_test']['statistic']:.3f} | {f(r['joint_category_test']['p_raw'])} | {r['condition_number']:.2f} | {max(r['vif_non_intercept']):.2f} |")
    report=f'''# 800步全量 Faithfulness 正式统计分析

## 结果概览

{chr(10).join(conclusions)}

Primary是310条mapping-valid，其中三类明确irony275、uncertain35；Sensitivity严格双残差筛选215，其中三类191、uncertain24。与已完成汇总的每类人数、均值逐项核对一致。uncertain不参与KW、类别MWU或类别回归，独立描述及random比较。本轮没有模型推理、masking、LIG或新random-rank置换；历史数据及冻结标签未改。

## 统计方案与推断单位

analysis_plan.json在推断前封存：双侧检验alpha=.05；每套分析的3个MWU为一个Holm家族，无论KW是否显著都完整报告。KW校正ties；MWU采用asymptotic、ties和continuity校正。Cliff's delta为P(第一类>第二类)−P(第一类<第二类)，正值支持第一类更高。KW另报epsilon_H²=max(0,(H−k+1)/(N−k))作为描述性总体秩效应。

全部bootstrap按Tweet有放回重采样，固定seed={SEED}、10000次；各类别内抽Tweet用于类别描述与Cliff效应，配对随机差值及相关系数重采样同一Tweet索引。95%CI为percentile线性分位，属于**pointwise CI，不是Holm调整后的同时区间**；不按CI是否好看切换方法。Primary与Sensitivity重叠，不能把两套显著结果当作独立复制或对它们做独立两样本检验。

## 类别描述与bootstrap不确定性

| 分析 | 类别 | n | mean [95%CI] | median [95%CI] | SD [95%CI] |
|---|---|---:|---|---|---|
{chr(10).join(desc_lines)}

## 三类两两比较

| 分析 | 比较（第一类−第二类） | 原始p | Holm p | Cliff δ [95%CI] | 结论(alpha=.05) |
|---|---|---:|---:|---|---|
{chr(10).join(pair_lines)}

KW/MWU主要反映分布/秩差异；各组形状或离散程度不完全相同时，不能把显著结果仅表述为“中位数不同”。Cliff效应给出方向与概率优势差，不随意套用效应大小分级标签。CI未同时校正，正式两两显著性判断依据Holm p。

## 潜在混杂因素

| 分析 | 类别 | 单位数mean / median | 历史baseline正确比例 [bootstrap95%CI] | class1 raw logit mean / median / SD |
|---|---|---|---|---|
{chr(10).join(cov_lines)}

所有样本gold二分类均为irony，因此这里的“正确比例”是这一正类子集的召回率/条件正确率，不是完整784条的整体accuracy。来源是baseline_results.csv，索引和原文逐条相符。按baseline.py的预处理函数，310条输入均没有改变；已有token长度检查确认均不触发128截断。不过baseline CSV未记录独立model revision，不能用class1 raw logit>0虚构当前预测。我们使用明确标注的历史baseline预测，并将版本来源限制保留。

原class1 raw logit来自正式800结果，绝不以概率或baseline logit替代。单位数和logit的各类完整SD/CI、探索性两项KW（每套内Holm2）均在confounder_analysis.csv；预测正确率仅描述，不临时选择额外分类检验。

### 单位数与Faithfulness

| 分析 | 范围 | Spearman rho [Tweet bootstrap95%CI] |
|---|---|---|
{chr(10).join(assoc_lines)}

这里报告相关性及配对bootstrap CI，不依赖小样本的相关系数渐近p。pooled相关可能混入类别组成；同类内相关也不能证明长度导致忠实度变化。

## 探索性多变量回归

因变量为原始尺度Faithfulness rho。Polarity作参照；仅三类明确irony。预先固定两种模型且全部报告：

- A：rho ~ 1 + Situational + Other + z(log(1+单位数)) + 历史baseline_correct + z(原class1 logit)。
- B：去掉历史baseline_correct，其余相同，用于观察来源限制及其与logit相关的影响，不按p选择更好看的模型。

z标准化在各分析的主三类样本内进行，ddof=0；binary正确性不标准化。没有新增非线性项、交互或事后删样本。本地没有statsmodels，未安装依赖：使用NumPy OLS和已核对的HC3 sandwich公式；95%CI与p采用渐近normal z，类别联合检验为2df Wald chi-square。HC3修正异方差标准误，不修复遗漏变量、非线性或因果识别问题。

| 分析 | 模型 | n | R² | 类别联合Wald | 联合p（探索性未校正） | X条件数 | 最大VIF |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(joint_lines)}

| 分析 | 模型 | 类别条件均值差 | 系数 [HC3 95%CI] | 原始p | Holm p（三个对比） |
|---|---|---|---|---:|---:|
{chr(10).join(reg_lines)}

全部系数、标准误、CI、p、标准化参数、leverage、VIF及越界预测数均保存于CSV/summary。单个系数与联合Wald的p为探索性未校正，类别三对对比在各模型/分析内做Holm3；不把跨多个模型出现一次p<.05当作确认性证据。预测正确性与raw logit都是同一模型的输出，可能高度相关，也可能位于类别和Faithfulness关联的下游，不能一律当作因果意义上的“混杂”。结论是条件关联，不是反讽机制的因果效应。

## Matched random-ranking：以Tweet为单位的配对比较

直接读取已有每条800步结果的random_mean，没有生成任何新rank排列。对每条定义d=LIG rho−该Tweet已存random均值，bootstrap保留配对。p使用双侧exact sign/binomial：H0为非零d中胜率=.5，零差容差1e-12；**这不是检验mean(d)=0的p值**。mean差的CI来自配对Tweet bootstrap。每套分析四个类别random比较使用Holm4，uncertain仍为独立问题，不混入三类KW。

| 分析 | 类别 | mean配对差 [bootstrap95%CI] | 正差数/非零数 | sign test原始p | Holm p |
|---|---|---|---:|---:|---:|
{chr(10).join(random_lines)}

每次随机排列不是一条独立Tweet，不能把10000次当样本量。本次推断条件于已保存的有限Monte Carlo随机均值，不额外估计其生成误差。更高于random不代表解释符合人类语义，也不等于模型分类准确。显著与不显著均按上述预先规则解释，不调整baseline或筛选条件。

## 局限与Midterm表述

- 研究对象是固定测试集和当前模型、PAD reference、linguistic-unit mask；bootstrap代表对Tweet重抽样的经验不确定性，不涵盖模型训练随机性、标注错误、baseline/扰动选择或数值积分系统误差。
- Primary保留高残差，Sensitivity按既定旧双阈值删选，二者不是独立确认数据。残差小也不保证归因排序稳定；没有为本轮统计另跑模型。
- 当前细类是冻结的人机修订标签，含先前pilot/讨论暴露，不是官方细粒度gold；Tweet也可能来自相关话题/作者，缺少可靠作者/主题簇信息时采用Tweet独立假设可能低估相关性。
- OLS面对有界、可能非线性的rho；HC3仅提供异方差稳健渐近推断。模型设定固定、没有交互搜索；未测变量和预测记录版本限制仍在。
- 95%bootstrap CI为pointwise，p校正按声明的检验家族，不保证所有描述/模型在一个全局检验族下的错误率。Primary为主要推断，Sensitivity与所有回归作稳健性/探索性补充。

推荐Midterm先展示类别mean+bootstrap CI及明确的Holm两两结论，再展示调整后系数图；不要只展示未调整均值或挑选显著回归。统计图均由本次实际数据生成，uncertain用分隔线独立显示。报告不显著结果，不把“未显著”写成“没有任何差异”。

## 方法来源与复现

{chr(10).join('- ['+k+']('+v+')' for k,v in REFERENCES.items())}

analysis_plan.json记录种子、定义和输入保护哈希；统计脚本不导入模型库，复核原311/310/215及各类人数和均值，最后核对全部历史文件SHA。statistical_results.csv含检验/描述/效应CI；confounder_analysis.csv含混杂分布、相关、全部系数/对比。没有安装依赖或修改旧文件。输出另存，本轮结束。
'''
    with (OUT/'statistical_analysis.md').open('x',encoding='utf-8') as f:f.write(report)


if __name__=='__main__':main()
