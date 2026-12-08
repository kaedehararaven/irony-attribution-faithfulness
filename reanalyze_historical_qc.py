"""Read-only historical vector reanalysis. No model/runner imports or inference.

Creates a new output directory exclusively; no user rules/results are edited.
Proposed QC decisions never inspect Faithfulness values.
"""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/numerical_qc_protocol'
LABELS=ROOT/'annotation_full_311_v03_human_revision_01/irony_test_311_labels_v03_human_revision_01.csv'
ABS=.005
REL=.01
WARN=.05
NEAR=.01
RANK=.99
MAX_CHANGE=.01


def require(ok, message):
    if not ok:raise ValueError(message)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_json(p,obj):
    with p.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def rho(a,b):
    if a is None or b is None:return None,'missing_vector'
    if len(a)!=len(b):return None,'length_mismatch'
    if len(a)<2:return None,'insufficient_units'
    if not np.isfinite(a).all() or not np.isfinite(b).all():return None,'nonfinite'
    if len(set(a))<2 or len(set(b))<2:return None,'constant_vector'
    value=float(spearmanr(a,b).statistic)
    return (value,None) if math.isfinite(value) else (None,'undefined')


def residual_pass(absolute,relative,difference):
    # PROPOSED near-zero exception; retain and separately report strict rule.
    return absolute<=ABS and (abs(difference)<NEAR or relative<=REL)


def pair_metrics(a,b):
    same_ids=a['run']['input_ids']==b['run']['input_ids']
    require(same_ids,'Different input token IDs across resolutions')
    x,y=a['run']['token_attributions'],b['run']['token_attributions']
    special=a['run']['special_tokens_mask']
    require(special==b['run']['special_tokens_mask'],'Different special token masks')
    tr,te=rho([v for v,s in zip(x,special) if not s],[v for v,s in zip(y,special) if not s])
    wr,we=rho(a['words'],b['words'])
    tm=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    wm=float(np.max(np.abs(np.asarray(a['words'])-np.asarray(b['words'])))) if a['words'] is not None and b['words'] is not None else None
    stable=tr is not None and tr>=RANK and tm<=MAX_CHANGE and wr is not None and wr>=RANK and wm is not None and wm<=MAX_CHANGE
    faith_change=abs(a['faith']-b['faith']) if a['faith'] is not None and b['faith'] is not None else None
    return {'from_steps':a['run']['n_steps'],'to_steps':b['run']['n_steps'],
            'token_rank_spearman':tr,'token_rank_reason':te,'max_abs_token_difference':tm,
            'unit_rank_spearman':wr,'unit_rank_reason':we,'max_abs_unit_difference':wm,
            'faithfulness_absolute_change':faith_change,
            'delta_absolute_increased':b['run']['absolute_delta']>a['run']['absolute_delta'],
            'token_and_unit_stable_proposed':stable,
            'both_residual_pass_strict':a['strict'] and b['strict'],
            'both_residual_pass_proposed':a['residual'] and b['residual']}


def decide(runs,pairs,mapping_status):
    """NO faithfulness fields accessed: only residuals/endpoint and vector QC."""
    if 200 not in runs:return {'status':'Not_assessed','selected_steps':None,'reason':'No compatible 200-step run'}
    if mapping_status!='valid':return {'status':'Review','selected_steps':None,'reason':'Linguistic-unit mapping missing/invalid; cannot certify unit stability'}
    valid=lambda n:runs[n]['endpoint_ok'] and runs[n]['finite_ok'] and runs[n]['residual']
    stable=lambda lo,hi: bool(pairs.get((lo,hi),{}).get('token_and_unit_stable_proposed'))
    if 400 not in runs:
        if 100 in runs and valid(200) and stable(100,200):
            return {'status':'Pass','selected_steps':200,'reason':'200 residual and existing 100/200 vector stability verified; no contrary finer run'}
        return {'status':'Review','selected_steps':None,'reason':'400-step check needed: residual failure or missing/unstable independent resolution'}
    if valid(400) and stable(200,400):
        return {'status':'Pass','selected_steps':200 if valid(200) else 400,
                'reason':'200/400 vector stability verified; choose lowest qualifying resolution in the verified pair'}
    if 800 not in runs:
        return {'status':'Review','selected_steps':None,'reason':'400 residual or 200/400 stability not sufficient; 800 check proposed, not executed'}
    if valid(800) and stable(400,800):
        return {'status':'Pass','selected_steps':400 if valid(400) else 800,
                'reason':'400/800 vector stability verified; choose lowest qualifying resolution in that pair'}
    return {'status':'Unresolved','selected_steps':None,'reason':'Existing 800-step evidence still does not meet residual/vector-stability checks; retain all records'}


def distribution(values):
    a=np.asarray([v for v in values if v is not None],dtype=float)
    if len(a)==0:return {'n':0}
    return {'n':len(a),'min':float(a.min()),'mean':float(a.mean()),'median':float(np.median(a)),
            'p90':float(np.quantile(a,.9)),'max':float(a.max())}


def collect():
    labels=read_csv(LABELS);base=read_csv(ROOT/'baseline_results.csv')
    label={int(r['tweet_eval_index']):r for r in labels}
    require(len(label)==311 and dict(Counter(r['current_label'] for r in labels))=={'polarity_contrast':157,'situational_irony':56,'other_verbal_irony':63,'uncertain':35},'Frozen labels differ')
    require(sha(LABELS)==sha(ROOT/'outputs/random_attribution_baseline/frozen_labels.csv'),'Label freeze mismatch')
    qc_summary=json.loads((ROOT/'outputs/lig_quality_control_summary.json').read_text())
    provenance=[]
    for name in ['lig_quality_control','lig_targeted_convergence','random50_lig_stability','word_faithfulness_stability']:
        d=json.loads((ROOT/f'outputs/{name}_summary.json').read_text())
        require(d['model']==qc_summary['model'] and d['snapshot_revision']==qc_summary['snapshot_revision'],'Different model metadata')
        if 'settings' in d:require(d['settings']==qc_summary['settings'],'Different LIG settings')
        for fname in ['lig_core.py','validate_word_units.py','boundary_sensitivity.py']:
            hashes={h for p,h in d['protected_sha256'].items() if Path(p).name==fname}
            require(hashes=={sha(ROOT/fname)},f'Historical source changed: {name}/{fname}')
        provenance.append(name)
    mappings={}; masks={}; claimed_words={}; claimed_faith={}; cases={}; excluded=[]
    # Full preflight contains saved assignments for ALL 311; no retokenization.
    for m in json.loads((ROOT/'outputs/full_dataset_preflight/mapping_preflight_311.json').read_text()):
        mappings[m['test_index']]={'assignments':m['assigned_token_indices'],'errors':m['mapping_errors'],
                                  'token_ids':[t['token_id'] for t in m['validation']['token_mapping']],
                                  'units':m['validation']['units'],'approx':bool(m['boundary_tokens'])}
    def add(i,run,source,cohort):
        key=(i,run['n_steps']);run=dict(run)
        require(run.get('status','success')=='success','Historical failed run cannot silently enter numerical summaries')
        if key in cases:
            old=cases[key]['run']
            for field in ['input_ids','token_attributions','signed_delta','absolute_delta','relative_delta','original_logit','baseline_logit']:
                require(old[field]==run[field],f'Conflicting duplicate {key}/{field}')
            cases[key]['sources'].add(source);cases[key]['cohorts'].add(cohort)
        else:cases[key]={'run':run,'sources':{source},'cohorts':{cohort}}
    for name,cohort in [('lig_quality_control','qc20'),('lig_targeted_convergence','targeted10'),('random50_lig_stability','random50')]:
        for r in read_csv(ROOT/f'outputs/{name}.csv'):
            i=int(r['test_index']);require(r['text']==base[i]['text'],'Source text differs')
            for run in json.loads(r['runs']):add(i,run,f'outputs/{name}.csv',cohort)
            if name=='random50_lig_stability':
                units=json.loads(r['units']);tm=json.loads(r['token_mapping'])
                mappings[i]={'assignments':[u['assigned_token_indices'] for u in units],
                             'errors':json.loads(r['mapping_errors']),'token_ids':[t['token_id'] for t in tm],
                             'units':units,'approx':r['boundary_approximation']=='True'}
                masks[i]=json.loads(r['masking_logit_differences'])
                for step in [200,400]:
                    claimed_words[i,step]=json.loads(r[f'word_attributions_{step}'])
                    claimed_faith[i,step]=float(r[f'faithfulness_{step}'])
    for r in read_csv(ROOT/'outputs/word_faithfulness_stability.csv'):
        i=int(r['test_index']);units=json.loads(r['units']);tm=json.loads(r['token_mapping'])
        mappings[i]={'assignments':[u['assigned_token_indices'] for u in units],
                     'errors':json.loads(r['errors']) if r['status']!='success' else [],
                     'token_ids':[t['token_id'] for t in tm],'units':units,'approx':r['boundary_approximation']=='True'}
        if r['status']=='success':
            masks[i]=json.loads(r['masking_logit_differences'])
            for step in [100,200,400,800]:
                claimed_words[i,step]=json.loads(r[f'word_attributions_{step}'])
                claimed_faith[i,step]=float(r[f'faithfulness_{step}'])
    # Legacy masking may be reused here only for endpoint-validated 145/146.
    for r in read_csv(ROOT/'outputs/boundary_sensitivity.csv'):
        if int(r['test_index']) in [145,146]:
            masks[int(r['test_index'])]=[u['logit_difference'] for u in json.loads(r['units'])]
    pilot=json.loads((ROOT/'outputs/full_dataset_preflight/pilot_three_results.json').read_text())
    for r in pilot['results']:
        i=r['test_index'];require(r['status']=='success','Pilot failure must be handled explicitly')
        add(i,r['run'],'outputs/full_dataset_preflight/pilot_three_results.json','fresh3')
        masks[i]=r['masking_logit_differences'];claimed_words[i,200]=r['word_attributions'];claimed_faith[i,200]=r['spearman']
    # Corrected endpoint20 rows are diagnostic context, never selected as formal steps.
    endpoints=json.loads((ROOT/'outputs/lig_endpoint_fix_summary.json').read_text())
    for r in read_csv(ROOT/'outputs/lig_endpoint_fix.csv'):
        i,n=int(r['test_index']),int(r['n_steps'])
        if (i,n) in cases:
            require(json.loads(r['token_attributions'])==cases[i,n]['run']['token_attributions'],'Endpoint duplicate attribution differs')
            require(float(r['captum_delta_signed'])==cases[i,n]['run']['signed_delta'],'Endpoint duplicate delta differs')
            cases[i,n]['sources'].add('outputs/lig_endpoint_fix.csv')
            continue
        e=endpoints['endpoint_measurements'][str(i)]
        run={'status':'success','n_steps':n,'input_ids':e['input_ids'],'token_attributions':json.loads(r['token_attributions']),
             'special_tokens_mask':[1]+[0]*(len(e['input_ids'])-2)+[1],
             'signed_delta':float(r['captum_delta_signed']),'absolute_delta':float(r['captum_delta_absolute']),
             'relative_delta':float(r['relative_delta']),'logit_difference':float(r['fixed_logit_difference']),
             'original_logit':float(r['original_class1_logit']),'baseline_logit':float(r['fixed_baseline_logit']),
             'actual_path_start_logit':float(r['actual_path_start_logit']),'actual_path_end_logit':e['actual_path_end_logit'],
             'baseline_endpoint_gap':float(r['endpoint_gap']),'original_logit_change':float(r['original_logit_change']),
             'elapsed_seconds':float(r['elapsed_seconds']),'actual_positions_audit_passed':True}
        add(i,run,'outputs/lig_endpoint_fix.csv','endpoint_diagnostic')
    for name in ['boundary_sensitivity','lig_convergence']:
        old=read_csv(ROOT/f'outputs/{name}.csv')
        excluded.append({'file':f'outputs/{name}.csv','rows':len(old),'reason':'Pre-position-fix completeness endpoint incompatible; excluded from corrected QC rates. Only endpoint-verified legacy masks for 145/146 reused, not old deltas.'})
    for (i,n),c in cases.items():
        r=c['run'];a=r['token_attributions'];difference=r['original_logit']-r['baseline_logit']
        require(abs(difference-r['logit_difference'])<1e-12,'Stored difference mismatch')
        require(abs(r['absolute_delta']-abs(r['signed_delta']))<1e-12,'Delta sign/absolute mismatch')
        require(abs(r['relative_delta']-abs(r['signed_delta'])/max(abs(difference),1e-8))<1e-10,'Relative denominator changed')
        require(abs(sum(a)-difference-r['signed_delta'])<2e-5,'Delta/attribution inconsistency')
        endpoint_gap=max(abs(r['actual_path_start_logit']-r['baseline_logit']),abs(r['actual_path_end_logit']-r['original_logit']))
        c['endpoint_ok']=endpoint_gap<=1e-6 and abs(r['original_logit_change'])<=1e-6 and r['actual_positions_audit_passed']
        c['finite_ok']=all(math.isfinite(v) for v in a+[r['signed_delta'],r['original_logit'],r['baseline_logit']])
        c['strict']=r['absolute_delta']<=ABS and r['relative_delta']<=REL
        c['residual']=residual_pass(r['absolute_delta'],r['relative_delta'],difference)
        c['words']=None;c['faith']=None;c['faith_reason']='masking_or_mapping_unavailable';c['mapping_status']='missing_saved_mapping'
        m=mappings.get(i)
        if m:
            c['mapping_status']='invalid' if m['errors'] else 'valid'
            if not m['errors']:
                require(m['token_ids']==r['input_ids'],f'Mapping token IDs changed {i}/{n}')
                flat=[k for group in m['assignments'] for k in group]
                require(sorted(flat)==[k for k,special in enumerate(r['special_tokens_mask']) if not special],'Token not assigned exactly once')
                c['words']=[sum(a[k] for k in group) for group in m['assignments']]
                if (i,n) in claimed_words:require(c['words']==claimed_words[i,n],'Stored signed aggregation mismatch')
                if i in masks:
                    c['faith'],c['faith_reason']=rho(c['words'],masks[i])
                    if (i,n) in claimed_faith:require(c['faith'] is not None and abs(c['faith']-claimed_faith[i,n])<1e-12,'Stored faithfulness differs')
        c['endpoint_gap']=endpoint_gap
    return cases,mappings,masks,label,provenance,excluded


def main():
    require(not OUT.exists(),'Output exists; refusing overwrite')
    cases,mappings,masks,label,provenance,excluded=collect()
    by_id={}
    for (i,n),r in cases.items():by_id.setdefault(i,{})[n]=r
    all_pairs={};decisions={}
    for i,runs in by_id.items():
        ps={}
        for lo,hi in [(20,100),(100,200),(200,400),(400,800)]:
            if lo in runs and hi in runs:ps[lo,hi]=pair_metrics(runs[lo],runs[hi])
        all_pairs[i]=ps
        decisions[i]=decide(runs,ps,runs[200]['mapping_status'] if 200 in runs else 'missing')
    rows=[]
    base=read_csv(ROOT/'baseline_results.csv')
    for (i,n),c in sorted(cases.items()):
        r=c['run'];ps=all_pairs[i]
        previous=next((ps[p] for p in [(400,800),(200,400),(100,200),(20,100)] if p[1]==n and p in ps),None)
        row={'test_index':i,'true_binary_label':int(base[i]['true_label']),
             'current_label':label[i]['current_label'] if i in label else 'binary_non_irony',
             'n_steps':n,'data_available':True,'sources':sorted(c['sources']),'cohorts':sorted(c['cohorts']),
             'signed_delta':r['signed_delta'],'absolute_delta':r['absolute_delta'],'relative_delta':r['relative_delta'],
             'target_logit_difference':r['logit_difference'],'denominator_warning_lt_0_05':abs(r['logit_difference'])<WARN,
             'near_zero_lt_0_01':abs(r['logit_difference'])<NEAR,'endpoint_max_abs_gap':c['endpoint_gap'],
             'original_logit_change':r['original_logit_change'],'endpoint_and_original_consistent':c['endpoint_ok'],
             'finite_attributions':c['finite_ok'],'historical_strict_residual_pass':c['strict'],
             'proposed_near_zero_aware_residual_pass':c['residual'],
             'absolute_threshold_ratio':r['absolute_delta']/ABS,'relative_threshold_ratio':r['relative_delta']/REL,
             'mild_absolute_exceedance_1_to_1_5x':ABS<r['absolute_delta']<=1.5*ABS,
             'mild_relative_exceedance_1_to_1_5x':REL<r['relative_delta']<=1.5*REL,
             'mapping_status':c['mapping_status'],'boundary_approximation':mappings.get(i,{}).get('approx'),
             'unit_count':len(c['words']) if c['words'] is not None else None,
             'faithfulness_spearman':c['faith'],'faithfulness_undefined_reason':c['faith_reason'],
             'comparison_from_steps':previous['from_steps'] if previous else None,
             'token_rank_spearman':previous['token_rank_spearman'] if previous else None,
             'token_rank_reason':previous['token_rank_reason'] if previous else 'no_adjacent_resolution',
             'max_abs_token_difference':previous['max_abs_token_difference'] if previous else None,
             'unit_rank_spearman':previous['unit_rank_spearman'] if previous else None,
             'unit_rank_reason':previous['unit_rank_reason'] if previous else 'no_adjacent_resolution',
             'max_abs_unit_difference':previous['max_abs_unit_difference'] if previous else None,
             'faithfulness_absolute_change':previous['faithfulness_absolute_change'] if previous else None,
             'absolute_delta_increased_from_previous':previous['delta_absolute_increased'] if previous else None,
             'token_and_unit_stable_proposed':previous['token_and_unit_stable_proposed'] if previous else None,
             'proposed_tweet_status':decisions[i]['status'],'proposed_selected_steps':decisions[i]['selected_steps'],
             'proposed_status_reason':decisions[i]['reason'],'historical_lig_seconds':r['elapsed_seconds']}
        rows.append(row)
    for i in sorted(set(label)-set(by_id)):
        row=dict.fromkeys(rows[0],None)
        row.update(test_index=i,true_binary_label=1,current_label=label[i]['current_label'],n_steps=200,data_available=False,
                   sources=[],cohorts=[],mapping_status='invalid' if mappings[i]['errors'] else 'preflight_valid_no_run',
                   proposed_tweet_status='Not_assessed',proposed_status_reason='No saved compatible LIG; not a zero score')
        rows.append(row)
    def rates(cohort,steps,irony_only=False):
        g=[c for (i,n),c in cases.items() if n==steps and (cohort=='all_deduplicated' or cohort in c['cohorts']) and (not irony_only or i in label)]
        return {'n':len(g),'strict_pass_count':sum(c['strict'] for c in g),
                'strict_pass_rate':sum(c['strict'] for c in g)/len(g) if g else None,
                'absolute_only_pass_count':sum(c['run']['absolute_delta']<=ABS for c in g),
                'relative_only_pass_count':sum(c['run']['relative_delta']<=REL for c in g),
                'proposed_near_zero_residual_pass_count':sum(c['residual'] for c in g),
                'absolute_delta':distribution([c['run']['absolute_delta'] for c in g]),
                'relative_delta':distribution([c['run']['relative_delta'] for c in g])}
    pair_reports={}
    for lo,hi in [(100,200),(200,400),(400,800)]:
        g=[{'test_index':i,'is_irony311':i in label,**p} for i,ps in all_pairs.items() for key,p in ps.items() if key==(lo,hi)]
        usable=[p for p in g if p['unit_rank_spearman'] is not None]
        # Counterexamples concern jointly small residuals at BOTH resolutions.
        low_unstable=[p for p in usable if p['both_residual_pass_strict'] and (p['token_rank_spearman']<RANK or p['unit_rank_spearman']<RANK)]
        low_to_unstable=[p for p in usable if cases[p['test_index'],hi]['strict'] and (p['token_rank_spearman']<RANK or p['unit_rank_spearman']<RANK)]
        high_stable=[p for p in usable if not p['both_residual_pass_strict'] and p['token_rank_spearman']>=RANK and p['unit_rank_spearman']>=RANK]
        max_res=[max(cases[p['test_index'],lo]['run']['absolute_delta'],cases[p['test_index'],hi]['run']['absolute_delta']) for p in usable]
        drift=[1-min(p['token_rank_spearman'],p['unit_rank_spearman']) for p in usable]
        assoc,reason=rho(max_res,drift)
        pair_reports[f'{lo}_{hi}']={'token_pairs':len(g),'unit_pairs':len(usable),
                'absolute_delta_increased_indices':[p['test_index'] for p in g if p['delta_absolute_increased']],
                'token_ranking':distribution([p['token_rank_spearman'] for p in g]),
                'unit_ranking':distribution([p['unit_rank_spearman'] for p in usable]),
                'faithfulness_absolute_change':distribution([p['faithfulness_absolute_change'] for p in usable]),
                'both_small_residual_but_rank_unstable':low_unstable,
                'higher_step_small_residual_but_rank_unstable':low_to_unstable,
                'large_residual_but_both_ranks_stable':high_stable,
                'descriptive_abs_residual_vs_rank_drift':{'spearman':assoc,'undefined_reason':reason,'n':len(usable),'no_hypothesis_test':True},
                'pairs':g}
    strict_rates={cohort:{str(n):rates(cohort,n) for n in [100,200,400,800]}
                  for cohort in ['random50','qc20','targeted10','fresh3','all_deduplicated']}
    irony_rates={str(n):rates('all_deduplicated',n,True) for n in [100,200,400,800]}
    summary={'recorded_at_local':datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
             'protocol_status':'PROPOSED; not frozen or executed on remaining samples',
             'frozen_label_sha256':sha(LABELS),'settings':json.loads((ROOT/'outputs/lig_quality_control_summary.json').read_text())['settings'],
             'source_integrity_checked':provenance,'excluded_legacy_qc_records':excluded,
             'unique_corrected_historical_tweets':len(by_id),'unique_corrected_irony311_tweets':len(set(by_id)&set(label)),
             'deduplicated_run_count':len(cases),'rows_including_311_unmeasured_placeholders':len(rows),
             'strict_historical_rates_by_cohort':strict_rates,'irony311_measured_subset_rates':irony_rates,
             'pair_reanalysis':pair_reports,
             'mild_exceedance_definition':'Reporting only: >1 and <=1.5 times the original threshold; does not relax pass limits.',
             'mild_exceedance_200':[{'index':r['test_index'],'absolute_delta':r['absolute_delta'],'relative_delta':r['relative_delta'],'absolute_ratio':r['absolute_threshold_ratio'],'relative_ratio':r['relative_threshold_ratio']} for r in rows if r['data_available'] and r['n_steps']==200 and (r['mild_absolute_exceedance_1_to_1_5x'] or r['mild_relative_exceedance_1_to_1_5x'])],
             'denominator_warning_200_indices':[i for (i,n),c in cases.items() if n==200 and abs(c['run']['logit_difference'])<WARN],
             'near_zero_200_indices':[i for (i,n),c in cases.items() if n==200 and abs(c['run']['logit_difference'])<NEAR],
             'all_saved_endpoints_consistent':all(c['endpoint_ok'] for c in cases.values()),
             'all_saved_attributions_finite':all(c['finite_ok'] for c in cases.values()),
             'proposed_decisions_irony311':{str(i):decisions.get(i,{'status':'Not_assessed','selected_steps':None,'reason':'No corrected historical 200 run'}) for i in sorted(label)},
             'proposed_status_counts_irony311':dict(Counter(decisions[i]['status'] if i in decisions else 'Not_assessed' for i in label)),
             'known_mapping_invalid_irony311':[i for i in label if mappings[i]['errors']],
             'thresholds':{'absolute_delta':ABS,'relative_delta':REL,'denominator_warning':WARN,'near_zero_relative_nonbinding':NEAR,'rank_min':RANK,'token_max_abs_change':MAX_CHANGE,'proposed_unit_max_abs_change':MAX_CHANGE,'endpoint_tolerance':1e-6},
             'new_model_queries':0,'new_lig_runs':0,'new_masking_runs':0,
             'limitations':['Historical QC20 and targeted10 are enriched/nonrandom; never pool for a population pass-rate estimate.',
                            'Random50 is sampled from the remaining 764 test cases, including non-irony; measured irony subset is small.',
                            'Pass under the proposed protocol is a screen, not proof of true path integral accuracy.',
                            'Missing unit mapping/stability and unmeasured cases stay NA, never replaced by zero.',
                            'Protocol decisions ignore Faithfulness level, sign, change or category; only numerical checks determine chosen resolution.']}
    skip={'.git','.venv','venv','node_modules','__pycache__','.pytest_cache','.cache'}
    protected={}
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in skip]
        for name in files:
            p=Path(folder)/name;protected[str(p.relative_to(ROOT))]=sha(p)
    OUT.mkdir()
    with (OUT/'historical_qc_reanalysis.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    summary['protected_sha256']=protected
    summary['all_historical_files_unchanged']=all(sha(ROOT/p)==h for p,h in protected.items())
    require(summary['all_historical_files_unchanged'],'Historical file mutated')
    write_json(OUT/'historical_qc_reanalysis_summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['unique_corrected_historical_tweets','unique_corrected_irony311_tweets','deduplicated_run_count','proposed_status_counts_irony311','denominator_warning_200_indices','near_zero_200_indices']},ensure_ascii=False,indent=2))
    print('RATES',json.dumps({c:{n:(v['strict_pass_count'],v['n']) for n,v in ns.items()} for c,ns in strict_rates.items()},ensure_ascii=False))
    for k,p in pair_reports.items():
        print(k,'small both unstable',[r['test_index'] for r in p['both_small_residual_but_rank_unstable']],
              'small higher unstable',[r['test_index'] for r in p['higher_step_small_residual_but_rank_unstable']],
              'large stable',[r['test_index'] for r in p['large_residual_but_both_ranks_stable']],
              'delta increased',p['absolute_delta_increased_indices'])


if __name__=='__main__':main()
