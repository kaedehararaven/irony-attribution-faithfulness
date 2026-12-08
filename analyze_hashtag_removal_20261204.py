"""Analyze saved A/B/C hashtag-removal checkpoints without inference."""
import argparse
import collections
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from analyze_full800_statistics import bootstrap_cliff
from analyze_level2_phase3_formal import biserial, ci, holm, kw_result, rng_for, sign_result, wilcoxon_result

CATS=['polarity_contrast','situational_irony','other_verbal_irony']
KEYS=['lig_i','lig_j','delta_i','delta_j','additive_joint_attribution','delta_ij','interaction_signed']
NAMES=['Ai','Aj','di','dj','Aij','dij','Iij']


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def grouped_pairs(path):
    g=collections.defaultdict(list)
    for r in readcsv(path):g[int(r['tweet_index'])].append(r)
    return g


def engineering_audit():
    from run_hashtag_removal_20261204 import L1, OUT, TAG, URL, load, sha

    # Exact source preservation and independent deletion checks, without metrics.
    m=load(OUT/'manifest.json')
    for s in m['samples']:
        d=load(OUT/f'inputs/{s["index"]}.json')
        text=d['original']; old=load(L1/f'checkpoints/{s["index"]}.json')
        assert sha(L1/f'checkpoints/{s["index"]}.json')==d['source_checkpoint_hash']
        assert not TAG.search(URL.sub(' ',d['stripped']))
        deletion_indices=[k for q in d['deletions'] for k in range(q['start'],q['end'])]
        assert all(text[q['start']:q['end']]==q['text'] and TAG.fullmatch(q['text']) for q in d['deletions'])
        assert all(text[k]==' ' for k in d['space_deletions'])
        assert sorted(d['char_map_new_to_old']+deletion_indices+d['space_deletions'])==list(range(len(text)))
        for j,k in d['old_to_new'].items():
            a=old['units'][int(j)]; b=d['units'][k]
            assert d['char_map_new_to_old'][b['start']:b['end']]==list(range(a['start'],a['end']))
            assert a['text']==b['text'] and a['kind']==b['kind']
    print('All 310 character-provenance checks passed.')


def semantic_flags(d, original_candidates):
    """Conservative text-evidence triage, no new category assignments."""
    i=d['test_index']
    flags=[]
    targets={q['text'].casefold() for q in d['deletions']}
    if d['quoted_tag']:flags.append('quoted_proposition_changed')
    # Verified visible metalinguistic removal, independent of model output.
    if i==4:flags.append('discussion_use_and_fragment_after_deletion')
    if not d['strict_alignment']:flags.append('changed_unit_boundary_or_quote')
    if '#not' in targets:flags.append('explicit_reversal_marker_removed')
    if d['category']=='uncertain':flags.append('original_category_uncertain')
    if any(any(tag in r['language_evidence'].casefold() for tag in targets) for r in original_candidates):
        flags.append('old_language_rationale_mentions_removed_tag')
    if not original_candidates:flags.append('no_previously_selected_pair_for_text_evidence')
    surviving=[r for r in original_candidates if all(str(r[k]) in d['old_to_new'] for k in ['unit_i_index','unit_j_index'])]
    if surviving:flags.append('one_or_more_candidate_endpoints_preserved')
    if i in {4,757}:status='clear_textual_meaning_or_construction_change'
    elif any(x in flags for x in ['explicit_reversal_marker_removed','old_language_rationale_mentions_removed_tag','changed_unit_boundary_or_quote','original_category_uncertain']):status='category_evidence_requires_review'
    elif surviving:status='some_original_textual_evidence_remains_review_category'
    else:status='category_evidence_not_established_by_available_notes'
    return status,flags


def build_b():
    from run_hashtag_removal_20261204 import L1, L2, O, OUT, dump, load, readcsv, rho

    p=OUT/'filtered_original_B.json'
    if p.exists():return load(p)
    old2={int(r['test_index']):r for r in readcsv(L2/'per_tweet_results.csv')}
    pairs=grouped_pairs(L2/'all_pair_results.csv')
    candidates=collections.defaultdict(list)
    for r in readcsv(O/'level2_linguistic_pair_case_analysis_v03/matched_candidates.csv'):
        if r['status']=='matched':candidates[int(r['tweet_eval_index'])].append(r)
    variants={}
    for s in load(OUT/'manifest.json')['samples']:
        i=s['index'];d=load(OUT/f'inputs/{i}.json')
        old=load(L1/f'checkpoints/{i}.json')
        removed=set(d['removed_old_units'])
        a=old['word_attributions'];e=old['masking_logit_differences']
        assert a is not None and len(a)==len(e)
        keep=[j for j in range(len(a)) if j not in removed]
        a1,why1=rho(a,e);assert abs(a1-old['faithfulness_spearman'])<1e-12
        b1,breason=rho([a[j] for j in keep],[e[j] for j in keep])
        a2=b2=breason2=None; count2=0
        if i in old2:
            assert d['formal'] and len(pairs[i])==len(a)*(len(a)-1)//2
            assert abs(float(old2[i]['F1'])-a1)<1e-12
            js=[(int(r['unit_i_index']),int(r['unit_j_index'])) for r in pairs[i]]
            assert js==list(itertools.combinations(range(len(a)),2))
            kept_pairs=[r for r,(j,k) in zip(pairs[i],js) if j not in removed and k not in removed]
            count2=len(kept_pairs)
            a2,why2=rho([float(r['additive_joint_attribution']) for r in pairs[i]],[float(r['delta_ij']) for r in pairs[i]])
            assert abs(a2-float(old2[i]['F2']))<1e-12 and count2==len(keep)*(len(keep)-1)//2
            b2,breason2=rho([float(r['additive_joint_attribution']) for r in kept_pairs],[float(r['delta_ij']) for r in kept_pairs])
        status,flags=semantic_flags(d,candidates[i])
        variants[str(i)]=dict(test_index=i,category=d['category'],formal=d['formal'],pilot=d['pilot'],
              original=d['original'],stripped=d['stripped'],deletions=d['deletions'],removed_old_units=sorted(removed),
              old_to_new=d['old_to_new'],strict_alignment=d['strict_alignment'],semantic_status=status,semantic_flags=flags,
              A_F1=old['faithfulness_spearman'],B_F1=b1,B1_reason=breason,
              A_F2=float(old2[i]['F2']) if d['formal'] else None,B_F2=b2,B2_reason=breason2,
              A_random1_mean=old['random_mean'],A_random1_p975=old['random_p975'],
              A_random2_mean=float(old2[i]['random_mean']) if d['formal'] else None,
              A_random2_p975=float(old2[i]['random_p975']) if d['formal'] else None,
              old_strict=old['strict_residual_pass'],A_units=len(a),B_units=len(keep),B_pairs=count2)
    assert len(variants)==310
    dump(p,variants)
    print('B completed; undefined F1/F2',sum(r['B1_reason'] is not None for r in variants.values()),
          sum(r['B2_reason'] is not None for r in variants.values()),flush=True)
    return variants


def describe(values,key):
    a=np.asarray(values,float)
    n=len(a)
    d=dict(n=n,mean=None,median=None,sd=None,min=None,q025=None,q975=None,max=None,mean_ci_low=None,mean_ci_high=None,
           median_ci_low=None,median_ci_high=None,pos_n=0,zero_n=0,neg_n=0)
    if not n:return d
    rng=rng_for(key); means=[];medians=[]
    for _ in range(40):
        samples=a[rng.integers(n,size=(250,n))]
        means.extend(samples.mean(axis=1));medians.extend(np.median(samples,axis=1))
    lo,hi,_=ci(means);lomed,himed,_=ci(medians)
    return dict(n=n,mean=float(a.mean()),median=float(np.median(a)),sd=float(a.std(ddof=1)) if n>1 else None,
                min=float(a.min()),q025=float(np.quantile(a,.025)),q975=float(np.quantile(a,.975)),max=float(a.max()),
                mean_ci_low=lo,mean_ci_high=hi,median_ci_low=lomed,median_ci_high=himed,
                pos_n=int(sum(a>0)),zero_n=int(sum(a==0)),neg_n=int(sum(a<0)))


def compare_category(rows,metric,prefix,scope,statrows,l2_majors):
    groups=[[r[f'{prefix}_{metric}'] for r in rows if r['category']==c and r[f'{prefix}_{metric}'] is not None] for c in CATS]
    if any(not a for a in groups): return
    kw=kw_result(groups)
    omnibus=dict(scope=scope,condition=prefix,metric=metric,test='KW',group1='three_categories',**kw)
    if scope.startswith('L2'): 
        l2_majors.append(omnibus)
        return
    statrows.append(omnibus)
    posthoc(groups,metric,prefix,scope,statrows)


def posthoc(groups,metric,prefix,scope,statrows,run=True):
    tmp=[]
    for (c,a),(d,b) in itertools.combinations(zip(CATS,groups),2):
        u=stats.mannwhitneyu(a,b,method='asymptotic',use_continuity=True,alternative='two-sided') if run else None
        ranked=stats.rankdata(a+b,method='average')
        wins=ranked[:len(a)].sum()-len(a)*(len(a)+1)/2
        effect=2*float(wins)/(len(a)*len(b))-1
        lo,hi=bootstrap_cliff(a,b,(scope,prefix,metric,c,d)) if run and scope.startswith('L1') else (None,None)
        tmp.append(dict(scope=scope,condition=prefix,metric=metric,test='MWU' if run else 'MWU_gate_closed',
                        group1=c,group2=d,n1=len(a),n2=len(b),p_raw=float(u.pvalue) if u else None,
                        effect_name='Cliffs_delta',effect_size=effect,ci_low=lo,ci_high=hi))
    if run:
        for r,q in zip(tmp,holm([r['p_raw'] for r in tmp])):r['p_holm']=q
    statrows.extend(tmp)


def migrate(records):
    from run_hashtag_removal_20261204 import O, OUT, load, readcsv

    old=[r for r in readcsv(O/'level2_linguistic_pair_case_analysis_v03/matched_candidates.csv') if r['status']=='matched']
    assert len(old)==243
    reviews={(int(r['test_index']),int(r['old_i']),int(r['old_j'])):r for r in readcsv(OUT/'candidate_text_review.csv')}
    maps={}; out=[]
    for r in old:
        i=int(r['tweet_eval_index']);d=records[i];j,k=(int(r[x]) for x in ['unit_i_index','unit_j_index'])
        row=dict(test_index=i,category=d['category'],pair_role=r['pair_role'],original=d['original'],stripped=d['stripped'],
                 old_i=j,old_j=k,old_i_text=r['unit_i_text'],old_j_text=r['unit_j_text'],
                 new_i=None,new_j=None,original_language_evidence=r['language_evidence'],formal=d['formal'],
                 old_strict=d['old_strict'],new_strict=d['new_strict'],semantic_status=None)
        review=reviews[(i,j,k)]
        row.update(text_review_status=review['relation_status'],text_review_note_zh=review['review_note_zh'])
        row.update({f'A_{n}':r[x] for n,x in zip(NAMES,KEYS)})
        row.update({f'C_{n}':None for n in NAMES})
        if j in d['removed_old_units'] or k in d['removed_old_units']:
            row.update(status='touches_removed_label_unit',semantic_status='original_pair_not_intact')
        elif str(j) not in d['old_to_new'] or str(k) not in d['old_to_new']:
            row.update(status='unit_mapping_failed',semantic_status='review_changed_boundaries')
        else:
            v,w=d['old_to_new'][str(j)],d['old_to_new'][str(k)];assert v<w
            row.update(new_i=v,new_j=w)
            evidence=r['language_evidence'].casefold()
            if any(drop['text'].casefold() in evidence for drop in d['deletions']):
                row['semantic_status']='prior_rationale_mentions_removed_cue_review'
            else:
                row['semantic_status']='wording_intact_relation_not_independently_confirmed'
            if not d['formal']:row['status']='mapped_pilot_no_new_joint_computation'
            else:row['status']='mapped_formal'
            c=load(OUT/f'checkpoints/{i}.json')
            if c['word_attributions'] is not None:
                a,b=c['word_attributions'][v],c['word_attributions'][w]
                di,dj=c['single_effects'][v],c['single_effects'][w]
                row.update(C_Ai=a,C_Aj=b,C_di=di,C_dj=dj,C_Aij=a+b)
            if d['formal'] and (OUT/f'pairs/{i}.jsonl').exists():
                if i not in maps:
                    maps[i]={tuple(q['units']):q for q in map(json.loads,(OUT/f'pairs/{i}.jsonl').read_text().splitlines())}
                q=maps[i][(v,w)]
                assert q['Aij']==row['C_Aij']
                row.update(C_dij=q['delta'],C_Iij=q['I'])
            elif d['formal']:
                row['status']='mapped_formal_no_valid_numeric_result'
        out.append(row)
    return out


def statistical_tables(rows):
    """Run the recorded statistics on assembled, typed per-tweet metrics."""
    assert len(rows)==310 and sum(r['formal'] for r in rows)==245
    summaries=[];statrows=[]; contrasts=[];base_rows=[];scopes={}
    for level in ['L1','L2']:
        available=[r for r in rows if (level=='L1' or r['formal'])]
        metric='F1' if level=='L1' else 'F2'
        def valid(r,v):
            return r[f'{v}_{metric}'] is not None
        scopes[level+'_original_A']=[r for r in available if valid(r,'A')]
        scopes[level+'_matched_primary']=[r for r in available if valid(r,'A') and valid(r,'C')]
        scopes[level+'_matched_common_quality']=[r for r in available if valid(r,'A') and valid(r,'C') and r['old_strict'] and r['new_strict']]
        scopes[level+'_new_only_quality']=[r for r in available if valid(r,'C') and r['new_strict']]
    for level in ('L1','L2'):
        metric='F1' if level=='L1' else 'F2'
        selected=scopes[level+'_matched_primary']
        scopes[level+'_matched_ABC']=[r for r in selected if r[f'B_{metric}'] is not None
                                      and (level=='L1' or r['B_D'] is not None)]
    for scope,selected in scopes.items():
        L2scope=scope.startswith('L2'); metrics=['F1','F2','D'] if L2scope else ['F1']
        cat_rows=[r for r in selected if r['category'] in CATS]
        prefs='A' if scope.endswith('_original_A') else 'C' if scope.endswith('_new_only_quality') else 'ABC'
        for prefix in prefs:
            major=[]
            paired_supplement=[]
            for metric in metrics:
                for cat in ['main_three',*CATS,'uncertain']:
                    sub=cat_rows if cat=='main_three' else [r for r in selected if r['category']==cat]
                    if metric=='D' and scope.endswith(('matched_primary','matched_common_quality')):
                        sub=[r for r in sub if r['A_D'] is not None and r['C_D'] is not None]
                    a=[r[f'{prefix}_{metric}'] for r in sub if r[f'{prefix}_{metric}'] is not None]
                    if a:summaries.append(dict(scope=scope,condition=prefix,metric=metric,category=cat,**describe(a,[scope,prefix,metric,cat])))
                test_allowed=prefix!='B' and (scope.endswith('primary') or scope.endswith('common_quality'))
                if test_allowed and (not L2scope or metric!='F1'):
                    analysis_rows=[r for r in cat_rows if r['A_D'] is not None and r['C_D'] is not None] if metric=='D' else cat_rows
                    compare_category(analysis_rows,metric,prefix,scope,statrows,major)
                if test_allowed and L2scope and metric=='D':
                    for category in ['main_three',*CATS]:
                        sub=cat_rows if category=='main_three' else [r for r in cat_rows if r['category']==category]
                        values=[r[f'{prefix}_D'] for r in sub if r['A_D'] is not None and r['C_D'] is not None]
                        signs=sign_result(values)
                        base=dict(scope=scope,condition=prefix,metric='D',group1=category,n1=len(values))
                        w=dict(base,test='Wilcoxon_D',effect_name='paired_rank_biserial',effect_size=biserial(values),**wilcoxon_result(values))
                        (major if category=='main_three' else paired_supplement).append(w)
                        paired_supplement.append(dict(base,test='sign_D',**signs))
                    for record,adjusted in zip(paired_supplement,holm([r['p_raw'] if r['p_raw'] is not None else 1. for r in paired_supplement])):
                        record['p_holm']=adjusted if record['p_raw'] is not None else None
                        record['p_family']='seven supplementary paired D tests'
                    statrows.extend(paired_supplement)
            if major:
                assert len(major)==3,(scope,prefix,major)
                for x,q in zip(major,holm([r['p_raw'] for r in major])):
                    x.update(p_holm=q,p_family='three Level 2 primary tests')
                statrows.extend(major)
                for r in major[:2]:
                    if r['test']=='KW':
                        field=r['metric']
                        source=[r for r in cat_rows if r['A_D'] is not None and r['C_D'] is not None] if field=='D' else cat_rows
                        g=[[a[f'{prefix}_{field}'] for a in source if a['category']==c] for c in CATS]
                        posthoc(g,field,prefix,scope,statrows,r['p_holm']<.05)
            if prefix in 'AC':
                lev=2 if L2scope else 1
                field=f'F{lev}'; tests=[]
                for cat in ['main_three',*CATS]:
                    sub=[r for r in cat_rows if (cat=='main_three' or r['category']==cat) and r[f'{prefix}_random{lev}_mean'] is not None]
                    if not sub:continue
                    a=[r[f'{prefix}_{field}']-r[f'{prefix}_random{lev}_mean'] for r in sub]
                    tests.append(dict(scope=scope,condition=prefix,metric=field,category=cat,
                                     random_mean=float(np.mean([r[f'{prefix}_random{lev}_mean'] for r in sub])),
                                     above_random_mean=sum(x>0 for x in a),
                                     above_random_p975=sum(r[f'{prefix}_{field}']>r[f'{prefix}_random{lev}_p975'] for r in sub),
                                     p_raw=sign_result(a,1e-12)['p_raw'],**describe(a,[scope,prefix,field,'random_gap',cat])))
                for r,q in zip(tests,holm([r['p_raw'] if r['p_raw'] is not None else 1 for r in tests])):
                    r['p_holm']=q if r['p_raw'] is not None else None
                base_rows.extend(tests)
        if scope.endswith('primary') or scope.endswith('common_quality'):
            core=['F1'] if not L2scope else ['F2','D']
            for field in core:
                for change in ['AB','BC','AC'] if field!='D' else ['AC']:
                    slices=['main_three',*CATS,'uncertain']+(['strict_unit_alignment'] if change=='BC' else [])
                    for cat in slices:
                        sub=cat_rows if cat=='main_three' else [r for r in cat_rows if r['strict_alignment']] if cat=='strict_unit_alignment' else [r for r in selected if r['category']==cat]
                        a=[r[f'{change}_{field}_change'] for r in sub if r[f'{change}_{field}_change'] is not None]
                        if not a:continue
                        z=dict(scope=scope,category=cat,metric=field,contrast=change,**describe(a,[scope,cat,field,change]))
                        if cat=='main_three':
                            z.update(wilcoxon_p=wilcoxon_result(a)['p_raw'],sign_p=sign_result(a)['p_raw'],rank_biserial=biserial(a))
                        contrasts.append(z)
    for kind in ['matched_primary','matched_common_quality']:
        q=[r for r in contrasts if r['scope'].endswith(kind) and r['category']=='main_three']
        assert len(q)==7
        for field in ['wilcoxon_p','sign_p']:
            for x,v in zip(q,holm([r[field] if r[field] is not None else 1 for r in q])):
                x[field+'_holm']=v if x[field] is not None else None
    tables = {
        'groups.csv': summaries,
        'tests.csv': statrows,
        'paired_change.csv': contrasts,
        'matched_random.csv': base_rows,
    }
    return tables, scopes


def analyze():
    from run_hashtag_removal_20261204 import L1, OUT, ROOT, dump, load, sha

    b=build_b();rows=[]
    for i,r in b.items():
        cp=load(OUT/f'checkpoints/{i}.json')
        d=load(OUT/f'inputs/{i}.json')
        j=load(OUT/f'joint_checkpoints/{i}.json') if r['formal'] else {}
        r.update(C_F1=cp['F1'],C_F2=j.get('F2'),C1_reason=cp['reason'],C2_reason=j.get('reason'),
                 C_units=len(d['units']),C_pairs=j.get('n_pairs'),C_mapping_valid=not d['mapping']['errors'],
                 new_strict=cp['strict_pass'],C_absolute_delta=cp['absolute_delta'],C_relative_delta=cp['relative_delta'],
                 C_denominator_warning=cp['denominator_warning'],C_approximation=bool(d['approximation']),
                 C_original_irony_logit=cp['raw_logits'][1],C_original_non_irony_logit=cp['raw_logits'][0],
                 A_original_irony_logit=load(L1/f'checkpoints/{i}.json')['run']['original_logit'])
        for n,source in [(1,cp),(2,j)]:
            z=source.get('random') or {}
            r.update({f'C_random{n}_{k}':z.get(k) for k in ['mean','sd','median','p025','p975','proportion_ge']})
        for v in 'ABC':
            f,g=r[f'{v}_F1'],r[f'{v}_F2']
            r[f'{v}_D']=g-f if f is not None and g is not None else None
        for v,w in ('AB','BC','AC'):
            for field in ['F1','F2','D']:
                x,y=r[f'{v}_{field}'],r[f'{w}_{field}']
                r[f'{v}{w}_{field}_change']=y-x if x is not None and y is not None else None
        rows.append(r)
    by={r['test_index']:r for r in rows}
    tables, scopes = statistical_tables(rows)
    migration=migrate(by)
    errors=[{k:r[k] for k in ['test_index','category','formal','B1_reason','B2_reason','C1_reason','C2_reason','strict_alignment',
                             'semantic_status','semantic_flags','new_strict','C_absolute_delta','C_relative_delta','C_denominator_warning','C_approximation']}
            for r in rows if not (r['strict_alignment'] and r['new_strict'])
            or r['C_denominator_warning'] or r['C_approximation']
            or any(r[k] for k in ['B1_reason','B2_reason','C1_reason','C2_reason'])]
    for name, rs in {
        'per_tweet_ABC.csv': rows,
        **tables,
        'candidate_migration.csv': migration,
        'removed_label_candidates.csv': [r for r in migration if r['status']=='touches_removed_label_unit'],
        'anomalies.csv': errors,
    }.items():
        write_csv(OUT/name, rs)
    resources=[load(p) for p in (OUT/'sessions').glob('*.json')]
    manifest=load(OUT/'manifest.json')
    for p,h in manifest['source_hashes'].items():assert sha(ROOT/p)==h,p
    result=dict(coverage={k:len(v) for k,v in scopes.items()},resources=resources,migration_counts=dict(collections.Counter(x['status'] for x in migration)),
                semantic_flags=dict(collections.Counter(x['semantic_status'] for x in rows)),problematic_metrics=errors,
                output_bytes_before_summary=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    dump(OUT/'summary.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=('audit','prepare-b','analyze'))
    cmd=ap.parse_args().command
    if cmd=='audit':engineering_audit()
    elif cmd=='prepare-b':build_b()
    else:analyze()
