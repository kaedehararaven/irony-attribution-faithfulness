"""Frozen full311, uniform800 LIG; resume immutable per-case checkpoints.

--audit-only does not load a model. Default execution creates a new directory.
--resume validates existing inputs and skips completed LIG, masks and cases.
Never runs another integration resolution; no stability-based selection.
"""
import argparse
from collections import Counter
from datetime import datetime
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from zoneinfo import ZoneInfo

os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='full800-mpl-'))

import numpy as np
from scipy.stats import spearmanr
from reanalyze_historical_qc import collect
from random_attribution_baseline import (ranking_comparison,vector_hash,read_csv,
    sha,verify_checksum_file,LABEL_PATH)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/full311_faithfulness_800'
CATEGORIES=['polarity_contrast','situational_irony','other_verbal_irony','uncertain']
CONFIG={
 'scope':'All 311 gold-binary-irony test rows; current_label only',
 'n_steps':800,'target':1,'output':'raw logits','method':'gausslegendre',
 'model':'cardiffnlp/twitter-roberta-base-irony','layer':'model.roberta.embeddings.word_embeddings',
 'baseline':'BOS/PAD/.../PAD/EOS word-embedding reference; original attention mask and fixed original position IDs',
 'multiply_by_inputs':True,'attribute_to_layer_input':False,'internal_batch_size':None,
 'return_convergence_delta':True,'dtype':'float32','device':'cpu','torch_threads':2,
 'guideline':'v0.3','segmentation':'v0.1','masking':'One <mask> at original linguistic-unit character span; retain every other character; retokenize without truncation',
 'primary':'All mapping-valid cases, no residual exclusion; undefined metrics retained with reason',
 'sensitivity':'Mapping-valid AND absolute_delta<=0.005 AND relative_delta<=0.01; NO near-zero exception',
 'uncertain':'Separate descriptive category, excluded from main three-category aggregation',
 'random_ranking':{'seed':20261101,'permutations':10000,'ties':'average ranks; permute observed attribution-rank multiset',
                   'reference':'same masking vector and units as LIG','new_model_queries':0},
 'sd':'Sample SD ddof=1; NA if n<2','hypothesis_tests':'None; descriptive category and paired random comparisons',
 'other_resolutions':'Never compute 200/400/1600 or adapt resolution',
 'residual_action':'Retain flagged cases without retry, deletion or score-based selection'}


def require(ok,message):
    if not ok:raise ValueError(message)


def now():return datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()


def write_json(path,obj):
    """Exclusive temp + hard link: no partial final JSON and no overwrites."""
    temp=path.with_name(path.name+'.partial')
    require(not path.exists(),f'Refusing overwrite: {path}')
    if temp.exists():
        # Preserve interrupted temporary bytes rather than delete or overwrite.
        k=1
        while temp.with_name(temp.name+f'.interrupted{k}').exists():k+=1
        temp=temp.with_name(temp.name+f'.interrupted{k}')
    with temp.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(temp,path)  # Fails if target exists; no overwrite window.
    temp.unlink()  # Remove only the new staging name; final inode is preserved.


def write_csv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def verify_run(run,mapping):
    require(run['status']=='success' and run['n_steps']==800,'Wrong/failed LIG run')
    require(run['input_ids']==mapping['token_ids'],'Token IDs differ from frozen mapping')
    require(run['actual_positions_audit_passed'],'Missing fixed-position audit')
    gaps=[abs(run['actual_path_start_logit']-run['baseline_logit']),
          abs(run['actual_path_end_logit']-run['original_logit']),abs(run['original_logit_change'])]
    require(max(gaps)<=1e-6,'Endpoint or original logit changed')
    values=run['token_attributions']
    require(len(values)==len(run['input_ids']) and all(math.isfinite(x) for x in values),'Bad attribution vector')
    difference=run['original_logit']-run['baseline_logit']
    require(abs(difference-run['logit_difference'])<1e-12,'Logit difference changed')
    require(abs(sum(values)-difference-run['signed_delta'])<2e-5,'Captum delta and measured sum inconsistent')
    require(abs(abs(run['signed_delta'])-run['absolute_delta'])<1e-12,'Absolute delta inconsistent')
    require(abs(abs(run['signed_delta'])/max(abs(difference),1e-8)-run['relative_delta'])<1e-10,'Relative delta formula inconsistent')
    if mapping['errors']:return None
    flat=[k for group in mapping['assignments'] for k in group]
    require(sorted(flat)==[k for k,s in enumerate(run['special_tokens_mask']) if not s],'Assignment not one-to-one')
    words=[sum(values[k] for k in group) for group in mapping['assignments']]
    require(abs(sum(words)-sum(v for v,s in zip(values,run['special_tokens_mask']) if not s))<1e-10,'Signed aggregation not conservative')
    return words


def preflight():
    cases,mappings,masks,labels,provenance,excluded=collect()
    verify_checksum_file(ROOT/'outputs/full_dataset_preflight')
    verify_checksum_file(ROOT/'outputs/random50_precision_800_1600')
    verify_checksum_file(LABEL_PATH.parent)
    raw=read_csv(LABEL_PATH);indices=[int(r['tweet_eval_index']) for r in raw]
    require(len(indices)==len(set(indices))==311,'Frozen label scope changed')
    require(dict(Counter(r['current_label'] for r in raw))=={'polarity_contrast':157,'situational_irony':56,'other_verbal_irony':63,'uncertain':35},'Final label counts differ')
    # All saved masks entering this project scope were validated previously.
    mask_sources={}
    for r in read_csv(ROOT/'outputs/random50_lig_stability.csv'):
        i=int(r['test_index'])
        if i in labels:mask_sources[i]='outputs/random50_lig_stability.csv'
    for r in read_csv(ROOT/'outputs/word_faithfulness_stability.csv'):
        i=int(r['test_index'])
        if i in labels and r['status']=='success':mask_sources[i]='outputs/word_faithfulness_stability.csv'
    if 145 in masks:mask_sources[145]='outputs/boundary_sensitivity.csv + endpoint-verified original logit/units'
    pilot=json.loads((ROOT/'outputs/full_dataset_preflight/pilot_three_results.json').read_text())
    for r in pilot['results']:
        if r['status']=='success':mask_sources[r['test_index']]='outputs/full_dataset_preflight/pilot_three_results.json'
    ready={i:{'run':c['run'],'source':sorted(c['sources'])} for (i,n),c in cases.items() if n==800 and i in labels}
    for path in sorted((ROOT/'outputs/random50_precision_800_1600/runs').glob('*_800.json')):
        d=json.loads(path.read_text());i=d['test_index']
        if i not in labels:continue
        require(d['text']==labels[i]['tweet_text'],'Recent800 text mismatch')
        verify_run(d['run'],mappings[i])
        require(d['masking_logit_differences']==masks[i] and vector_hash(masks[i])==d['masking_vector_sha256'],'Recent mask mismatch')
        if i in ready:require(ready[i]['run']['token_attributions']==d['run']['token_attributions'],'Conflicting800 duplicate')
        ready[i]={'run':d['run'],'source':[str(path.relative_to(ROOT))]}
    for i,value in ready.items():verify_run(value['run'],mappings[i])
    for i in indices:
        m=mappings[i];text=labels[i]['tweet_text']
        previous=0
        for u in m['units']:
            require(previous<=u['start']<u['end']<=len(text) and u['text']==text[u['start']:u['end']],'Illegal unit span')
            previous=u['end']
        if i in masks:
            require(i in mask_sources,'Mask source not audited')
            require(len(masks[i])==len(m['units']) and all(math.isfinite(v) for v in masks[i]),'Bad historical masking vector')
    expected=json.loads((ROOT/'outputs/lig_convergence_summary.json').read_text())['configuration']['versions']
    snapshot=json.loads((ROOT/'outputs/lig_quality_control_summary.json').read_text())['snapshot_revision']
    audit={'gold_irony_count':311,'mapping_invalid_indices':[i for i in indices if mappings[i]['errors']],
           'reusable800_indices':sorted(ready),'new800_needed':311-len(ready),
           'reusable_mask_indices':sorted(i for i in masks if i in labels),
           'new_mask_vectors_needed':sum(not mappings[i]['errors'] and i not in masks for i in indices),
           'new_mask_units_needed':sum(len(mappings[i]['units']) for i in indices if not mappings[i]['errors'] and i not in masks),
           'mask_original_logits':{str(i):cases[i,200]['run']['original_logit'] for i in indices if i in masks},
           'snapshot_revision':snapshot,'versions_expected':expected,'historical_source_checks':provenance,
           'excluded_old_records':excluded,'label_sha256':sha(LABEL_PATH)}
    fingerprint={str(LABEL_PATH.relative_to(ROOT)):sha(LABEL_PATH)}
    for name in ['lig_core.py','validate_word_units.py','boundary_sensitivity.py','random_attribution_baseline.py',Path(__file__).name]:fingerprint[name]=sha(ROOT/name)
    return raw,labels,mappings,masks,mask_sources,ready,audit,fingerprint


def describe(values):
    a=np.asarray([v for v in values if v is not None],float)
    if not len(a):return {'n':0,'mean':None,'median':None,'sd':None}
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'sd':float(a.std(ddof=1)) if len(a)>=2 else None}


def group_stats(group):
    valid=[r for r in group if r['faithfulness_spearman'] is not None]
    random=[r for r in valid if r.get('random_mean') is not None]
    differences=[r['faithfulness_spearman']-r['random_mean'] for r in random]
    return {'n_eligible':len(group),'n_defined':len(valid),'n_undefined':len(group)-len(valid),
            'lig':describe([r['faithfulness_spearman'] for r in valid]),
            'random_per_tweet_mean':describe([r['random_mean'] for r in random]),
            'random_per_tweet_median':describe([r['random_median'] for r in random]),
            'paired_lig_minus_random_mean':describe(differences),
            'lig_gt_random_mean_count':sum(x>1e-12 for x in differences),
            'lig_gt_random_mean_proportion':sum(x>1e-12 for x in differences)/len(differences) if differences else None}


def analyze(records,manifest,sessions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    number=1
    while (OUT/f'analysis_{number:03d}').exists():
        old=OUT/f'analysis_{number:03d}'
        if (old/'SHA256SUMS.txt').exists():
            verify_checksum_file(old);print('Completed analysis already exists:',old,flush=True);return
        number+=1
    folder=OUT/f'analysis_{number:03d}';folder.mkdir()
    rows=[]
    for record in records:
        r={k:v for k,v in record.items() if k not in ['run','units','token_mapping','random_distribution']}
        run=record.get('run') or {}
        for key in ['signed_delta','absolute_delta','relative_delta','logit_difference','original_logit','baseline_logit','baseline_endpoint_gap','original_logit_change','elapsed_seconds']:
            r[key]=run.get(key)
        r['lig_seconds']=r.pop('elapsed_seconds')
        r['token_attributions']=run.get('token_attributions')
        r['n_steps']=800
        rows.append(r)
    write_csv(folder/'full311_faithfulness_800.csv',rows)
    groups={};stats_rows=[]
    for analysis,eligible in [('Primary',[r for r in rows if r['mapping_valid']]),
                              ('Sensitivity',[r for r in rows if r['mapping_valid'] and r['strict_residual_pass']])]:
        category={c:group_stats([r for r in eligible if r['current_label']==c]) for c in CATEGORIES}
        groups[analysis]={'categories':category,'main_three':group_stats([r for r in eligible if r['current_label']!='uncertain']),
                          'uncertain_separate':category['uncertain'],'all_including_uncertain_descriptive':group_stats(eligible)}
        for c,g in category.items():
            stats_rows.append({'analysis':analysis,'current_label':c,'main_three_category':c!='uncertain',
                               'n_eligible':g['n_eligible'],'n_defined':g['n_defined'],'n_undefined':g['n_undefined'],
                               'mean':g['lig']['mean'],'median':g['lig']['median'],'sd':g['lig']['sd'],
                               'random_mean':g['random_per_tweet_mean']['mean'],
                               'random_mean_sd_across_tweets':g['random_per_tweet_mean']['sd'],
                               'random_median_of_tweet_medians':g['random_per_tweet_median']['median'],
                               'paired_difference_mean':g['paired_lig_minus_random_mean']['mean'],
                               'paired_difference_median':g['paired_lig_minus_random_mean']['median'],
                               'paired_difference_sd':g['paired_lig_minus_random_mean']['sd'],
                               'lig_gt_random_mean_proportion':g['lig_gt_random_mean_proportion']})
    write_csv(folder/'category_statistics.csv',stats_rows)
    comp=[]
    for c in CATEGORIES:
        a=groups['Primary']['categories'][c];b=groups['Sensitivity']['categories'][c]
        n1=groups['Primary']['all_including_uncertain_descriptive']['n_eligible'];n2=groups['Sensitivity']['all_including_uncertain_descriptive']['n_eligible']
        three1=groups['Primary']['main_three']['n_eligible'];three2=groups['Sensitivity']['main_three']['n_eligible']
        p=a['n_eligible']/n1 if n1 else None;q=b['n_eligible']/n2 if n2 else None
        p3=a['n_eligible']/three1 if c!='uncertain' and three1 else None
        q3=b['n_eligible']/three2 if c!='uncertain' and three2 else None
        comp.append({'current_label':c,'primary_n':a['n_eligible'],'sensitivity_n':b['n_eligible'],
                     'retained_fraction':b['n_eligible']/a['n_eligible'] if a['n_eligible'] else None,
                     'primary_share_including_uncertain':p,'sensitivity_share_including_uncertain':q,
                     'share_change_percentage_points':100*(q-p) if p is not None and q is not None else None,
                     'primary_share_main_three':p3,'sensitivity_share_main_three':q3,
                     'main_three_share_change_pp':100*(q3-p3) if p3 is not None and q3 is not None else None,
                     'mean_change_sensitivity_minus_primary':b['lig']['mean']-a['lig']['mean'] if b['lig']['mean'] is not None and a['lig']['mean'] is not None else None})
    write_csv(folder/'quality_filter_composition.csv',comp)
    anomalies=[r for r in rows if r['status']!='success' or not r['strict_residual_pass'] or r['boundary_approximation'] or r.get('denominator_warning') or r['faithfulness_spearman'] is None]
    if anomalies:write_csv(folder/'anomalies.csv',anomalies)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    colors=['#5c87ad','#b67b54','#6f9c80','#aaaaaa']
    for ax,analysis in zip(axes,['Primary','Sensitivity']):
        g=[r for r in rows if r['mapping_valid'] and (analysis=='Primary' or r['strict_residual_pass'])]
        for j,c in enumerate(CATEGORIES):
            vals=[r['faithfulness_spearman'] for r in g if r['current_label']==c and r['faithfulness_spearman'] is not None]
            if vals:
                bp=ax.boxplot([vals],positions=[j],widths=.5,patch_artist=True,
                              flierprops={'markersize':3,'markerfacecolor':colors[j],'markeredgecolor':colors[j]})
                bp['boxes'][0].set_facecolor(colors[j]);bp['boxes'][0].set_alpha(.65)
            mean=groups[analysis]['categories'][c]['random_per_tweet_mean']['mean']
            if mean is not None:ax.scatter([j],[mean],marker='D',color='#b33e35',s=28,zorder=4)
        ax.axhline(0,color='gray',lw=.7);ax.axvline(2.5,color='gray',ls='--',lw=.7)
        ax.set_xticks(range(4),['Polarity','Situational','Other verbal','Uncertain\n(separate)'])
        ax.set_title(analysis+' (800 steps)')
        ax.set_ylim(-1.03,1.03);ax.spines[['top','right']].set_visible(False)
        for j,c in enumerate(CATEGORIES):ax.text(j,-.98,'n='+str(groups[analysis]['categories'][c]['n_defined']),ha='center',fontsize=9)
    axes[0].set_ylabel('Signed LIG–masking Spearman')
    fig.suptitle('Full gold-irony evaluation; red diamonds: matched random-ranking mean')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(folder/'primary_sensitivity_faithfulness.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    x=np.arange(4);width=.34
    ax.bar(x-width/2,[100*c['primary_share_including_uncertain'] for c in comp],width,label='Primary',color='#5c87ad')
    ax.bar(x+width/2,[100*c['sensitivity_share_including_uncertain'] for c in comp],width,label='Sensitivity',color='#b67b54')
    ax.set_xticks(x,['Polarity','Situational','Other verbal','Uncertain\n(separate)']);ax.set_ylabel('Share of eligible Tweets (%)')
    ax.set_title('Category composition before / after strict residual screen');ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(folder/'quality_filter_composition.png',dpi=180);plt.close(fig)
    protected=manifest['protected_sha256']
    require(all(sha(ROOT/p)==h for p,h in protected.items()),'Historical input changed during full experiment')
    summary={'completed_at_local':now(),'config':CONFIG,'audit':manifest['audit'],'groups':groups,'composition':comp,
             'counts':{'total':len(rows),'mapping_valid':sum(r['mapping_valid'] for r in rows),
                       'mapping_invalid':sum(not r['mapping_valid'] for r in rows),
                       'defined_faithfulness':sum(r['faithfulness_spearman'] is not None for r in rows),
                       'status_counts':dict(Counter(r['status'] for r in rows)),
                       'strict_residual_pass_all':sum(r['strict_residual_pass'] for r in rows),
                       'reused_lig800':sum(r['lig_origin']=='historical_reuse' for r in rows),
                       'new_lig800':sum(r['lig_origin']=='new_computation' for r in rows),
                       'reused_mask_vectors':sum(r['mask_origin']=='historical_reuse' for r in rows),
                       'new_mask_vectors':sum(r['mask_origin']=='new_computation' for r in rows),
                       'new_mask_queries':sum(r.get('new_mask_queries',0) for r in rows)},
             'timing':{'new_lig_seconds':sum(r['lig_seconds'] or 0 for r in rows if r['lig_origin']=='new_computation'),
                       'new_mask_seconds':sum(r.get('masking_seconds',0) or 0 for r in rows if r['mask_origin']=='new_computation'),
                       'sessions':sessions},
             'anomaly_indices':{'mapping_invalid':[r['test_index'] for r in rows if not r['mapping_valid']],
                                'residual_above_threshold':[r['test_index'] for r in rows if r['absolute_delta'] is not None and not r['strict_residual_pass']],
                                'undefined_faithfulness':[r['test_index'] for r in rows if r['faithfulness_spearman'] is None],
                                'computation_failed':[r['test_index'] for r in rows if r['status']=='computation_failed'],
                                'boundary_approximation':[r['test_index'] for r in rows if r['boundary_approximation']]},
             'all_historical_inputs_unchanged':True,'label_sha256':manifest['audit']['label_sha256'],
             'random_interpretation':'Same 10000-permutation method/seed/ties as existing baseline, newly evaluated on each800 vector with the identical mask reference; no copied200/400 coefficient, no extra model query. Tweet is analysis unit.',
             'limitations':['Strict residual sensitivity changes sample composition; not an independent replication.',
                             'Uncertain separate; human-revised labels are not official fine-label gold or a new blind confirmation.',
                             'No stability certification from a single800 resolution; high residual cases retained in Primary.',
                             'Descriptive means/medians/SD and paired random differences, not a significance or causal claim.']}
    write_json(folder/'summary.json',summary)
    lines=[]
    for r in stats_rows:
        fmt=lambda v:'NA' if v is None else f'{v:.4f}'
        lines.append(f"| {r['analysis']} | {r['current_label']} | {r['n_eligible']} | {r['n_defined']} | {fmt(r['mean'])} | {fmt(r['median'])} | {fmt(r['sd'])} | {fmt(r['random_mean'])} |")
    comp_lines='\n'.join(f"| {c['current_label']} | {c['primary_n']} | {c['sensitivity_n']} | {c['retained_fraction']:.1%} | {c['share_change_percentage_points']:+.2f} |" for c in comp)
    report=f'''# Full-dataset Faithfulness：统一800步正式执行结果

冻结的311条gold-binary-irony，唯一最终分类为current_label。800-step固定配置、旧双残差敏感性门槛及类别分析在模型运行前记录于manifest.json。没有选择不同步数或因Faithfulness高低筛选，没有改变规则、标签或历史数据。

## 样本、复用及异常

{json.dumps(summary['counts'],ensure_ascii=False,indent=2)}

mapping invalid索引为{summary['anomaly_indices']['mapping_invalid']}；仍保存其800步token归因与残差，但没有masking或Faithfulness。其他未定义指标/计算错误分开记录：{summary['anomaly_indices']['computation_failed']}。Primary的eligible分母包含所有mapping-valid；mean等只用实际定义的指标，n_defined另列，未定义值不填0。

## Primary与Sensitivity类别描述

Sensitivity严格要求absolute<=0.005且relative<=1%，**不采用近零分母豁免**；denominator warning只记录。uncertain单独描述，不进入main_three汇总。

| 分析 | current_label | eligible n | defined n | mean | median | SD(ddof=1) | 配对Random均值 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Random列为逐Tweet随机均值的等权平均；完整随机均值的跨Tweet SD、随机中位数、LIG−Random配对差值及LIG胜过各自随机均值的比例见category_statistics.csv和summary.json。沿用此前seed=20261101、10000次、平均并列秩及同一masking reference，只对800向量计算置换，不把旧200/400系数复制到本次，也不增加模型查询。10000次不是10000条独立Tweet。没有额外显著性检验或新指标。

## 质量筛选改变了哪些样本

| current_label | Primary n | Sensitivity n | 保留比例 | 全四类占比变化(pp) |
|---|---:|---:|---:|---:|
{comp_lines}

主三类内部重新归一化的占比及变化也单独保存在quality_filter_composition.csv。需结合保留比例解释两套类别均值的差异；不能把同一数据的筛选子集当成独立确认，也不能因Sensitivity均值更高就认定更正确。报告具体百分点变化，不为决定是否“明显”临时制定排除阈值。

## 数值记录和复现

所有成功归因均来自修复后的word_embeddings LIG、PAD embedding reference、固定原句positions、Gauss–Legendre、class1 raw logits、multiply_by_inputs=True、return_convergence_delta=True。signed embedding→token→linguistic-unit聚合以及v0.1边界与近似原样保留；mask按原字符范围替换一个<mask>。本轮从未运行200/400/1600步，也未追加收敛复核。原始delta保留，不对其公式做事后修正。

历史兼容性通过模型快照、配置、源码哈希、tokenizer backend、文本/索引、token IDs、映射及masking向量检查，不能仅凭文件名认定。旧20步未证实revision的mask未强行复用。lig_800/保留每条完整归因，masking/逐单位追加并fsync保存，checkpoints/保存每条汇总及random统计；中断后--resume校验指纹，跳过已存LIG、已存mask和已完成样本，失败记录不静默重算。

高残差样本保留在Primary；Sensitivity仅按指定旧双阈值。一次800步不能证明归因排序跨精度稳定，本轮没有这种额外验证，也不将残差筛查通过写成完整稳定性认证。语言学单位包含标点、引用、hashtags等，不能把全部结果称为single-word。

类别结果是对当前模型、baseline与mask perturbation下的相对依赖排序描述，不证明人类语义正确性或因果机制；冻结标签包含已讨论样本，不冒充新的盲法确认。uncertain不是第四种已确定反讽机制。

所有旧输入SHA保持不变。实际时间、新计算和复用记录见summary及execution_sessions/。最终CSV包含全部311条，不删除失败/无效/高残差行。图中红菱形为匹配random-ranking均值，不是random masking结果。
'''
    with (folder/'report_zh.md').open('x',encoding='utf-8') as f:f.write(report)
    with (folder/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for p in sorted(folder.iterdir()):
            if p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.name}\n')
    print('FINAL_ANALYSIS',folder,flush=True)
    print(json.dumps({'counts':summary['counts'],'groups':groups,'composition':comp,'timing':summary['timing']},ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    raw,labels,mappings,masks,mask_sources,ready,audit,fingerprint=preflight()
    if args.audit_only:print(json.dumps(audit,ensure_ascii=False,indent=2));return
    if OUT.exists():
        require(args.resume,'Output exists; use --resume for same frozen experiment')
        manifest=json.loads((OUT/'manifest.json').read_text())
        require(manifest['config']==CONFIG and manifest['fingerprint']==fingerprint,'Resume definition/input changed')
        require(all(sha(ROOT/p)==h for p,h in manifest['protected_sha256'].items()),'A historical source changed; do not resume blindly')
    else:
        protected={};skip={'.git','.venv','venv','node_modules','__pycache__','.pytest_cache','.cache'}
        for folder,dirs,files in os.walk(ROOT):
            dirs[:]=[d for d in dirs if d not in skip]
            for name in files:
                p=Path(folder)/name;protected[str(p.relative_to(ROOT))]=sha(p)
        OUT.mkdir()
        for name in ['lig_800','masking','checkpoints','execution_sessions']:(OUT/name).mkdir()
        manifest={'created_at_local':now(),'config':CONFIG,'audit':audit,'fingerprint':fingerprint,
                  'protected_sha256':protected,'recorded_before_model_load':True}
        write_json(OUT/'manifest.json',manifest)
        (OUT/'frozen_labels.csv').write_bytes(LABEL_PATH.read_bytes())
    import torch
    import captum,transformers,scipy
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from lig_core import LIGExplainer,MODEL_NAME
    torch.set_num_threads(2);torch.manual_seed(0)
    versions={'torch':torch.__version__,'captum':captum.__version__,'transformers':transformers.__version__,'scipy':scipy.__version__}
    require(versions==audit['versions_expected'],'Framework versions changed')
    model=None;tokenizer=None;explainer=None;parameter_versions=None;model_load_seconds=0
    def ensure_model():
        nonlocal model,tokenizer,explainer,parameter_versions,model_load_seconds
        if model is None:
            started=time.perf_counter()
            tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,revision=audit['snapshot_revision'],use_fast=True,local_files_only=True)
            expected=json.loads((ROOT/'outputs/word_units_validation_summary.json').read_text())['tokenizer_backend_sha256']
            require(tokenizer.is_fast and hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()==expected,'Tokenizer changed')
            model=AutoModelForSequenceClassification.from_pretrained(MODEL_NAME,revision=audit['snapshot_revision'],local_files_only=True)
            expected=json.loads((ROOT/'outputs/boundary_sensitivity_summary.json').read_text())['model_config_sha256']
            require(hashlib.sha256(model.config.to_json_string().encode()).hexdigest()==expected,'Model config changed')
            explainer=LIGExplainer(model,tokenizer);parameter_versions=[p._version for p in model.parameters()]
            model_load_seconds=time.perf_counter()-started
    began=time.perf_counter();session={'started_at_local':now(),'resume':args.resume,'versions':versions,'new_lig':0,'new_mask_queries':0,'resumed_checkpoints':0}
    records=[]
    for number,label in enumerate(raw,1):
        i=int(label['tweet_eval_index']);text=label['tweet_text'];m=mappings[i]
        checkpoint=OUT/'checkpoints'/f'{i}.json'
        if checkpoint.exists():
            r=json.loads(checkpoint.read_text());require(r['tweet_text']==text and r['current_label']==label['current_label'],'Checkpoint label/text differs')
            records.append(r);session['resumed_checkpoints']+=1;continue
        r={'test_index':i,'tweet_text':text,'current_label':label['current_label'],'status':'pending',
           'mapping_valid':not bool(m['errors']),'mapping_errors':m['errors'],'boundary_approximation':m['approx'],
           'unit_count':len(m['units']),'strict_residual_pass':False,'quality_status':None,
           'units':[{**u,'assigned_token_indices':a} for u,a in zip(m['units'],m['assignments'])],
           'lig_origin':None,'lig_source':None,'mask_origin':'not_applicable','mask_source':None,
           'faithfulness_spearman':None,'metric_reason':None,'word_attributions':None,'masking_logit_differences':None,
           'random_mean':None,'random_sd':None,'random_median':None,'random_p025':None,'random_p975':None,'proportion_random_ge_lig':None,
           'random_seed':20261101,'random_permutations':10000,'run':None,'masking_seconds':0.,'new_mask_queries':0,
           'denominator_warning':None,'near_zero_logit_difference':None,'error':None}
        started=time.perf_counter();prepared=None
        print(f'BEGIN {number}/311 index={i}',flush=True)
        try:
            lig_path=OUT/'lig_800'/f'{i}.json'
            if lig_path.exists():
                saved=json.loads(lig_path.read_text());require(saved['test_index']==i,'LIG checkpoint index mismatch')
            elif i in ready:
                saved={'test_index':i,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                       'origin':'historical_reuse','source':ready[i]['source'],'run':ready[i]['run']}
                write_json(lig_path,saved)
            else:
                ensure_model();prepared=explainer.prepare(text)
                run={'status':'success',**prepared.attribute(800)}
                verify_run(run,m)
                saved={'test_index':i,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                       'origin':'new_computation','source':str(lig_path.relative_to(ROOT)),'run':run}
                write_json(lig_path,saved);session['new_lig']+=1
            require(saved['text_sha256']==hashlib.sha256(text.encode()).hexdigest(),'LIG text hash mismatch')
            run=saved['run'];words=verify_run(run,m)
            if i in masks:
                require(abs(run['original_logit']-audit['mask_original_logits'][str(i)])<=1e-6,'Original logit differs from historical masking reference')
            r.update(run=run,lig_origin=saved['origin'],lig_source=saved['source'],word_attributions=words,
                     strict_residual_pass=run['absolute_delta']<=.005 and run['relative_delta']<=.01,
                     denominator_warning=abs(run['logit_difference'])<.05,near_zero_logit_difference=abs(run['logit_difference'])<.01)
            if m['errors']:
                r.update(status='mapping_invalid',quality_status='mapping_invalid',metric_reason='invalid_linguistic_unit_mapping; no masking/faithfulness')
            else:
                path=OUT/'masking'/f'{i}.jsonl';entries=[]
                if path.exists():
                    # An interrupted last line is never silently truncated.
                    for line in path.read_text().splitlines():entries.append(json.loads(line))
                require(len(entries)<=len(m['units']),'Too many mask checkpoints')
                for j,e in enumerate(entries):
                    u=m['units'][j]
                    require(e['unit_index']==j and e['masked_text']==text[:u['start']]+'<mask>'+text[u['end']:],'Mask checkpoint span changed')
                    require(abs(e['original_logit']-run['original_logit'])<=1e-6,'Mask original logit changed')
                    require(abs(e['original_logit']-e['masked_logit']-e['difference'])<=1e-6,'Mask checkpoint sign changed')
                reuse=i in masks
                r.update(mask_origin='historical_reuse' if reuse else 'new_computation',mask_source=mask_sources.get(i,'new original-character-span masks'))
                mask_started=time.perf_counter()
                if not reuse and len(entries)<len(m['units']):
                    ensure_model()
                    if prepared is None:prepared=explainer.prepare(text)
                    require(abs(prepared.endpoints['original_logit']-run['original_logit'])<=1e-6,'Live original logit differs from reused800')
                with path.open('a',encoding='utf-8') as f:
                    for j in range(len(entries),len(m['units'])):
                        u=m['units'][j];perturbed=text[:u['start']]+'<mask>'+text[u['end']:]
                        t=time.perf_counter()
                        if reuse:
                            difference=masks[i][j];value=run['original_logit']-difference
                        else:
                            with torch.no_grad():
                                encoded=tokenizer(perturbed,return_tensors='pt',truncation=False)
                                require((encoded['input_ids']==tokenizer.mask_token_id).sum().item()==1,'Not exactly one mask token')
                                value=model(**encoded).logits[0,1].item()
                            require(math.isfinite(value),'Nonfinite masking logit')
                            difference=run['original_logit']-value;session['new_mask_queries']+=1
                        e={'unit_index':j,'masked_text':perturbed,'original_logit':run['original_logit'],
                           'masked_logit':value,'difference':difference,'origin':'historical_reuse' if reuse else 'new_computation',
                           'elapsed_seconds':time.perf_counter()-t}
                        f.write(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno());entries.append(e)
                effects=[e['difference'] for e in entries]
                r['masking_seconds']=sum(e['elapsed_seconds'] for e in entries)
                r['new_mask_queries']=sum(e['origin']=='new_computation' for e in entries)
                if reuse:require(effects==masks[i],'Historical mask vector changed')
                r['masking_logit_differences']=effects;r['masking_vector_sha256']=vector_hash(effects)
                lig,random,error=ranking_comparison(words,effects,i)
                if error:r.update(status='spearman_undefined',metric_reason=error)
                else:
                    require(abs(lig-float(spearmanr(words,effects).statistic))<1e-12,'Spearman differs')
                    r.update(status='success',faithfulness_spearman=lig,random_mean=float(random.mean()),
                             random_sd=float(random.std(ddof=1)),random_median=float(np.median(random)),
                             random_p025=float(np.quantile(random,.025)),random_p975=float(np.quantile(random,.975)),
                             proportion_random_ge_lig=float(np.mean(random>=lig-1e-12)))
                r['quality_status']='residual_screen_pass' if r['strict_residual_pass'] else 'residual_above_threshold_retained'
        except Exception as exc:
            r.update(status='computation_failed',error={'type':type(exc).__name__,'message':str(exc)},metric_reason='computation_failed',quality_status='computation_failed')
            print('RECORDED_ERROR',i,json.dumps(r['error'],ensure_ascii=False),flush=True)
        r['case_wall_seconds']=time.perf_counter()-started
        write_json(checkpoint,r);records.append(r)
        print(f"DONE {number}/311 index={i} status={r['status']} abs={r['run']['absolute_delta'] if r['run'] else None} reused800={r['lig_origin']=='historical_reuse'} seconds={r['case_wall_seconds']:.2f}",flush=True)
        del prepared;gc.collect()
    if model is not None:require([p._version for p in model.parameters()]==parameter_versions,'Model parameters mutated')
    session.update(ended_at_local=now(),wall_seconds=time.perf_counter()-began,model_load_seconds=model_load_seconds,
                   completed_checkpoints=len(records),model_parameters_unchanged=True)
    count=1
    while (OUT/'execution_sessions'/f'{count:03d}.json').exists():count+=1
    write_json(OUT/'execution_sessions'/f'{count:03d}.json',session)
    sessions=[json.loads(p.read_text()) for p in sorted((OUT/'execution_sessions').glob('*.json'))]
    require(len(records)==311,'Incomplete checkpoint set; no full analysis')
    analyze(records,manifest,sessions)


if __name__=='__main__':main()
