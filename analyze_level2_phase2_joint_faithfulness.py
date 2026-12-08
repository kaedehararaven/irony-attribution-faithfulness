"""Frozen additive-pair faithfulness exploration; saved data only, no model imports.

Run with the existing .venv/bin/python -B. Refuses existing output directories.
All permutations, scores, input checksums and plotting data are retained.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/level2_phase1_exploratory_pairs_2026-11-26'
OUT = ROOT / 'outputs/level2_phase2_joint_faithfulness_2026-11-27'
CATS = ['polarity_contrast', 'situational_irony', 'other_verbal_irony']
NAMES = ['Polarity', 'Situational', 'Other verbal']
COLORS = ['#356c99', '#b56e3c', '#3d8369']
SEED = 20261127
REPETITIONS = 10000
BATCH = 256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    require(bool(rows), 'Cannot silently emit an empty table')
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metric_error(a, b):
    # Same rule order/reasons as Level1 random_attribution_baseline.metric_error.
    if len(a) != len(b):
        return 'vector_length_mismatch'
    if len(a) < 2:
        return 'insufficient_units'
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return 'nonfinite_values'
    if len(set(a)) < 2:
        return 'constant_attribution_sequence'
    if len(set(b)) < 2:
        return 'constant_masking_sequence'
    return None


def normalized_ranks(a):
    r = rankdata(a, method='average', axis=-1)
    r -= r.mean(axis=-1, keepdims=True)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def rho(a, b):
    error = metric_error(a, b)
    if error:
        return None, error
    value = float(np.clip(normalized_ranks(a) @ normalized_ranks(b), -1, 1))
    return value, None


def pair_sums(attributions, pairs):
    """Permuted VALUES at unit positions, summed in exactly the saved pair order."""
    a = np.asarray(attributions, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=int)
    return a[..., pairs[:, 0]] + a[..., pairs[:, 1]]


def structured_random(a, pairs, effects, index, repetitions=REPETITIONS, seed=SEED):
    """Preserve the shared-unit graph; do NOT permute pair scores or unit ranks."""
    a = np.asarray(a, dtype=np.float64)
    err = metric_error(pair_sums(a, pairs), effects)
    if err:
        return None, None, err
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
    orders = np.asarray([rng.permutation(len(a)) for _ in range(repetitions)], dtype=np.int16)
    target = normalized_ranks(np.asarray(effects, dtype=np.float64))
    scores = np.empty(repetitions, dtype=np.float64)
    for start in range(0, repetitions, BATCH):
        sums = pair_sums(a[orders[start:start+BATCH]], pairs)
        scores[start:start+BATCH] = np.clip(normalized_ranks(sums) @ target, -1, 1)
    require(np.isfinite(scores).all(), 'Nonfinite random scores')
    return orders, scores, None


def describe(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return {'n': len(a), 'mean': float(a.mean()) if len(a) else None,
            'median': float(np.median(a)) if len(a) else None,
            'sd': float(a.std(ddof=1)) if len(a) > 1 else None,
            'min': float(a.min()) if len(a) else None,
            'p025': float(np.quantile(a, .025)) if len(a) else None,
            'p975': float(np.quantile(a, .975)) if len(a) else None,
            'max': float(a.max()) if len(a) else None}


def summaries(rows):
    result = []
    for analysis in ['Primary', 'Sensitivity']:
        eligible = [r for r in rows if analysis == 'Primary' or r['strict_residual_pass']]
        for cat in ['all_three'] + CATS:
            selected = [r for r in eligible if cat == 'all_three' or r['current_label'] == cat]
            valid = [r for r in selected if r['F2'] is not None and r['F1'] is not None]
            record = {'analysis': analysis, 'category': cat, 'eligible_Tweets': len(selected),
                      'valid_paired_Tweets': len(valid), 'undefined_Tweets': len(selected)-len(valid)}
            for field in ['F1', 'F2', 'D', 'random_mean', 'random_median', 'F2_minus_random_mean']:
                record.update({field+'_'+k: v for k, v in describe([r[field] for r in valid]).items()})
            for condition, field in [('higher', 'D'), ('lower', 'D'), ('equal', 'D'),
                                     ('higher', 'F2_minus_random_mean'), ('lower', 'F2_minus_random_mean'),
                                     ('equal', 'F2_minus_random_mean')]:
                vals = [r[field] for r in valid]
                count = sum(v > 0 if condition == 'higher' else v < 0 if condition == 'lower' else v == 0 for v in vals)
                record[field+'_'+condition+'_n'] = count
                record[field+'_'+condition+'_proportion'] = count/len(valid) if valid else None
            record['F2_above_random_p975_n'] = sum(r['F2'] > r['random_p975'] for r in valid)
            record['F2_below_random_p025_n'] = sum(r['F2'] < r['random_p025'] for r in valid)
            record['mean_random_ge_F2_proportion'] = float(np.mean([r['proportion_random_ge_F2'] for r in valid])) if valid else None
            result.append(record)
    return result


def plots(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    groups = [[r for r in rows if r['F2'] is not None and (mode == 'Primary' or r['strict_residual_pass'])]
              for mode in ['Primary', 'Sensitivity']]
    def save(fig, name):
        fig.savefig(OUT/'figures'/f'{name}.png', dpi=300, bbox_inches='tight')
        fig.savefig(OUT/'figures'/f'{name}.svg', bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, group, mode in zip(axes, groups, ['Primary', 'Sensitivity']):
        ax.plot([-1, 1], [-1, 1], ls='--', color='#888888', lw=1, label='F2 = F1')
        for cat, name, color in zip(CATS, NAMES, COLORS):
            sub = [r for r in group if r['current_label'] == cat]
            ax.scatter([r['F1'] for r in sub], [r['F2'] for r in sub], color=color, label=name, s=40)
            for r in sub:
                ax.annotate(str(r['test_index']), (r['F1'], r['F2']), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set(xlim=(-1.03, 1.03), ylim=(-1.03, 1.03), xlabel='F1: single-unit Spearman',
               title=f'{mode} (n={len(group)} Tweets)')
        ax.set_aspect('equal'); ax.grid(alpha=.15)
    axes[0].set_ylabel('F2: additive-pair Spearman')
    axes[1].legend(loc='lower right', fontsize=9, frameon=False)
    fig.suptitle('Single-unit vs. additive-pair faithfulness'); fig.tight_layout()
    save(fig, 'F1_vs_F2_paired_scatter')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, group, mode in zip(axes, groups, ['Primary', 'Sensitivity']):
        for j, cat in enumerate(CATS):
            sub = [r for r in group if r['current_label'] == cat]
            if not sub: continue
            for field, offset, color in [('F1', -.16, '#3676a5'), ('F2', .16, '#d58b3a')]:
                vals = [r[field] for r in sub]
                ax.boxplot([vals], positions=[j+offset], widths=.24, showfliers=False, patch_artist=True,
                           boxprops={'facecolor': color, 'alpha': .25}, medianprops={'color': color})
                for r in sub:
                    ax.scatter(j+offset, r[field], s=18, color=color, zorder=3)
            for r in sub: ax.plot([j-.16, j+.16], [r['F1'], r['F2']], color='#999999', lw=.5, alpha=.4)
        ax.set_xticks(range(3), [f'{n}\nn={sum(r["current_label"]==c for r in group)}' for n,c in zip(NAMES,CATS)])
        ax.set(title=f'{mode} (n={len(group)})', ylim=(-1.05, 1.05)); ax.axhline(0,color='gray',lw=.7)
    axes[0].set_ylabel('Faithfulness Spearman')
    axes[1].legend(handles=[Line2D([],[],color='#3676a5',marker='o',ls='',label='F1'),Line2D([],[],color='#d58b3a',marker='o',ls='',label='F2')],frameon=False)
    fig.suptitle('Category distributions; each connected pair is one Tweet'); fig.tight_layout()
    save(fig, 'category_F1_F2_distributions')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
    lim=max(.1,max(abs(r['D']) for r in rows if r['D'] is not None)*1.2)
    for ax, group, mode in zip(axes, groups, ['Primary', 'Sensitivity']):
        for j, (cat, color) in enumerate(zip(CATS,COLORS)):
            sub=[r for r in group if r['current_label']==cat]
            if not sub: continue
            ax.boxplot([[r['D'] for r in sub]],positions=[j],widths=.45,showfliers=False,patch_artist=True,
                       boxprops={'facecolor':color,'alpha':.25},medianprops={'color':color})
            offsets=np.linspace(-.13,.13,len(sub))
            ax.scatter(j+offsets,[r['D'] for r in sub],color=color,s=28)
        ax.axhline(0,color='#444444',ls='--',lw=1)
        ax.set_xticks(range(3),[f'{n}\nn={sum(r["current_label"]==c for r in group)}' for n,c in zip(NAMES,CATS)])
        ax.set(title=f'{mode} (n={len(group)})',ylim=(-lim,lim))
    axes[0].set_ylabel('D = F2 − F1')
    fig.suptitle('Change in rank agreement under joint perturbation'); fig.tight_layout()
    save(fig, 'category_D_distributions')
    fig, axes = plt.subplots(1, 2, figsize=(13, 12), sharex=True)
    for ax, group, mode in zip(axes, groups, ['Primary', 'Sensitivity']):
        ordered=sorted(group,key=lambda r:(CATS.index(r['current_label']),r['test_index']))
        for y,r in enumerate(ordered):
            ax.hlines(y,r['random_p025'],r['random_p975'],color='#e9ba83',lw=2,alpha=.8)
            ax.plot([r['random_mean'],r['F2']],[y,y],color='#bbbbbb',lw=.6)
            ax.scatter(r['random_mean'],y,color='#d6872e',marker='D',s=24,zorder=3)
            ax.scatter(r['F2'],y,color='#326f9b',s=27,zorder=4)
        short={'polarity_contrast':'P','situational_irony':'S','other_verbal_irony':'O'}
        ax.set_yticks(range(len(ordered)),[f'{short[r["current_label"]]} · {r["test_index"]}' for r in ordered])
        ax.invert_yaxis();ax.axvline(0,color='gray',ls='--',lw=.7)
        ax.set(xlim=(-1.03,1.03),xlabel='Joint faithfulness Spearman',title=f'{mode} (n={len(group)} Tweets)')
    fig.legend(handles=[Line2D([],[],color='#326f9b',marker='o',ls='',label='Actual F2'),
                       Line2D([],[],color='#d6872e',marker='D',ls='',label='Random mean'),
                       Line2D([],[],color='#e9ba83',lw=2,label='Random 2.5–97.5% range (not CI)')],
               loc='lower center',ncol=3,frameon=False)
    fig.suptitle('Actual F2 vs. structured unit-permutation baseline\n10,000 permutations per Tweet; P/S/O denote categories')
    fig.tight_layout(rect=(0,.04,1,.94));save(fig,'F2_vs_structured_random')


def build_report(rows, groups, elapsed):
    lines=['# Level 2 Phase 2：联合归因忠实度探索性实验','',
           '## 定义与文献位置','',
           'Aij=Ai+Aj，Δij=f(x)−f(mask_ij)，F2=Spearman(Aij,Δij)，D=F2−F1。保留signed数值、class-1 raw logit、原始v0.1单位及全部无序词对，不按效应或非加性筛选。F1直接复用且逐条用原向量和Level1原始checkpoint重新核算一致。',
           '', '本设计借鉴[Ancona et al. (2018) §4–4.1](https://arxiv.org/html/1711.06104v4#S4.SS1)的归因求和与组扰动对照思想。原文实证使用随机子集、零替换与Pearson相关；本项目采用全部二元组、文本`<mask>`与Spearman，是明确的操作化改编，不称为原文指标的逐字复现。不是新归因方法，也没有重新计算联合LIG。','',
           '## 完整性与运行','',
           f'- 30条Tweet、4905个不同无序对；F2定义成功{sum(r["F2"] is not None for r in rows)}条。每条10000次结构保留的随机置换。纯数据分析耗时（不含画图/报告）{elapsed:.2f}秒；模型/LIG/masking新增调用均为0。',
           '- 校验冻结标签、原文、单位范围、已存Ai/Aj、单mask与联合mask效应、词对完整覆盖、Level1原始checkpoint与masking来源SHA，以及Phase1全部文件封存。',
           '- Spearman使用average midranks，精确保留ties；不足2项、常数序列、非有限值与长度不一致返回NA及原因，不填0。双精度计算，不对浮点近似相等额外设tie容差。',
           '- Primary：本批全部mapping-valid；Sensitivity：absolute_delta≤0.005且relative_delta≤0.01，无近零分母豁免。沿用Level1保存的denominator warning；不更改或重算残差。Sensitivity与Primary重叠，是同一批数据的子集，不是独立验证。','',
           '## 结构保留的随机基线','',
           f'- 固定seed={SEED}；每Tweet独立PCG64流来自SeedSequence([seed,test_index])。每次将原始signed单位归因值随机分配到原单位位置，再沿原词对索引求和。共享单位的所有词对仍共享同一个置换后的归因。',
           '- 不是直接打乱词对得分，不是置换unit ranks后相加，也不是random masking；联合扰动effect保持不变，新增模型查询为0。保留单位归因多重集和ties。',
           '- 保存每Tweet10000个置换索引与原始随机分数。重复置换允许出现；单位数较少时不把10000次声称为10000个不同排列。',
           '- random SD为ddof=1，分位数用NumPy linear插值。记录random≥F2比例、random<F2与≤F2比例；它们描述实际F2在Monte Carlo分布的位置，不据此给出显著性结论。随机2.5–97.5%区间是分布范围，不是均值的95%CI。','',
           '## 逐Tweet等权的总体和类别描述','',
           '| 分析 | 类别 | n | F1 mean / median | F2 mean / median | D mean / median | F2>F1 / < / = | Random mean¹ | F2>random mean |',
           '|---|---|---:|---|---|---|---|---:|---|']
    for g in groups:
        fmt=lambda field:f'{g[field+"_mean"]:.4f} / {g[field+"_median"]:.4f}' if g[field+'_mean'] is not None else 'NA'
        lines.append(f'| {g["analysis"]} | {g["category"]} | {g["valid_paired_Tweets"]} | {fmt("F1")} | {fmt("F2")} | {fmt("D")} | {g["D_higher_n"]}/{g["D_lower_n"]}/{g["D_equal_n"]} | {g["random_mean_mean"]:.5f} | {g["F2_minus_random_mean_higher_n"]}/{g["valid_paired_Tweets"]} |')
    lines += ['', '¹ 每条Tweet的random mean再等权平均；不是将词对或所有Monte Carlo重复当独立文本。完整SD、分位数、比例、逐Tweet差值见CSV/JSON。','',
              '## 本批观察（与原因推测分开）','']
    for mode in ['Primary','Sensitivity']:
        g=next(g for g in groups if g['analysis']==mode and g['category']=='all_three')
        lines.append(f'- {mode}：F1均值{g["F1_mean"]:.4f}，F2均值{g["F2_mean"]:.4f}，D均值{g["D_mean"]:+.4f}、中位数{g["D_median"]:+.4f}；F2高于F1 {g["D_higher_n"]}条、低于{g["D_lower_n"]}条、相等{g["D_equal_n"]}条。F2高于逐Tweet随机均值{g["F2_minus_random_mean_higher_n"]}/{g["valid_paired_Tweets"]}条。')
        for cat in CATS:
            g=next(g for g in groups if g['analysis']==mode and g['category']==cat)
            lines.append(f'  - {cat}（n={g["valid_paired_Tweets"]}）：D均值{g["D_mean"]:+.4f}、中位数{g["D_median"]:+.4f}；F2>F1为{g["D_higher_n"]}条，F2< F1为{g["D_lower_n"]}条。')
    lines += ['', '上述方向与大小只描述该探索样本。可能的原因包括加性求和的平滑、不同扰动规模、非加性、原始归因尺度及排序任务的改变；本轮不能区分这些原因。不能把三类D差异直接归因于某种语言机制，也不能把随机分布位置解释成已完成的显著性检验。','',
              '## 30条逐Tweet结果','',
              '| index | 类别 | 单位/词对 | F1 | F2 | D | Random mean | random≥F2比例 | Sensitivity |',
              '|---:|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        f=lambda key:f'{r[key]:+.6f}' if r[key] is not None else 'NA'
        lines.append(f'| {r["test_index"]} | {r["current_label"]} | {r["unit_count"]}/{r["pair_count"]} | {f("F1")} | {f("F2")} | {f("D")} | {f("random_mean")} | {r["proportion_random_ge_F2"] if r["proportion_random_ge_F2"] is not None else "NA"} | {r["strict_residual_pass"]} |')
    lines += ['',
              '## 解释边界','',
              '- F2高于F1只说明同一加性LIG在“二元组求和与联合mask”的排序任务下相关性更高，不能解释为新方法胜过原方法；F1和F2的扰动规模、排序对象与相关结构不同。',
              '- Aij完全由旧Ai决定，没有捕获新的interaction attribution；不能因为D为正就说LIG已解释或识别语言学交互。联合效应仍包括mask引入的分布变化和重新tokenize影响。',
              '- 本批每类10条是Phase1探索样本，不是全311条结论；无正式显著性检验、p值或多重比较结论。4905个词对嵌套于30条Tweet，300000次置换也不增加Tweet样本量。',
              '- 本轮没有根据结果修改Aij、阈值、归一化或质量规则，没有设计局部指标、词对筛选或Level3。保留Phase1的探索样本排除清单。','',
              '## 文件位置与复现','',
              '- 项目根目录新增脚本：analyze_level2_phase2_joint_faithfulness.py；合成测试：test_level2_phase2_joint_faithfulness.py。均无模型依赖导入或推理调用。',
              '- 本目录run_config.json冻结输入SHA、运行环境、抽样索引、公式与seed；per_tweet_results.csv为30条逐Tweet结果；group_statistics.csv为两套总体和三类分组描述；all_pair_joint_attributions.csv为4905对完整原字段及Aij与排名。',
              '- random_distributions/<index>.csv保存完整10000次随机分数；random_permutations/<index>.npz保存对应单位置换索引与scores，perm[b,k]表示第b次将原单位perm[b,k]的归因放到位置k（0-based）。',
              '- figures/含四张PNG/SVG：F1_vs_F2_paired_scatter、category_F1_F2_distributions、category_D_distributions、F2_vs_structured_random；所有图表源数值来自per_tweet_results.csv和group_statistics.csv。',
              '- exceptions.csv保留所有异常/质量提示，不因残差未过阈值从Primary删除；verification.json记录源码/输入/历史文件核对；SHA256SUMS.txt封存所有新增产物。',
              '- 原环境使用`.venv/bin/python -B -m unittest test_level2_phase2_joint_faithfulness -v`和`.venv/bin/python -B analyze_level2_phase2_joint_faithfulness.py`。输出目录存在时脚本拒绝覆盖；需在干净工作副本中复现，不能对历史结果直接重跑覆盖。']
    return '\n'.join(lines)+'\n'


def main():
    require(not OUT.exists(), 'Output exists; never overwrite or regenerate random draws')
    protected = {}
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {'.git','.venv','venv','node_modules','__pycache__','.cache','.pytest_cache'}]
        for name in files:
            p=Path(folder)/name
            if p.is_file() and name != '.DS_Store': protected[str(p.relative_to(ROOT))]=sha(p)
    for line in (SOURCE/'SHA256SUMS.txt').read_text().splitlines():
        expected, name=line.split('  ',1)
        require(sha(SOURCE/name)==expected, 'Phase1 seal changed: '+name)
    manifest=json.loads((SOURCE/'run_config_and_sample.json').read_text())
    OUT.mkdir();(OUT/'figures').mkdir();(OUT/'random_distributions').mkdir();(OUT/'random_permutations').mkdir()
    config={'phase':'Level2 Phase2 exploratory additive-pair faithfulness','formula':'Aij=Ai+Aj; F2=Spearman(Aij,delta_ij); D=F2-F1',
            'seed':SEED,'permutations_per_Tweet':REPETITIONS,'rng':'NumPy PCG64; SeedSequence([seed,test_index])',
            'randomization':'Permute signed unit VALUES, then sum using original all-unordered-pair indices; preserve shared-unit structure',
            'sampling':'All30 Phase1 Tweets and all4905 pairs, no resampling or effect selection',
            'primary':'All saved mapping-valid Tweets; retain residual failures',
            'sensitivity':'Same Tweets satisfying saved absolute_delta<=0.005 AND relative_delta<=0.01; no near-zero exemption',
            'rank_ties':'average midranks, no tolerance based coalescing','undefined':'NA with Level1 reason; never fill zero',
            'comparison_equal_rule':'Exact computed score equality, no posthoc tolerance',
            'new_model_calls':0,'new_LIG_calls':0,'new_masking_calls':0,'dtype':'float64 for sums and correlations',
            'sample_indices':[s['test_index'] for s in manifest['sample']],
            'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','matplotlib']},
            'analysis_thread_env':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']},
            'protected_prior_sha256':protected,'recorded_before_F2_and_random_computation':True,
            'source_paper':'https://arxiv.org/html/1711.06104v4#S4.SS1',
            'paper_adaptation':'Original empirical Pearson/zero-replacement sampled subsets; this project Spearman/<mask>/exhaustive pairs'}
    write_json(OUT/'run_config.json',config)
    t0=time.perf_counter();rows=[];allpairs=[];checks=[];exceptions=[]
    for s in manifest['sample']:
        idx=s['test_index'];start=time.perf_counter()
        inp=json.loads((SOURCE/f'inputs/{idx}.json').read_text());d=inp['level1']
        checkpoint=ROOT/f'outputs/full311_faithfulness_800/checkpoints/{idx}.json'
        require(json.loads(checkpoint.read_text())==d,'Level1 original checkpoint differs')
        for p,h in inp['source_sha256'].items(): require(sha(ROOT/p)==h,'Original Level1 source changed: '+p)
        require(d['mapping_valid'] and d['current_label']==s['current_label'],'Category/mapping mismatch')
        strict=d['run']['absolute_delta']<=.005 and d['run']['relative_delta']<=.01
        require(strict==d['strict_residual_pass'],'Sensitivity classification inconsistent')
        records=[json.loads(line) for line in (SOURCE/f'pairs/{idx}.jsonl').read_text().splitlines()]
        a=np.asarray(d['word_attributions'],dtype=np.float64);e=np.asarray(d['masking_logit_differences'],dtype=np.float64)
        pairs=np.asarray(list(itertools.combinations(range(len(a)),2)),dtype=int)
        require(len(records)==len(pairs)==s['planned_pair_queries'],'Incomplete pair coverage')
        f1,err1=rho(a,e)
        require(err1 is None and abs(f1-d['faithfulness_spearman'])<1e-12,'F1 not identical to Level1')
        require(abs(f1-float(spearmanr(a,e).statistic))<1e-12,'F1 scipy mismatch')
        sums=pair_sums(a,pairs);effects=np.asarray([r['delta_ij'] for r in records],dtype=np.float64)
        for r,(i,j) in zip(records,pairs):
            require((r['unit_i_index'],r['unit_j_index'])==(int(i),int(j)),'Pair order mismatch')
            require(r['status']=='success' and r['tweet_index']==idx and r['tweet_text']==d['tweet_text'] and r['irony_category']==d['current_label'],'Record mismatch')
            require(r['lig_i']==a[i] and r['lig_j']==a[j] and r['delta_i']==e[i] and r['delta_j']==e[j],'Reuse mismatch')
            require(r['single_unit_faithfulness']==d['faithfulness_spearman'],'Pair F1 differs')
            require(abs(r['delta_ij']-(r['original_logit']-r['joint_masked_logit']))<1e-12,'Joint effect sign mismatch')
        f2,reason=rho(sums,effects)
        orders,scores,random_reason=structured_random(a,pairs,effects,idx)
        require(reason==random_reason,'Random validity differs')
        pair_ranks=rankdata(sums,method='average') if np.isfinite(sums).all() else [None]*len(sums)
        effect_ranks=rankdata(effects,method='average') if np.isfinite(effects).all() else [None]*len(effects)
        for k,r in enumerate(records):
            allpairs.append(dict(r,additive_joint_attribution=float(sums[k]),joint_attribution_ascending_midrank=float(pair_ranks[k]),
                                 joint_effect_ascending_midrank=float(effect_ranks[k])))
        if f2 is not None:
            require(abs(f2-float(spearmanr(sums,effects).statistic))<1e-12,'F2 scipy mismatch')
            # Independently recompute selected saved permutations with scipy, not the batch helper.
            maxgap=0.
            for k in [0,1,REPETITIONS//2,REPETITIONS-1]:
                pa=a[orders[k]];explicit=[pa[i]+pa[j] for i,j in pairs]
                gap=abs(float(spearmanr(explicit,effects).statistic)-scores[k]);maxgap=max(maxgap,gap)
            require(maxgap<1e-12,'Structured random scores differ from independent scipy')
            with (OUT/f'random_permutations/{idx}.npz').open('xb') as f:
                np.savez_compressed(f,unit_permutation_indices=orders,scores=scores,pair_indices=pairs,original_unit_attributions=a,joint_effects=effects)
            write_csv(OUT/f'random_distributions/{idx}.csv',[{'iteration_0based':k,'random_F2':float(v)} for k,v in enumerate(scores)])
            stats=describe(scores)
        else: stats={k:None for k in ['mean','median','sd','p025','p975','min','max']};maxgap=None
        row={'test_index':idx,'tweet_text':d['tweet_text'],'current_label':d['current_label'],
             'unit_count':len(a),'pair_count':len(records),'mapping_valid':d['mapping_valid'],
             'strict_residual_pass':strict,'absolute_delta':d['run']['absolute_delta'],'relative_delta':d['run']['relative_delta'],
             'denominator_warning':d['denominator_warning'],'near_zero_logit_difference':d['near_zero_logit_difference'],
             'boundary_approximation':d['boundary_approximation'],'F1':d['faithfulness_spearman'],'F1_recomputed':f1,
             'F2':f2,'D':f2-d['faithfulness_spearman'] if f2 is not None else None,'metric_reason':reason,
             'random_mean':stats['mean'],'random_median':stats['median'],'random_sd':stats['sd'],
             'random_p025':stats['p025'],'random_p975':stats['p975'],'random_min':stats['min'],'random_max':stats['max'],
             'F2_minus_random_mean':f2-stats['mean'] if f2 is not None else None,
             'proportion_random_ge_F2':float(np.mean(scores>=f2)) if f2 is not None else None,
             'proportion_random_lt_F2':float(np.mean(scores<f2)) if f2 is not None else None,
             'proportion_random_le_F2':float(np.mean(scores<=f2)) if f2 is not None else None,
             'random_seed':SEED,'random_stream_test_index':idx,'random_permutations':len(scores) if scores is not None else 0,
             'analysis_seconds':time.perf_counter()-start}
        rows.append(row);checks.append({'test_index':idx,'F1_Level1_gap':abs(f1-d['faithfulness_spearman']),
                                       'F2_scipy_checked':f2 is not None,'random_scipy_maxgap':maxgap,'all_pairs_verified':len(records)})
        if reason or not strict or d['boundary_approximation'] or d['denominator_warning']:
            exceptions.append({k:row[k] for k in ['test_index','current_label','metric_reason','strict_residual_pass','absolute_delta','relative_delta','boundary_approximation','denominator_warning']})
        print(json.dumps({k:row[k] for k in ['test_index','F1','F2','D','random_mean','strict_residual_pass']}),flush=True)
    require(len(rows)==30 and len(allpairs)==4905,'Total coverage mismatch')
    elapsed=time.perf_counter()-t0
    groups=summaries(rows)
    write_csv(OUT/'per_tweet_results.csv',rows);write_csv(OUT/'all_pair_joint_attributions.csv',allpairs)
    write_csv(OUT/'group_statistics.csv',groups)
    if exceptions:write_csv(OUT/'exceptions.csv',exceptions)
    write_json(OUT/'summary.json',{'config_without_file_hashes':{k:v for k,v in config.items() if k!='protected_prior_sha256'},
                                 'counts':{'Tweets':30,'pairs':4905,'Primary':30,'Sensitivity':sum(r['strict_residual_pass'] for r in rows),
                                           'defined_F2':sum(r['F2'] is not None for r in rows),'random_draws':sum(r['random_permutations'] for r in rows)},
                                 'analysis_seconds_before_plots':elapsed,'groups':groups,'undefined':[r for r in rows if r['metric_reason']]})
    plots(rows)
    with (OUT/'report_zh.md').open('x',encoding='utf-8') as f:f.write(build_report(rows,groups,elapsed))
    changed=[p for p,h in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    require(not changed,'Prior research files modified: '+str(changed))
    write_json(OUT/'verification.json',{'prior_files_unchanged':True,'prior_files_checked':len(protected),
                                      'excluded_metadata_only':['.DS_Store'],'per_Tweet_checks':checks,
                                      'new_model_calls':0,'new_LIG_calls':0,'new_masking_calls':0,
                                      'runtime_seconds_including_plots':time.perf_counter()-t0})
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    with (OUT/'SHA256SUMS.txt').open('x') as f:f.write(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in files))
    print(json.dumps({'completed':True,'output':str(OUT),'analysis_seconds':elapsed,'Primary':30,'Sensitivity':sum(r['strict_residual_pass'] for r in rows)}),flush=True)


if __name__ == '__main__':
    main()
