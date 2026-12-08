"""Offline random RANKING baseline; never imports model/experiment modules.

Run --audit-only before the default run. All outputs are exclusive creations.
200-step main analysis, 400-step numerical sensitivity; never select by score.
"""
import argparse
import collections
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
LABEL_PATH = ROOT / 'annotation_full_311_v03_human_revision_01/irony_test_311_labels_v03_human_revision_01.csv'
OUT = ROOT / 'outputs/random_attribution_baseline'
SEED = 20261101
PERMUTATIONS = 10000
COMPARISON_TOLERANCE = 1e-12
SOURCES = {'random50': 'outputs/random50_lig_stability.csv',
           'targeted_diagnostic': 'outputs/word_faithfulness_stability.csv'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector_hash(values):
    return hashlib.sha256(json.dumps(values, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metric_error(a, b):
    if len(a) != len(b):
        return 'vector_length_mismatch'
    if len(a) < 2:
        return 'insufficient_units'
    if not all(math.isfinite(v) for v in list(a) + list(b)):
        return 'nonfinite_values'
    if len(set(a)) < 2:
        return 'constant_attribution_sequence'
    if len(set(b)) < 2:
        return 'constant_masking_sequence'
    return None


def normalized_ranks(values):
    ranks = rankdata(values, method='average')
    centered = ranks - ranks.mean()
    return centered / np.linalg.norm(centered)


def ranking_comparison(a, b, index, repetitions=PERMUTATIONS, seed=SEED):
    """Permute the observed midrank MULTISET, preserving attribution ties.

    Both scores use Pearson correlation of average ranks, i.e. Spearman.
    Same index/seed yields identical positional permutations across resolutions.
    """
    error = metric_error(a, b)
    if error:
        return None, None, error
    x, y = normalized_ranks(a), normalized_ranks(b)
    lig = float(np.clip(np.dot(x, y), -1, 1))
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(index)]))
    orders = np.asarray([rng.permutation(len(a)) for _ in range(repetitions)])
    random_scores = np.clip(np.sum(x[orders] * y[None, :], axis=1), -1, 1)
    require(np.isfinite(random_scores).all(), 'Nonfinite permutation result')
    return lig, random_scores, None


def verify_checksum_file(folder):
    for line in (folder / 'SHA256SUMS.txt').read_text().splitlines():
        expected, name = line.split('  ', 1)
        require(sha(folder / name) == expected, f'Existing seal changed: {folder / name}')


def audit():
    verify_checksum_file(LABEL_PATH.parent)
    verify_checksum_file(ROOT / 'annotation_full_311_v03')
    labels = read_csv(LABEL_PATH)
    base = read_csv(ROOT / 'baseline_results.csv')
    require(len(base) == 784 and len(labels) == 311, 'Unexpected dataset scope')
    label_by_id = {int(r['tweet_eval_index']): r for r in labels}
    require(len(label_by_id) == 311, 'Duplicate label index')
    require(set(label_by_id) == {i for i, r in enumerate(base) if r['true_label'] == '1'}, 'Frozen label scope mismatch')
    allowed = {'polarity_contrast', 'situational_irony', 'other_verbal_irony', 'uncertain'}
    for i, r in label_by_id.items():
        require(r['tweet_text'] == base[i]['text'], f'Frozen label text mismatch {i}')
        require(r['current_label'] in allowed, f'Invalid frozen label {i}')
    settings = json.loads((ROOT / 'outputs/random50_lig_stability_summary.json').read_text())
    targeted = json.loads((ROOT / 'outputs/word_faithfulness_stability_summary.json').read_text())
    require(settings['snapshot_revision'] == targeted['snapshot_revision'], 'Model snapshot mismatch')
    require(settings['settings']['target'] == 1 and settings['settings']['output'] == 'raw logits', 'Target/output mismatch')
    targeted_runs = {int(r['test_index']): json.loads(r['runs'])
                     for r in read_csv(ROOT / 'outputs/lig_targeted_convergence.csv')}
    samples, invalid, cohort_indices = [], [], {}
    for cohort, filename in SOURCES.items():
        rows = read_csv(ROOT / filename)
        indices = [int(r['test_index']) for r in rows]
        require(len(indices) == len(set(indices)), f'Duplicate tweets in {cohort}')
        cohort_indices[cohort] = indices
        for row in rows:
            i = int(row['test_index'])
            require(row['text'] == base[i]['text'], f'Source text mismatch {i}')
            if row['status'] not in {'success', 'valid'}:
                invalid.append({'cohort': cohort, 'test_index': i, 'status': row['status'],
                                'reason': row['errors'], 'missing_masking_vector': not bool(row['masking_logit_differences'])})
                continue
            require(not json.loads(row['errors']), f'Unexpected computation errors {i}')
            if cohort == 'random50':
                require(row['mapping_status'] == 'valid' and not json.loads(row['mapping_errors']), f'Invalid mapping {i}')
            units = json.loads(row['units'])
            effects = json.loads(row['masking_logit_differences'])
            require(len(units) == len(effects) == int(row['unit_count']), f'Unit/vector length mismatch {i}')
            require(vector_hash(effects) == row['masking_vector_sha256'], f'Masking vector hash mismatch {i}')
            original = float(row.get('original_logit') or row['original_class1_logit'])
            previous_end = 0
            for j, unit in enumerate(units):
                start, end = unit['start'], unit['end']
                require(previous_end <= start < end <= len(row['text']), f'Illegal/overlapping spans {i}')
                previous_end = end
                require(unit['text'] == row['text'][start:end], f'Span text mismatch {i}')
                require(unit['masked_text'] == row['text'][:start] + '<mask>' + row['text'][end:], f'Masking rule mismatch {i}')
                require(abs((original - unit['perturbed_class1_logit']) - effects[j]) < 1e-6, f'Masking sign mismatch {i}')
                require(effects[j] == unit['logit_difference'], f'Masking order mismatch {i}')
            runs = json.loads(row['runs']) if cohort == 'random50' else targeted_runs[i]
            for step in (200, 400):
                run = next(r for r in runs if r['n_steps'] == step)
                require(run['status'] == 'success' and run['actual_positions_audit_passed'], f'Run failed or position audit missing {i}/{step}')
                require(max(abs(run['actual_path_start_logit'] - run['baseline_logit']),
                            abs(run['actual_path_end_logit'] - run['original_logit']),
                            abs(run['original_logit_change']), abs(run['original_logit'] - original)) <= 1e-6,
                        f'Endpoint/logit mismatch {i}/{step}')
                a = json.loads(row[f'word_attributions_{step}'])
                error = metric_error(a, effects)
                if error:
                    invalid.append({'cohort': cohort, 'test_index': i, 'n_steps': step, 'reason': error})
                    continue
                expected_tokens = [k for k, special in enumerate(run['special_tokens_mask']) if not special]
                assigned = [k for u in units for k in u['assigned_token_indices']]
                require(sorted(assigned) == expected_tokens, f'Lost/duplicated token assignment {i}')
                reconstructed = [sum(run['token_attributions'][k] for k in u['assigned_token_indices']) for u in units]
                require(np.allclose(a, reconstructed, rtol=0, atol=1e-12), f'Signed aggregation mismatch {i}/{step}')
                saved = float(row[f'faithfulness_{step}'])
                computed = float(spearmanr(a, effects).statistic)
                require(abs(saved - computed) <= 1e-12, f'Saved Spearman mismatch {i}/{step}')
                samples.append({'cohort': cohort, 'test_index': i, 'n_steps': step,
                                'text': row['text'], 'category': label_by_id[i]['current_label'] if i in label_by_id else 'binary_non_irony',
                                'true_binary_label': int(base[i]['true_label']), 'unit_count': len(units),
                                'a': a, 'effects': effects, 'units': units, 'run': run,
                                'saved_spearman': saved, 'source_file': filename,
                                'boundary_approximation': row['boundary_approximation'] == 'True',
                                'masking_vector_sha256': row['masking_vector_sha256']})
    require(not (set(cohort_indices['random50']) & set(cohort_indices['targeted_diagnostic'])), 'Overlapping cohorts')
    legacy = read_csv(ROOT / 'outputs/boundary_sensitivity.csv')
    endpoint = read_csv(ROOT / 'outputs/lig_endpoint_fix.csv')
    report = {
        'cohort_indices': cohort_indices,
        'complete_unique_tweets': len({s['test_index'] for s in samples}),
        'valid_tweet_step_rows': len(samples), 'invalid_cases': invalid,
        'category_counts_random50': dict(collections.Counter(s['category'] for s in samples if s['cohort'] == 'random50' and s['n_steps'] == 200)),
        'boundary_approximation_tweets': sorted({s['test_index'] for s in samples if s['boundary_approximation']}),
        'original_prediction_and_endpoint_checks': 'All selected saved runs consistent within 1e-6; verified saved records, no new model calls.',
        'rank_checks': 'Saved Spearman reproduced; signed attribution sums reproduced from saved token vectors; average ties.',
        'legacy_boundary_file': {'rows': len(legacy), 'indices': [int(r['test_index']) for r in legacy],
                                 'full_vectors_recoverable': True,
                                 'not_pooled_reason': 'Legacy 20-step pre-endpoint-fix cohort; not combined with corrected 200/400-step analyses. Unit attribution/effect stored inside units.'},
        'endpoint_diagnostic_file': {'rows': len(endpoint), 'unique_indices': sorted({int(r['test_index']) for r in endpoint}),
                                     'full_vectors_recoverable': 'Yes, join word_attributions to same-index boundary_sensitivity units/masks.',
                                     'not_pooled_reason': 'Separate two-case endpoint diagnostic; 146 overlaps targeted cohort. 145 not added to predeclared main/targeted cohorts.'},
        'qc_token_only_file': 'lig_quality_control.csv has complete token runs but no own masking vectors/unit maps. Do not infer missing masks; overlap may be joined to other saved files.',
        'targeted_token_only_file': 'lig_targeted_convergence.csv is joined by test_index/n_steps to word_faithfulness_stability.csv for token aggregation and endpoint checks, not counted again.',
        'repeat_policy': 'Two resolutions per Tweet, not independent Tweets. 200 main, 400 sensitivity. Cohorts reported separately.',
        'coverage_limit': 'No complete 311-row LIG+masking file. Random50 contains only 24 binary-irony Tweets. All categories use frozen current_label; non-irony reported separately.',
        'snapshot_revision': settings['snapshot_revision'], 'settings': settings['settings'],
        'label_counts_frozen': dict(collections.Counter(r['current_label'] for r in labels)),
        'source_files': list(SOURCES.values()) + ['outputs/lig_targeted_convergence.csv', 'outputs/random50_lig_stability_summary.json',
                       'outputs/word_faithfulness_stability_summary.json', 'outputs/boundary_sensitivity.csv',
                       'outputs/lig_endpoint_fix.csv', 'outputs/lig_quality_control.csv', 'baseline_results.csv', str(LABEL_PATH.relative_to(ROOT))],
    }
    return samples, report


def distribution(values):
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'min': None, 'max': None}
    a = np.asarray(values, dtype=float)
    return {'n': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'min': float(a.min()), 'max': float(a.max())}


def summarize(rows):
    valid = [r for r in rows if r['status'] == 'valid']
    return {
        'valid_tweet_count': len(valid),
        'lig_spearman': distribution([r['lig_spearman'] for r in valid]),
        'random_per_tweet_mean': distribution([r['random_mean'] for r in valid]),
        'random_per_tweet_median': distribution([r['random_median'] for r in valid]),
        'paired_lig_minus_random_mean': distribution([r['lig_minus_random_mean'] for r in valid]),
        'lig_greater_than_random_mean_count': sum(r['lig_minus_random_mean'] > COMPARISON_TOLERANCE for r in valid),
        'lig_greater_than_random_mean_proportion': sum(r['lig_minus_random_mean'] > COMPARISON_TOLERANCE for r in valid) / len(valid) if valid else None,
        'per_tweet_proportion_random_ge_lig': distribution([r['proportion_random_ge_lig'] for r in valid]),
    }


def plot_results(rows, output):
    os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='random-ranking-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, step in zip(axes, [200, 400]):
        data = sorted((r for r in rows if r['cohort'] == 'random50' and r['n_steps'] == step and r['status'] == 'valid'), key=lambda r:r['test_index'])
        x = np.arange(len(data))
        median = [r['random_median'] for r in data]
        low = [r['random_p025'] for r in data]
        high = [r['random_p975'] for r in data]
        ax.fill_between(x, low, high, color='#b8c9dd', alpha=.65, label='Random per-Tweet central 95% range')
        ax.plot(x, median, color='#536c85', linewidth=1, label='Random per-Tweet median')
        ax.scatter(x, [r['lig_spearman'] for r in data], color='#b64229', s=20, label='Signed LIG')
        ax.axhline(0, color='gray', linewidth=.6)
        ax.set(title=f'{step} integration steps; same 50 Tweets', xlabel='Tweet position (sorted by test index)', ylim=(-1.03, 1.03))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Spearman with unchanged masking effects')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('LIG vs random attribution-rank permutation (10,000 / Tweet)')
    fig.text(.5, .96, 'Random ranking baseline; no new masking or model queries. Shading is not a confidence interval for LIG.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .93))
    fig.savefig(output, dpi=180)
    plt.close(fig)


DESIGN = '''# Equal-budget Random Attribution Ranking Comparison

## 冻结与分析范围

人工修订全量标签按 current_label 冻结，原 CSV 字节快照为 frozen_labels.csv，SHA-256 见 summary.json。保持指南 v0.3、语言学单位 v0.1 和原边界近似规则。保留 Codex 初始判断字段，但分类汇总只读 current_label；不把该修订结果当独立盲标或官方真值。

主分析用预先随机抽取的 50 条（原种子 20261022，排除旧 QC 20 条），200 步为主版本，400 步为固定的数值敏感性版本。选择来自现有工作流及可用数据，不以 Faithfulness 高低决定步数。另将既有异常诊断的 10 条独立列为 supplemental：9 条可计算，495 mapping invalid，保留失败行。不得将它们合并为随机 59 条。重复步数不增加 Tweet 分母。

## 完全相同的评价预算

逐条使用源文件的全部有效 linguistic units（含标点、hashtag、引用跨度等），signed subword 归因相加，保留跨边界 token 完整归给唯一 quoted unit 的既有近似。原近似可能让相邻标点单位归因为零，继续保留该单位及其 masking，不按归因非零筛选。

masking effect 固定为原句 class-1 raw logit 减原始字符跨度替换为一个 <mask> 后的 logit。所有其他字符原样保留。核对保存的 masked_text、起止位置、向量哈希、效应符号、token 聚合、端点及原 logit，随后只读向量。**没有随机 masking、模型加载、tokenizer 加载或模型查询。**

Spearman = Pearson(average_rank(signed attribution), average_rank(signed masking effect))。两边的并列均用平均秩，不取绝对值，不反向。每条以 NumPy default_rng(SeedSequence([20261101, test_index])) 生成 10,000 个单位位置的随机置换，重新安排已有 attribution midranks 的多重集；因此保留 attribution ties，与 LIG 使用相同处理。不同步数使用相同位置置换序列。同一置换可以重复，属于有放回 Monte Carlo；短文本不要求 10,000 个不同排列。

随机相关性用同一平均秩相关公式计算。随机 SD 用 ddof=1；2.5%/97.5% 分位用 numpy quantile(method='linear')。比例 random>=LIG 采用 1e-12 的浮点相等容差，计算 count(random_score >= LIG-1e-12)/10000；它是经验尾部比例，**不命名为严格检验 p 值**，有限模拟出现 0 不代表真实概率为零。输出每条完整模拟分布 random_scores.npz，键 cohort_index_steps。

## 汇总及预设解释

Tweet 是分析单位。每个 cohort/步数单独给 LIG mean/median、每条随机均值的 mean/median、每条随机中位数的 mean/median、LIG 减每条随机均值、LIG>每条随机均值的比例。random Spearman 总体 mean 指等权平均逐 Tweet 随机均值；总体 median 主报告逐 Tweet 随机中位数的中位数，不混淆其与逐 Tweet 均值的中位数。原始随机抽样分布只作参考，绝不把 10,000 次视为 10,000 条独立 Tweet。

各类别对上述统计原样分组，包括 uncertain。真实 binary non-irony 单列，不因为没有三类标签就把它们误记为 uncertain。无效、少于两单位、常数向量、NaN 等记录原因，不填 0，不改变单位集合救活失败样本。未按 completeness 门槛排除；携带原 absolute/relative delta 供解释，不新改质量门槛。

本轮只给描述统计，不做总体显著性检验或类别差异假设检验，因此无多重检验结论。随机中央 95% 范围不是 LIG 的置信区间。若后续预注册统计检验，须以 Tweet 为单位、定义配对假设、类别检验族与多重比较处理，不能用置换次数替代样本量。

## 复现和保护

先运行 `.venv/bin/python -B random_attribution_baseline.py --audit-only`，再运行默认命令。脚本拒绝存在的输出目录。依赖现有 NumPy、SciPy、Matplotlib，不安装依赖。输入哈希、软件版本、种子、参数、排除原因写入 summary.json。历史文件全量 SHA-256 前后核对；不会重跑任何 XAI 实验。
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    samples, audited = audit()
    if args.audit_only:
        print(json.dumps(audited, ensure_ascii=False, indent=2))
        return
    require(not OUT.exists(), 'Output directory already exists; refusing overwrite')
    # Protect all project files except dependency/cache internals and Git metadata.
    skip = {'.git', '.venv', 'venv', 'node_modules', '__pycache__', '.pytest_cache', '.cache'}
    protected = {}
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in files:
            p = Path(folder) / name
            protected[str(p.relative_to(ROOT))] = sha(p)
    OUT.mkdir()
    (OUT / 'frozen_labels.csv').write_bytes(LABEL_PATH.read_bytes())
    (OUT / 'experiment_design.md').write_text(DESIGN, encoding='utf-8')
    rows, draws = [], {}
    for s in samples:
        lig, random_scores, error = ranking_comparison(s['a'], s['effects'], s['test_index'])
        require(error is None, f'Unexpected invalid metric: {error}')
        require(abs(lig - s['saved_spearman']) <= 1e-12, 'Spearman implementation changed')
        key = f"{s['cohort']}_{s['test_index']}_{s['n_steps']}"
        draws[key] = random_scores
        mean = float(random_scores.mean())
        rows.append({
            'cohort': s['cohort'], 'test_index': s['test_index'], 'n_steps': s['n_steps'],
            'true_binary_label': s['true_binary_label'], 'frozen_category': s['category'],
            'status': 'valid', 'invalid_reason': '', 'number_valid_linguistic_units': s['unit_count'],
            'lig_spearman': lig, 'random_mean': mean, 'random_std': float(random_scores.std(ddof=1)),
            'random_median': float(np.median(random_scores)),
            'random_p025': float(np.quantile(random_scores, .025, method='linear')),
            'random_p975': float(np.quantile(random_scores, .975, method='linear')),
            'proportion_random_ge_lig': float(np.mean(random_scores >= lig - COMPARISON_TOLERANCE)),
            'lig_minus_random_mean': lig - mean,
            'seed': SEED, 'seed_derivation': f'SeedSequence([{SEED},{s["test_index"]}])',
            'number_random_permutations': PERMUTATIONS,
            'attribution_tied_units': len(s['a']) - len(set(s['a'])),
            'masking_tied_units': len(s['effects']) - len(set(s['effects'])),
            'boundary_approximation': s['boundary_approximation'],
            'absolute_delta': s['run']['absolute_delta'], 'relative_delta': s['run']['relative_delta'],
            'masking_vector_sha256': s['masking_vector_sha256'],
            'attribution_vector_sha256': vector_hash(s['a']), 'source_file': s['source_file'],
            'distribution_key': key})
    for item in audited['invalid_cases']:
        for step in [200, 400]:
            r = dict.fromkeys(rows[0], '')
            r.update(cohort=item['cohort'], test_index=item['test_index'], n_steps=step,
                     status='invalid', invalid_reason=item['reason'], seed=SEED, number_random_permutations=0)
            rows.append(r)
    with (OUT / 'per_tweet_results.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(OUT / 'random_scores.npz', **draws)
    summaries = {}
    for cohort in SOURCES:
        summaries[cohort] = {}
        for step in [200, 400]:
            group = [r for r in rows if r['cohort'] == cohort and r['n_steps'] == step]
            summaries[cohort][str(step)] = {
                'all': summarize(group),
                'binary_irony_only': summarize([r for r in group if r['true_binary_label'] == 1]),
                'by_category': {category: summarize([r for r in group if r['frozen_category'] == category])
                                for category in ['polarity_contrast', 'situational_irony', 'other_verbal_irony', 'uncertain', 'binary_non_irony']},
                'invalid_tweet_count': sum(r['status'] != 'valid' for r in group)}
    plot_results(rows, OUT / 'lig_vs_random.png')
    main200 = summaries['random50']['200']['all']
    main400 = summaries['random50']['400']['all']
    positive_both = all(s['paired_lig_minus_random_mean']['mean'] > 0 for s in [main200, main400])
    conclusion = ('在这批已有随机样本及同一 masking-based 评价下，LIG 排序在两个步数下平均优于随机排序，'
                  '但不是每条都优于随机，也不能仅此宣称统计显著。' if positive_both else
                  '这批样本在两个步数下未一致显示 LIG 的平均优势；应分别阅读两组配对差值，不能宣称普遍优于随机。')
    lines = []
    for step in [200, 400]:
        group = summaries['random50'][str(step)]
        for category, stats in [('全部', group['all']), ('真实 irony 子集', group['binary_irony_only']), *group['by_category'].items()]:
            if stats['valid_tweet_count']:
                lines.append(f"| {step} | {category} | {stats['valid_tweet_count']} | {stats['lig_spearman']['mean']:.4f} | {stats['lig_spearman']['median']:.4f} | {stats['random_per_tweet_mean']['mean']:.4f} | {stats['lig_greater_than_random_mean_proportion']:.1%} |")
    report = f'''# Random Attribution Ranking Baseline 实验报告

## 能否复用及已冻结的内容

人工修订后的 311 条标签已按 current_label 冻结，原字节复制为 frozen_labels.csv 并记录哈希。指南 v0.3 和单位规则 v0.1 未改。源文件检查、全部可用索引和未纳入文件原因详见 summary.json 的 audit；完整设计见 experiment_design.md。

random50_lig_stability.csv 的 50 条保存完整 signed linguistic-unit attribution（200/400）、masking_logit_differences、units、token_mapping 和 runs。所有向量长度、单位原文和字符跨度、单个 <mask> 替换、原 logit 减 masking logit 的符号、归因聚合、原始 Spearman、端点日志均核对通过。

word_faithfulness_stability.csv 的 10 条中 9 条完整；495 为 invalid_word_mapping，缺少可用聚合及 masking 向量，两个步数均留失败行，无伪造相关系数。该异常组只作补充描述，不混入随机 50 条。边界近似样本为 138（随机组）和 146（异常组），继续沿用已有近似，没有修正规则。

旧 boundary_sensitivity.csv 虽能恢复逐单位向量，但属于修复前的 20 步队列，未混入当前主比较。独立 endpoint 文件可关联 145/146；其中 146 与异常队列重复，未另计。QC token-only 文件自身缺少逐单位 masking，不自行补造。完整 311 条尚无 LIG+masking 联表，本轮不重跑。

## 主随机样本结果

| 步数 | 组别 | Tweet 数 | LIG 均值 | LIG 中位数 | Random 均值 | LIG 高于逐条 Random 均值比例 |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Random 均值是逐 Tweet 随机均值的等权平均。Random 中位数采用逐 Tweet 随机中位数再取中位数，200 步为 {main200['random_per_tweet_median']['median']:.4f}，400 步为 {main400['random_per_tweet_median']['median']:.4f}。逐 Tweet 的标准差、中央 95% 随机范围、random>=LIG 比例和配对差值均在 per_tweet_results.csv，完整随机相关分布保存在 random_scores.npz。

200 步的配对差值 LIG−随机均值平均为 {main200['paired_lig_minus_random_mean']['mean']:.4f}，400 步为 {main400['paired_lig_minus_random_mean']['mean']:.4f}。**{conclusion}** 200/400 步单独展示，不以哪一步的 Faithfulness 较高选择积分设置。

## 如何解释和不能声称什么

- 这是 random ranking baseline，不是 random masking experiment。每条两种排序严格共用 Tweet、单位集合、一次已存 masking 向量和平均秩规则；新增模型查询为 0。随机置换保留 LIG 并列秩，不额外获取模型信息。
- 10,000 次是同一 Tweet 下的 Monte Carlo 参考分布，不是 10,000 条独立实验样本。相同比较是配对的；本轮没有做显著性或多重类别假设检验。经验尾部比例不称为严格 p 值。
- 图的蓝色区域是每条随机排列的中央 95% 范围，不是 LIG 的置信区间。总体统计分母是 Tweet，200/400 的重复计算不增加样本量。
- 随机 50 条来自原剩余 764 条总体，含 26 条 non-irony 和 24 条 irony。类型分组最小只有 3 条，uncertain 保留，不能从该表强推 311 条全部 irony 的总体或可靠类别差异。异常组是定向选择，尤其不能当随机总体证据。
- 这是对模型在当前 linguistic-unit 单位遮蔽下的相对依赖排序评价，不是解释语义正确性、人类认知真值或真实因果机制证明。部分单位是标点、引用或 hashtag，不能统称 single-word。
- 已有 LIG 的数值残差与跨边界近似仍存在；没有按新阈值排除样本、修正 baseline 或扩大计算。absolute/relative delta 逐条保留供复核，正面平均结果不等于所有样本数值质量合格。
- 冻结标签含先前 pilot/人工讨论暴露；不是新的独立标注确认集，不把本次修订后类别当官方真值。没有查看结果后调整标签或规则。

## 本轮交付与保护

新增 random_attribution_baseline.py（不导入 Torch/Transformers/Captum 或任何实验 runner）和针对并列排名、常数向量、复现及随机置换的最小测试。所有旧文件前后 SHA-256 核对；源标签原封不动，另建冻结快照。未训练、未加载模型、未重新 tokenize、未运行 LIG 或 masking、未开展全量实验。输出拒绝覆盖，软件版本与种子写入 summary.json。
'''
    (OUT / 'report_zh.md').write_text(report, encoding='utf-8')
    require(all(sha(ROOT / name) == h for name, h in protected.items()), 'An existing file changed')
    import scipy
    import matplotlib
    summary = {
        'recorded_at_local': datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
        'experiment': 'random attribution-rank permutation, NOT random masking',
        'seed': SEED, 'permutations_per_tweet': PERMUTATIONS,
        'rng': 'numpy.default_rng(SeedSequence([seed, test_index])); same positional permutations at both steps',
        'ties': 'average ranks for both; permute observed attribution rank multiset',
        'tail_comparison_tolerance': COMPARISON_TOLERANCE, 'random_sd_ddof': 1,
        'quantiles': 'numpy linear', 'significance_tests': 'None; descriptive paired comparison only',
        'new_model_queries': 0, 'new_lig_runs': 0, 'new_masking_runs': 0,
        'frozen_label_column': 'current_label', 'frozen_label_sha256': sha(OUT / 'frozen_labels.csv'),
        'audit': audited, 'statistics': summaries,
        'software_versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__},
        'all_preexisting_files_unchanged': True, 'protected_sha256': protected,
        'csv_row_count': len(rows), 'unique_valid_tweets': audited['complete_unique_tweets'],
        'random_distribution_arrays': len(draws),
        'interpretation': conclusion + ' Not full-311/category confirmation.',
    }
    with (OUT / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
    with (OUT / 'SHA256SUMS.txt').open('x', encoding='utf-8') as f:
        for p in sorted(OUT.iterdir()):
            if p.name != 'SHA256SUMS.txt':
                f.write(f'{sha(p)}  {p.name}\n')
    print(json.dumps({step: summaries['random50'][step]['all'] for step in ['200', '400']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
