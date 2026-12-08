"""Audit frozen 311-row coverage; optionally run EXACTLY three new cases.

No full-dataset inference entry point exists. All output writes are exclusive.
--audit-only: tokenize local data and inspect saved vectors, never load a model.
--run-three: audit, then exactly three lowest-index fresh C cases at 200 steps.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from zoneinfo import ZoneInfo

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='full-coverage-mpl-'))

import numpy as np
from scipy.stats import spearmanr
from random_attribution_baseline import (audit as audit_saved_complete, read_csv,
    sha, vector_hash, ranking_comparison, LABEL_PATH, verify_checksum_file)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/full_dataset_preflight'
STEPS = 200
HISTORY_NAMES = ['boundary_sensitivity', 'lig_convergence', 'lig_endpoint_fix',
                 'lig_quality_control', 'lig_targeted_convergence',
                 'word_faithfulness_stability', 'random50_lig_stability']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def quality_flags(run, stability=None):
    # Historical exploratory screens, used ONLY to request review, not exclude.
    flags = []
    if run['absolute_delta'] > .005:
        flags.append('existing_abs_delta_screen_gt_0.005')
    if run['relative_delta'] > .01:
        flags.append('existing_relative_delta_screen_gt_0.01')
    if abs(run['logit_difference']) < .01:
        flags.append('near_zero_logit_difference')
    if stability is not None and stability < .99:
        flags.append('existing_rank_stability_screen_lt_0.99')
    return flags


def validate_run(run, validation, assignments):
    require(run['status'] == 'success', 'Saved run failed')
    require(run['input_ids'] == [t['token_id'] for t in validation['token_mapping']], 'Saved input IDs differ')
    require(run['n_steps'] == STEPS, 'Mixed integration resolutions')
    require(run['actual_positions_audit_passed'], 'Missing position audit')
    require(max(abs(run['baseline_endpoint_gap']), abs(run['original_logit_change']),
                abs(run['actual_path_start_logit'] - run['baseline_logit']),
                abs(run['actual_path_end_logit'] - run['original_logit'])) <= 1e-6, 'Saved endpoint inconsistency')
    values = run['token_attributions']
    require(len(values) == len(validation['token_mapping']) and all(math.isfinite(v) for v in values), 'Bad saved token vector')
    require(sorted(t for group in assignments for t in group) ==
            [t['token_index'] for t in validation['token_mapping'] if not t['special']],
            'Token assignment not one-to-one')
    require(abs(sum(values) - run['logit_difference'] - run['signed_delta']) < 2e-5, 'Saved delta inconsistent')
    words = [sum(values[t] for t in group) for group in assignments]
    expected = sum(values[t['token_index']] for t in validation['token_mapping'] if not t['special'])
    require(abs(sum(words) - expected) < 1e-10, 'Aggregation lost/duplicated token')
    return words


def audit_coverage():
    from transformers import AutoTokenizer
    from transformers.utils.hub import cached_file
    import validate_word_units as segmentation
    from boundary_sensitivity import prepare_assignment

    complete, earlier_audit = audit_saved_complete()
    labels = read_csv(LABEL_PATH)
    expected_counts = {'polarity_contrast': 157, 'situational_irony': 56, 'other_verbal_irony': 63, 'uncertain': 35}
    require(dict(Counter(r['current_label'] for r in labels)) == expected_counts, 'Frozen category counts differ')
    require(sha(LABEL_PATH) == sha(ROOT / 'outputs/random_attribution_baseline/frozen_labels.csv'), 'Label freeze changed')
    verify_checksum_file(ROOT / 'outputs/random_attribution_baseline')
    metadata = json.loads((ROOT / 'outputs/word_units_validation_summary.json').read_text())
    data, baseline_hash = segmentation.load_verified_rows(Path(metadata['dataset_cache_read_only']))
    require(baseline_hash == metadata['baseline_csv_sha256'], 'Baseline/cache mismatch')
    tokenizer = AutoTokenizer.from_pretrained(segmentation.MODEL, use_fast=True, local_files_only=True)
    require(tokenizer.is_fast, 'Fast tokenizer required')
    require(hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest() == metadata['tokenizer_backend_sha256'], 'Tokenizer revision mismatch')
    revision = Path(cached_file(segmentation.MODEL, 'config.json', local_files_only=True)).parent.name
    qc_summary = json.loads((ROOT / 'outputs/lig_quality_control_summary.json').read_text())
    require(revision == earlier_audit['snapshot_revision'] == qc_summary['snapshot_revision'], 'Model snapshot mismatch')
    provenance = []
    for name in ['lig_quality_control', 'lig_targeted_convergence', 'random50_lig_stability', 'word_faithfulness_stability']:
        summary = json.loads((ROOT / f'outputs/{name}_summary.json').read_text())
        require(summary['model'] == segmentation.MODEL and summary['snapshot_revision'] == revision, f'Model metadata differs: {name}')
        if 'settings' in summary:
            require(summary['settings'] == qc_summary['settings'], f'Settings differ: {name}')
        checks = {}
        for basename in ['lig_core.py', 'validate_word_units.py', 'boundary_sensitivity.py']:
            recorded = {v for p, v in summary['protected_sha256'].items() if Path(p).name == basename}
            require(recorded == {sha(ROOT / basename)}, f'Historical implementation hash differs: {name}/{basename}')
            checks[basename] = next(iter(recorded))
        provenance.append({'source': name, 'snapshot_revision': revision, 'implementation_hashes_checked': checks})
    histories = {name: read_csv(ROOT / f'outputs/{name}.csv') for name in HISTORY_NAMES}
    history_by_id = {}
    for name, rows in histories.items():
        for row in rows:
            i = int(row['test_index'])
            if row.get('text'):
                require(row['text'] == data[i]['text'], f'History text mismatch {name}/{i}')
            history_by_id.setdefault(i, []).append((name, row))
    complete200 = {s['test_index']: s for s in complete if s['n_steps'] == STEPS}
    qc = {int(r['test_index']): r for r in histories['lig_quality_control']}
    masks = {int(r['test_index']): r for r in histories['boundary_sensitivity']}
    coverage, mappings, evidence = [], {}, []
    for label in labels:
        i, text = int(label['tweet_eval_index']), label['tweet_text']
        require(text == data[i]['text'] and int(data[i]['true_label']) == 1, f'Label alignment mismatch {i}')
        v = segmentation.validate(text, tokenizer)
        assignments, approx, warnings, errors = prepare_assignment(v)
        mappings[i] = (v, assignments, approx, warnings, errors)
        sources = history_by_id.get(i, [])
        run, words, effects, source, mask_source, stable = None, None, None, '', '', None
        complete_saved = complete200.get(i)
        if complete_saved:
            run = complete_saved['run']; words = validate_run(run, v, assignments)
            require(np.allclose(words, complete_saved['a'], rtol=0, atol=1e-12), f'Fresh mapping changed {i}')
            old_units = complete_saved['units']
            require([(u['start'],u['end'],u['text'],u['assigned_token_indices']) for u in old_units] ==
                    [(u['start'],u['end'],u['text'],a) for u,a in zip(v['units'],assignments)], f'Span/assignment mismatch {i}')
            effects = complete_saved['effects']; source = complete_saved['source_file']; mask_source = source
            original_row = next(row for name,row in sources if 'outputs/' + name + '.csv' == source)
            if original_row.get('word_rank_spearman_200_400'):
                stable = float(original_row['word_rank_spearman_200_400'])
        if i in qc and not errors:
            qc_run = next(r for r in json.loads(qc[i]['runs']) if r['n_steps'] == STEPS)
            qc_words = validate_run(qc_run, v, assignments)
            if run is not None:
                require(np.allclose(run['token_attributions'], qc_run['token_attributions'], rtol=0, atol=1e-12), f'Conflicting same-step vectors {i}')
            else:
                run, words, source = qc_run, qc_words, 'outputs/lig_quality_control.csv'
                stable = float(qc[i]['token_rank_spearman_100_200'])
            # 145 has a corrected production run and an independently checked
            # endpoint diagnostic proving original logits/masks unchanged.
            if effects is None and i in [145,146] and i in masks:
                old = masks[i]; units = json.loads(old['units'])
                require([(u['start'],u['end'],u['text'],u['assigned_token_indices']) for u in units] ==
                        [(u['start'],u['end'],u['text'],a) for u,a in zip(v['units'],assignments)], f'Legacy mask alignment changed {i}')
                require(abs(float(old['original_class1_logit']) - run['original_logit']) <= 1e-6, f'Legacy original logit mismatch {i}')
                for u in units:
                    require(u['masked_text'] == text[:u['start']]+'<mask>'+text[u['end']:], f'Legacy mask text mismatch {i}')
                    require(abs(run['original_logit']-u['perturbed_class1_logit']-u['logit_difference']) < 1e-6, f'Legacy sign mismatch {i}')
                effects = [u['logit_difference'] for u in units]; mask_source = 'outputs/boundary_sensitivity.csv (145/146 endpoint-validated join)'
        flags = quality_flags(run, stable) if run else []
        complete_compatible = bool(run is not None and effects is not None and not errors)
        if errors:
            group, reason = 'D', 'Frozen v0.1 mapping invalid; do not force token assignment or run masking.'
        elif complete_compatible:
            group = 'B' if flags else 'A'
            reason = 'Configuration and complete vectors verified; historical numerical screens require review.' if flags else 'Complete compatible 200-step vectors, spans, endpoints and saved numerical screens verified.'
        elif sources:
            group, reason = 'B', ('Compatible 200-step token vector recoverable; masking/Spearman missing.' if run else
                                       'Only legacy pre-position-fix / other-resolution records; no compatible complete 200-step result.')
        else:
            group, reason = 'C', 'No previous LIG or masking computation in any saved experiment; mapping preflight valid.'
        steps = set()
        for name, old in sources:
            if old.get('n_steps'):
                steps.add(int(old['n_steps']))
            if old.get('runs'):
                steps.update(r['n_steps'] for r in json.loads(old['runs']))
            if name == 'boundary_sensitivity': steps.add(20)
            if name == 'word_faithfulness_stability': steps.update([100,200,400,800])
        record = {
            'test_index': i, 'tweet_text': text, 'current_label': label['current_label'],
            'historical_coverage_class': group, 'reason': reason,
            'historical_files': sorted({f'outputs/{name}.csv' for name,_ in sources}),
            'historical_integration_steps': sorted(steps), 'formal_n_steps': STEPS,
            'mapping_valid': not bool(errors), 'mapping_errors': errors,
            'boundary_approximation': bool(approx), 'unit_count': len(v['units']), 'token_count': v['token_count'],
            'has_any_historical_token_attribution': bool(sources),
            'compatible_200_token_vector': run is not None,
            'compatible_unit_attribution_recoverable': words is not None,
            'compatible_masking_vector': effects is not None,
            'complete_configuration_compatible': complete_compatible,
            'lig_source': source, 'mask_source': mask_source,
            'spearman_200': float(spearmanr(words,effects).statistic) if complete_compatible else None,
            'signed_delta_200': run['signed_delta'] if run else None,
            'absolute_delta_200': run['absolute_delta'] if run else None,
            'relative_delta_200': run['relative_delta'] if run else None,
            'historical_rank_stability': stable, 'numerical_review_flags': flags,
            'needs_new_lig_to_complete': bool(not errors and run is None),
            'needs_new_masking_to_complete': bool(not errors and effects is None),
            'legacy_mask_reuse_candidate_not_yet_verified': bool(i in masks and effects is None),
            'guideline_version': 'v0.3', 'segmentation_version': 'v0.1',
            'new_pilot_status': 'not_selected', 'coverage_after_pilot': group,
        }
        coverage.append(record)
        evidence.append({'test_index': i, 'validation': v, 'assigned_token_indices': assignments,
                         'boundary_tokens': approx, 'warnings': warnings, 'mapping_errors': errors})
    selected = [r['test_index'] for r in coverage if r['historical_coverage_class'] == 'C'][:3]
    require(len(selected) == 3 and not set(selected)&set(history_by_id), 'Pilot is not strictly fresh')
    return coverage, mappings, evidence, selected, data, tokenizer, {
        'settings': qc_summary['settings'], 'snapshot_revision': revision,
        'frozen_label_sha256': sha(LABEL_PATH), 'label_counts': expected_counts,
        'source_integrity_checks': provenance, 'earlier_full_vector_audit': earlier_audit,
        'historical_non_irony_mapping_invalid': [495],
        'source_versions': json.loads((ROOT/'outputs/lig_convergence_summary.json').read_text())['configuration']['versions'],
        'selection': 'Ascending test index, first three historical C cases; no score, category or prediction-based selection.',
    }


def run_three(selected, data, tokenizer, mappings, metadata):
    import torch
    import captum
    import transformers
    from transformers import AutoModelForSequenceClassification
    from lig_core import LIGExplainer, MODEL_NAME

    torch.set_num_threads(2)
    torch.manual_seed(0)
    load_start = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, revision=metadata['snapshot_revision'], local_files_only=True)
    expected_config = json.loads((ROOT/'outputs/boundary_sensitivity_summary.json').read_text())['model_config_sha256']
    require(hashlib.sha256(model.config.to_json_string().encode()).hexdigest() == expected_config, 'Model configuration hash changed')
    model.eval()
    explainer = LIGExplainer(model,tokenizer)
    load_seconds = time.perf_counter() - load_start
    parameters = [p._version for p in model.parameters()]
    versions = {'torch':torch.__version__, 'captum':captum.__version__, 'transformers':transformers.__version__}
    for key, value in versions.items():
        require(value == metadata['source_versions'][key], f'Library version differs: {key}: {value} vs {metadata["source_versions"][key]}')
    results = []
    for index in selected:
        started = time.perf_counter()
        text = data[index]['text']
        v, assignments, approx, warnings, errors = mappings[index]
        row = {'test_index':index, 'text':text, 'n_steps':STEPS, 'status':'failed', 'error':None,
               'mapping_valid':not bool(errors), 'boundary_approximation':bool(approx), 'unit_count':len(v['units']),
               'run':None, 'word_attributions':None, 'masking_logit_differences':None,
               'spearman':None, 'random_compatibility':None, 'masking_seconds':None, 'elapsed_seconds':None,
               'units':[], 'token_mapping':v['token_mapping'], 'warnings':warnings, 'boundary_tokens':approx}
        try:
            require(not errors, f'Invalid mapping: {errors}')
            prep_start = time.perf_counter()
            prepared = explainer.prepare(text)
            preparation_seconds = time.perf_counter()-prep_start
            run = {'status':'success', **prepared.attribute(STEPS)}
            words = validate_run(run,v,assignments)
            units = []
            mask_start = time.perf_counter()
            with torch.no_grad():
                for unit, assigned in zip(v['units'],assignments):
                    perturbed = text[:unit['start']]+'<mask>'+text[unit['end']:]
                    inputs = tokenizer(perturbed,return_tensors='pt',truncation=False)
                    require((inputs['input_ids']==tokenizer.mask_token_id).sum().item()==1, 'Expected exactly one mask')
                    value = model(**inputs).logits[0,1].item()
                    require(math.isfinite(value),'Nonfinite masked logit')
                    units.append({**unit,'assigned_token_indices':assigned,'masked_text':perturbed,
                                  'perturbed_class1_logit':value,'logit_difference':run['original_logit']-value})
            masking_seconds = time.perf_counter()-mask_start
            effects = [u['logit_difference'] for u in units]
            lig, scores, error = ranking_comparison(words,effects,index)
            require(error is None, f'Spearman undefined: {error}')
            require(abs(lig-float(spearmanr(words,effects).statistic))<1e-12,'Random baseline Spearman differs')
            row.update(status='success',run=run,word_attributions=words,masking_logit_differences=effects,
                       masking_vector_sha256=vector_hash(effects),spearman=lig,
                       random_compatibility={'seed':20261101,'permutations':10000,'random_mean':float(scores.mean()),
                                             'random_std':float(scores.std(ddof=1)),
                                             'proportion_random_ge_lig':float(np.mean(scores>=lig-1e-12)),
                                             'identical_units_and_masking_vector':True},
                       units=units,masking_seconds=masking_seconds,preparation_seconds=preparation_seconds,
                       numerical_review_flags=quality_flags(run))
        except Exception as exc:
            row['error'] = {'type':type(exc).__name__,'message':str(exc)}
        row['elapsed_seconds'] = time.perf_counter()-started
        results.append(row)
        print(json.dumps({k:row.get(k) for k in ['test_index','status','spearman','error','numerical_review_flags']},ensure_ascii=False),flush=True)
        if row['status']!='success':
            # Do not replace failed cases or escalate steps.
            print('Failure recorded; no replacement or retry.',flush=True)
    require([p._version for p in model.parameters()]==parameters,'Model parameters mutated')
    return results, {'model_load_seconds':load_seconds,'versions':versions,'model_parameters_unchanged':True,
                     'lig_runs':sum(r['run'] is not None for r in results),
                     'masking_forward_count':sum(len(r['units']) for r in results),
                     'selected_indices':selected}


def count_groups(rows, column='historical_coverage_class'):
    return {k:sum(r[column]==k for r in rows) for k in 'ABCD'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit-only',action='store_true')
    mode.add_argument('--run-three',action='store_true')
    args=parser.parse_args()
    coverage,mappings,evidence,selected,data,tokenizer,metadata=audit_coverage()
    if args.audit_only:
        print(json.dumps({'historical_coverage':count_groups(coverage),'selected':selected,
                          'mapping_invalid':[r['test_index'] for r in coverage if not r['mapping_valid']],
                          'complete_compatible':sum(r['complete_configuration_compatible'] for r in coverage),
                          'needs_new_lig':sum(r['needs_new_lig_to_complete'] for r in coverage),
                          'needs_new_masking':sum(r['needs_new_masking_to_complete'] for r in coverage)},ensure_ascii=False,indent=2))
        return
    require(not OUT.exists(),'Output exists; refusing overwrite')
    skip={'.git','.venv','venv','node_modules','__pycache__','.pytest_cache','.cache'}
    protected={}
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in skip]
        for name in files:
            p=Path(folder)/name;protected[str(p.relative_to(ROOT))]=sha(p)
    OUT.mkdir()
    write_json(OUT/'pilot_selection.json',{'indices':selected,'selection':metadata['selection'],
               'fixed_before_model_load':True,'n_steps':STEPS,'max_new_samples':3})
    write_json(OUT/'mapping_preflight_311.json',evidence)
    results,timing=run_three(selected,data,tokenizer,mappings,metadata)
    for row in coverage:
        result=next((r for r in results if r['test_index']==row['test_index']),None)
        if result:
            row['new_pilot_status']=result['status']
            row['coverage_after_pilot']=('B' if result.get('numerical_review_flags') else 'A') if result['status']=='success' else 'D'
    write_csv(OUT/'full_dataset_coverage.csv',coverage)
    write_json(OUT/'pilot_three_results.json',{'metadata':metadata,'execution':timing,'results':results})
    compact=[]
    for r in results:
        run=r['run'] or {}
        compact.append({**{k:r.get(k) for k in ['test_index','n_steps','status','mapping_valid','boundary_approximation','unit_count','spearman','error','numerical_review_flags','masking_seconds','elapsed_seconds','random_compatibility']},
                        **{k:run.get(k) for k in ['original_logit','baseline_logit','actual_path_start_logit','actual_path_end_logit','baseline_endpoint_gap','original_logit_change','logit_difference','signed_delta','absolute_delta','relative_delta','all_token_attribution_sum','elapsed_seconds'] if k!='elapsed_seconds'},
                        'lig_seconds':run.get('elapsed_seconds')})
    write_csv(OUT/'pilot_three_results.csv',compact)
    # Explicit estimates, not a scheduled or authorized full run.
    successful_indices={r['test_index'] for r in results if r['status']=='success'}
    pending_lig=[r for r in coverage if r['needs_new_lig_to_complete'] and r['test_index'] not in successful_indices]
    pending_masks=[r for r in coverage if r['needs_new_masking_to_complete'] and r['test_index'] not in successful_indices]
    historical_random=read_csv(ROOT/'outputs/random50_lig_stability.csv')
    unit_lig=[float(r['lig_seconds_200']) for r in historical_random]
    unit_mask=[float(r['masking_seconds'])/int(r['unit_count']) for r in historical_random if r['masking_source']=='one_new_vector_shared_by_both_steps']
    lig_mean=statistics.mean(unit_lig);mask_mean=statistics.mean(unit_mask)
    fresh_success=[r for r in results if r['status']=='success']
    units_pending=sum(r['unit_count'] for r in pending_masks)
    seconds=len(pending_lig)*lig_mean+units_pending*mask_mean
    summary={'recorded_at_local':datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
             'metadata':metadata,'formal_comparison_steps':STEPS,
             'steps_policy':'200 follows prior primary comparison; no 400/800 substitution selected by Faithfulness; global quality/default-step policy awaits human review.',
             'historical_coverage_counts':count_groups(coverage),'coverage_after_three_counts':count_groups(coverage,'coverage_after_pilot'),
             'configuration_compatible_complete_200_count':sum(r['complete_configuration_compatible'] for r in coverage),
             'A_direct_reuse_indices':[r['test_index'] for r in coverage if r['historical_coverage_class']=='A'],
             'B_quality_review_complete_indices':[r['test_index'] for r in coverage if r['historical_coverage_class']=='B' and r['complete_configuration_compatible']],
             'B_partial_corrected_token_indices':[r['test_index'] for r in coverage if r['historical_coverage_class']=='B' and r['compatible_200_token_vector'] and not r['complete_configuration_compatible']],
             'B_legacy_incompatible_indices':[r['test_index'] for r in coverage if r['historical_coverage_class']=='B' and not r['compatible_200_token_vector']],
             'D_mapping_invalid_indices':[r['test_index'] for r in coverage if not r['mapping_valid']],
             'quality_policy':'B marks review using PREEXISTING exploratory abs=.005, relative=.01, rank=.99 screens; not a new exclusion rule or automatic rerun decision. Allowed boundary approximations alone do not invalidate a case.',
             'new_lig_required_before_pilot':sum(r['needs_new_lig_to_complete'] for r in coverage),
             'new_masking_required_before_pilot':sum(r['needs_new_masking_to_complete'] for r in coverage),
             'pilot':timing,'pilot_success_count':len(fresh_success),
             'post_pilot_remaining_estimate':{'minimum_new_200_step_lig_cases':len(pending_lig),'new_masking_cases':len(pending_masks),
                 'new_single_unit_masking_forwards':units_pending,'historical_mean_lig_seconds_200':lig_mean,
                 'historical_mean_seconds_per_mask_forward':mask_mean,'estimated_cpu_seconds':seconds,
                 'rough_planning_minutes_range':[seconds/60*.5,seconds/60*3],
                 'pilot_mean_lig_seconds':statistics.mean(r['run']['elapsed_seconds'] for r in fresh_success) if fresh_success else None,
                 'pilot_mean_mask_seconds_per_unit':sum(r['masking_seconds'] for r in fresh_success)/sum(r['unit_count'] for r in fresh_success) if fresh_success else None,
                 'limitations':'Same CPU/two threads; timing depends strongly on token length. Excludes model loading, file output, per-case endpoint preparation, failures, potential B quality reruns, higher-step sensitivity and review. Range is a heuristic, not a confidence interval. No full run initiated.'},
             'historical_files_unchanged':all(sha(ROOT/p)==h for p,h in protected.items()),'protected_sha256':protected}
    require(summary['historical_files_unchanged'],'A protected file changed')
    write_json(OUT/'full_dataset_coverage_summary.json',summary)
    counts=summary['historical_coverage_counts'];after=summary['coverage_after_three_counts']
    table='\n'.join(f"| {r['test_index']} | {r['status']} | {r['unit_count']} | {r['absolute_delta']} | {r['relative_delta']} | {r['spearman']} |" for r in compact)
    plan=f'''# Full-dataset Faithfulness：覆盖审计与三条流程验证

## 冻结输入及本轮边界

唯一分类字段是人工修订文件 current_label，311 条：Polarity 157、Situational 56、Other 63、Uncertain 35。源文件与上一轮 frozen_labels.csv 的 SHA-256 相同，未改动。指南 v0.3、单位划分 v0.1 以及既有 quoted-unit 跨边界归因规则均未修改。

本轮只审计、对全部 311 条做本地 fast-tokenizer 映射预检，并对严格无历史 LIG/masking 的 3 条做完整验证。不是 311 条推理。新脚本只有 --audit-only 与 --run-three，未提供全量运行开关。

## 固定配置与历史证据

模型 cardiffnlp/twitter-roberta-base-irony，快照 {metadata['snapshot_revision']}，CPU float32、eval；class-1 raw logit；word_embeddings attribution layer；[BOS,PAD,...,PAD,EOS] token 构成的 PAD embedding reference（不是全零向量）；baseline 与输入共用原 attention mask 和固定原句 position IDs；Gauss–Legendre、multiply_by_inputs=True、attribute_to_layer_input=False、return_convergence_delta=True、internal_batch_size=None。embedding dimensions 有符号相加，再按 v0.1 assignment 相加，排除 special tokens，保留原单位集合。masking 按原字符跨度替换一个 <mask> 并重新 tokenize，不改其他字符。Spearman 对 signed 数值取平均并列秩。

本轮明确采用既有 200 步主版本，100/400/800 只保留历史，不按更高 Faithfulness 挑选或混合步数。200 步不是普遍已收敛的保证；全量默认步数及少数残差病例的处理仍须人工审核。

兼容性检查不是只按索引：核对源 text/二分类与只读 Arrow、冻结标签、模型快照及设置、历史记录中的 lig_core.py/segmentation/assignment 源码 SHA、当前 fast-tokenizer backend SHA、重新生成的单位跨度和 token IDs、归因向量长度与 signed aggregation、mask 文本与效应符号、端点日志、原 logit、保存 Spearman。历史版本与本机框架版本另记录，三条运行前检查 Torch/Captum/Transformers 版本一致。

## 覆盖表定义与历史数量

| 类别 | 数量 | 含义 |
|---|---:|---|
| A | {counts['A']} | 完整兼容 200 步结果，未触发本次所读既有数值筛查项，可直接复用 |
| B | {counts['B']} | 历史质量需复核，或仅有部分/旧配置结果；不等于全部必须重跑 |
| C | {counts['C']} | 没有历史 LIG/masking，当前映射有效，需要新增完整计算 |
| D | {counts['D']} | 冻结规则下当前映射无效，不强制修复或填充相关系数 |

历史共有 **{summary['configuration_compatible_complete_200_count']} 条配置完整兼容**，其中 {len(summary['B_quality_review_complete_indices'])} 条因既有数值筛查进入 B；这些向量并未被判定为不存在或更换方法，不自动剔除或重算。B 中另有仅缺 masking 的已修复 token 结果 {summary['B_partial_corrected_token_indices']}，以及旧配置记录 {summary['B_legacy_incompatible_indices']}。

覆盖表的 historical_coverage_class 始终表示本轮新计算前状态。new_pilot_status / coverage_after_pilot 另记三条后的状态，不把新结果伪装成历史可复用数据。三条之后分类计数：{json.dumps(after,ensure_ascii=False)}。

## 历史设置差异与可复用边界

- random50：50 条中 24 条属于本次 311，保存完整 token/unit/masking、delta、mapping 和 200/400。word_faithfulness_stability 的异常组只有 146、410 属于本次 irony；其 token runs 关联 targeted 文件。两组的 200 步向量与当前正式源代码匹配，不把两个步数重复计样本。
- QC20：本次 irony 中另有 145、392、699。145 的 QC200 与 endpoint 修复诊断、原 boundary mask 可精确关联，端点和原 logit一致；392、699 保存了可复用 token200，但没有现成 masking，单位归因可由当前合法 assignment 直接恢复，无需重跑其已有 LIG。
- boundary_sensitivity：旧 20 步没有固定 position IDs，baseline endpoint 与 Captum delta 语义不一致，不能整行混入修复版200。除 145/146 的端点验证关联外，其他旧 mask 暂只作为候选：旧 summary 没有可靠记录模型 revision，不能仅凭模型名字断言可直接复用。计划保守预算重新计算；若未来能补证配置和原 logit一致，可另审计复用，不能本轮默认为兼容。
- lig_convergence：修复前20/50/100/200，delta端点不一致，不当作正式质量结果。lig_endpoint_fix：固定位置后与原归因相同，但仍按对应步数核对；145/146不重复计数。
- random_attribution_baseline：只重排已有 ranks，没有新增 attribution/masking；它验证 random ranking 接口兼容，不增加 coverage。图与 NPZ 都不是新的模型测量。
- baseline_results 是预测结果，原 baseline 使用128-token截断；正式解释/原字符mask沿用无截断流程。所有311的 would_truncate_at_baseline_128 已在 mapping_preflight_311.json 单独记录，不能把标签、预测和解释文本默认为同一截断条件。新三条另测原 logit，未重跑 baseline。

## 无效映射

当前 D 索引：{summary['D_mapping_invalid_indices']}。119 出现 invalid_or_empty_offset，导致 non-special token 无法一对一归属；原文与 tokenizer 输出、字符范围及全部异常在 mapping_preflight_311.json 保留。不改边界、不随意派给邻词，不计算该条 Faithfulness。此前495虽 mapping invalid，但二分类不是irony，不属于311，不计入本次 D。

跨边界近似的311索引：{[r['test_index'] for r in coverage if r['boundary_approximation']]}。采用唯一 quoted unit 接收完整 token attribution 的现有规则，可能让相邻单位空和为0；其合法性与数值质量分开记录，不因归因0删单位，也不把有近似自动归 D。

## 三条新验证

选取索引 {selected}：从历史 C 按原 test index 升序取前三，不按类别、模型预测或Faithfulness筛选，不替换失败样本、不自动提高步数。

| index | 状态 | linguistic units | absolute delta | relative delta | Spearman |
|---|---|---:|---:|---:|---:|
{table}

完整token归因、unit归因、masking向量、文本跨度、原句/参考/实际起终点logit、Captum signed/absolute/relative delta与时间均保存于 pilot_three_results.json。终端和CSV保留实际结果，失败不填0。Random ranking 使用上一轮相同 SeedSequence([20261101,index]) 和10000次置换，逐条共用相同单位与masking，只检查兼容性，不把随机重复计独立样本。

## 后续计算量与时间（本轮不执行）

在**保留可复用token和mask、暂不重跑B质量病例**的最低补齐方案下，三条后还需至少 **{len(pending_lig)} 条200步 LIG**、**{len(pending_masks)} 条 masking 向量**，对应 **{units_pending} 次单单位 masking forward**。D不计算。B中仅缺mask的两条无需新LIG；旧mask未证实兼容者按新mask预算。

根据旧随机50条的实测，200步LIG平均 {lig_mean:.3f} 秒/条，mask约 {mask_mean:.4f} 秒/单位。最低增量主体约 **{seconds/60:.1f} 分钟 CPU**；规划粗略范围 **{seconds/60*.5:.1f}–{seconds/60*3:.1f} 分钟**。这是同一机器两线程的外推，不是保证或统计置信区间；不含模型加载、逐条endpoint准备、写文件、人工复核、失败与可能追加的高步数。三条本轮实测保存在summary供校准，长度分布不同会影响时间。

若人工决定对B质量病例重算或正式改用400步，需要另列同一步数覆盖与预算，不能事后把200/400/800中Faithfulness较高者拼接。剩余单位数由本轮真实分词统计，不依赖猜测每条平均词数。

## 等待人工确认

1. 是否接受“配置可复用”与“数值质量需复核”分开报告，并如何处置B的现存残差；本轮筛查阈值只是历史探索诊断，不自动成为正式排除门槛。
2. 是否继续采用200步主版本，或在单独的收敛方案确认后统一采用另一固定步数；不要按Faithfulness高低选择。
3. D119是否保留为无法计算并报告覆盖率；如要调整方法，必须另版研究定义，不能改写冻结v0.1或历史数据。

本轮停止在审计与三条验证，不启动剩余计算。所有原文件SHA-256前后核对，完整protected清单见summary。新增结果另存目录，不覆盖旧CSV、指南或标签。
'''
    with (OUT/'full_dataset_experiment_plan.md').open('x',encoding='utf-8') as f:f.write(plan)
    with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for p in sorted(OUT.iterdir()):
            if p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.name}\n')
    print(json.dumps({k:summary[k] for k in ['historical_coverage_counts','coverage_after_three_counts','configuration_compatible_complete_200_count','A_direct_reuse_indices','B_quality_review_complete_indices','B_partial_corrected_token_indices','B_legacy_incompatible_indices','D_mapping_invalid_indices','post_pilot_remaining_estimate']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
