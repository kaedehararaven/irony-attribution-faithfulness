"""Freeze plan/245 held-out sample, then Phase1-identical joint-mask forwards.

--prepare never imports model libraries. --run [--resume] only queries joint masks.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from level2_phase3_protocol import ROOT,OUT,LEVEL1,PILOT,PHASE2,LABEL,CATS,EXPECTED,PLAN
from run_level2_phase1_pairs import require,sha,read_csv,write_csv,write_json,verify_level1,base_record,verify_seal


def now():return datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()


def peak_bytes():
    n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform=='darwin' else n*1024


def disk_bytes(path):return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def protected_files():
    result={}
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in {'.git','.venv','venv','node_modules','__pycache__','.cache','.pytest_cache'}]
        for name in files:
            p=Path(folder)/name
            if p.is_file() and name!='.DS_Store' and not p.is_relative_to(OUT):result[str(p.relative_to(ROOT))]=sha(p)
    return result


def prepare():
    require(not OUT.exists(),'Output exists; no overwrite/resampling')
    for folder in [LEVEL1,LABEL.parent,PILOT,PHASE2]:verify_seal(folder)
    pilot=set(json.loads((PILOT/'exclude_from_future_confirmation.json').read_text())['indices'])
    require(len(pilot)==30,'Pilot list changed')
    labels={int(r['tweet_eval_index']):r for r in read_csv(LABEL)}
    table=read_csv(LEVEL1/'analysis_001/full311_faithfulness_800.csv')
    require(len(table)==311 and sum(r['mapping_valid']=='True' for r in table)==310,'Level1 coverage changed')
    chosen=[r for r in table if r['mapping_valid']=='True' and r['current_label'] in CATS and int(r['test_index']) not in pilot]
    chosen.sort(key=lambda r:(CATS.index(r['current_label']),int(r['test_index'])))
    counts=Counter(r['current_label'] for r in chosen)
    require([counts[c] for c in CATS]==EXPECTED,'Counts differ; stop and investigate')
    data=[];samples=[]
    for order,r in enumerate(chosen):
        idx=int(r['test_index']);p=LEVEL1/f'checkpoints/{idx}.json';mp=LEVEL1/f'masking/{idx}.jsonl'
        d=json.loads(p.read_text());singles=[json.loads(x) for x in mp.read_text().splitlines()]
        verify_level1(d,singles)
        require(d['current_label']==labels[idx]['current_label']==r['current_label'] and d['tweet_text']==labels[idx]['tweet_text'],'Frozen label/text mismatch')
        require(d['faithfulness_spearman']==float(r['faithfulness_spearman']),'Level1 F1 table mismatch')
        require('<mask>' not in d['tweet_text'],'Literal mask requires review; no sample replacement')
        n=len(d['units']);require(n>=2,'Insufficient units; review inclusion')
        require(d['strict_residual_pass']==(d['run']['absolute_delta']<=.005 and d['run']['relative_delta']<=.01),'Quality mismatch')
        samples.append({'sample_order':order,'test_index':idx,'current_label':d['current_label'],'unit_count':n,
                        'planned_pair_queries':n*(n-1)//2,'strict_residual_pass':d['strict_residual_pass'],'role':'formal_nonpilot'})
        data.append((idx,{'level1':d,'single_mask_records':singles,'source_sha256':{str(p.relative_to(ROOT)):sha(p),str(mp.relative_to(ROOT)):sha(mp)}}))
    total=sum(s['planned_pair_queries'] for s in samples)
    oldtime=json.loads((PILOT/'sessions/001.json').read_text())['wall_seconds_after_load']
    oldpairs=sum(p.stat().st_size for p in (PILOT/'pairs').glob('*.jsonl'))
    csvperpair=(PHASE2/'all_pair_joint_attributions.csv').stat().st_size/4905
    randompertweet=sum(p.stat().st_size for p in (PHASE2/'random_distributions').glob('*.csv'))/30
    estimate=total*(oldpairs/4905+csvperpair)+len(samples)*randompertweet+30_000_000
    protected=protected_files()
    OUT.mkdir()
    for name in ['inputs','pairs','tweet_checkpoints','sessions','errors','random_distributions','random_checkpoints','figures']:(OUT/name).mkdir()
    write_json(OUT/'analysis_plan.json',dict(PLAN,prepared_at_local=now(),frozen_before_formal_joint_inference=True))
    write_csv(OUT/'formal_sample_indices.csv',samples)
    for idx,d in data:write_json(OUT/f'inputs/{idx}.json',d)
    manifest={'sample':samples,'counts':dict(counts),'excluded_pilot_indices':sorted(pilot),'planned_new_joint_forwards':total,
              'category_queries':{c:sum(s['planned_pair_queries'] for s in samples if s['current_label']==c) for c in CATS},
              'sensitivity_counts':dict(Counter(s['current_label'] for s in samples if s['strict_residual_pass'])),
              'estimated_joint_seconds':total*oldtime/4905,'estimated_output_bytes':int(estimate),'reserved_disk_bytes':500_000_000,
              'disk_free_bytes_at_start':shutil.disk_usage(ROOT).free,'estimation_basis':'Phase1 measured bytes/time per pair; Phase2 saved CSV per pair/random Tweet; 30MB overhead',
              'analysis_plan_sha256':sha(OUT/'analysis_plan.json'),'runner_sha256':sha(Path(__file__)),
              'source_code_sha256':{name:sha(ROOT/name) for name in ['level2_phase3_protocol.py','run_level2_phase1_pairs.py','analyze_level2_phase2_joint_faithfulness.py']},
              'protected_prior_sha256':protected,'before_model_loading':True}
    write_json(OUT/'manifest.json',manifest)
    require(manifest['disk_free_bytes_at_start']>manifest['reserved_disk_bytes'],'Insufficient disk budget')
    print(json.dumps({k:manifest[k] for k in ['counts','planned_new_joint_forwards','category_queries','sensitivity_counts','estimated_joint_seconds','estimated_output_bytes','analysis_plan_sha256']},ensure_ascii=False),flush=True)


def run(resume=False):
    m=json.loads((OUT/'manifest.json').read_text())
    require(m['analysis_plan_sha256']==sha(OUT/'analysis_plan.json') and m['runner_sha256']==sha(Path(__file__)),'Frozen plan/runner modified')
    for p,h in m['source_code_sha256'].items():require(sha(ROOT/p)==h,'Masking/metric implementation changed')
    for p,h in m['protected_prior_sha256'].items():require(sha(ROOT/p)==h,'Prior research changed: '+p)
    if not resume:require(not list((OUT/'pairs').glob('*.jsonl')),'Resume explicitly; do not overwrite')
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    torch.set_num_threads(2);torch.manual_seed(0)
    versions={k:importlib.metadata.version(k) for k in ['torch','captum','transformers','scipy']}
    require(versions==json.loads((LEVEL1/'manifest.json').read_text())['audit']['versions_expected'],'Framework versions changed')
    t=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(PLAN['model'],revision=PLAN['revision'],use_fast=True,local_files_only=True)
    expected=json.loads((ROOT/'outputs/word_units_validation_summary.json').read_text())['tokenizer_backend_sha256']
    require(tokenizer.is_fast and hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()==expected,'Tokenizer changed')
    model=AutoModelForSequenceClassification.from_pretrained(PLAN['model'],revision=PLAN['revision'],local_files_only=True).eval()
    expected=json.loads((ROOT/'outputs/boundary_sensitivity_summary.json').read_text())['model_config_sha256']
    require(hashlib.sha256(model.config.to_json_string().encode()).hexdigest()==expected,'Model config changed')
    require(next(model.parameters()).dtype==torch.float32 and str(next(model.parameters()).device)=='cpu','Device/precision mismatch')
    parameter_versions=[p._version for p in model.parameters()]
    session={'began_at_local':now(),'model_load_seconds':time.perf_counter()-t,'versions':versions,'cpu_threads':torch.get_num_threads(),
             'new_joint_forwards':0,'resumed_pairs':0,'new_original_single_or_LIG_calls':0,'peak_rss_bytes_after_load':peak_bytes()}
    began=time.perf_counter();total=0
    try:
        for sample in m['sample']:
            idx=sample['test_index'];inp=json.loads((OUT/f'inputs/{idx}.json').read_text());d=inp['level1'];singles=inp['single_mask_records']
            for p,h in inp['source_sha256'].items():require(sha(ROOT/p)==h,'Level1 source modified')
            pairs=list(itertools.combinations(range(len(d['units'])),2));path=OUT/f'pairs/{idx}.jsonl'
            previous=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            require(len(previous)<=len(pairs),'Too many saved pairs')
            for k,r in enumerate(previous):
                i,j=pairs[k];b=base_record(d,singles,i,j)
                require(all(r[key]==v for key,v in b.items()) and r['status']=='success' and math.isfinite(r['joint_masked_logit']),'Resume mismatch; no silent repair')
            total+=len(previous);session['resumed_pairs']+=len(previous)
            cp=OUT/f'tweet_checkpoints/{idx}.json'
            if cp.exists():require(json.loads(cp.read_text())['pairs_sha256']==sha(path) and len(previous)==len(pairs),'Checkpoint/pairs mismatch')
            with path.open('a',encoding='utf-8') as f:
                for k in range(len(previous),len(pairs)):
                    i,j=pairs[k];r=base_record(d,singles,i,j);start=time.perf_counter()
                    try:
                        encoded=tokenizer(r['joint_masked_text'],return_tensors='pt',truncation=False)
                        require(int((encoded['input_ids']==tokenizer.mask_token_id).sum())==2,'Exactly2 masks required')
                        with torch.inference_mode():logit=float(model(**encoded).logits[0,1].item())
                        require(math.isfinite(logit),'Nonfinite output')
                        joint=r['original_logit']-logit;interaction=joint-r['delta_i']-r['delta_j']
                        r.update(joint_masked_logit=logit,delta_ij=joint,interaction_signed=interaction,absolute_non_additivity=abs(interaction),
                                 joint_token_count=int(encoded['input_ids'].shape[1]),elapsed_seconds=time.perf_counter()-start,status='success')
                    except Exception as exc:
                        write_json(OUT/f'errors/{idx}_{i}_{j}.json',{'record':r,'error':str(exc),'automatic_retry':False});raise
                    f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
                    session['new_joint_forwards']+=1;total+=1
            if not cp.exists():write_json(cp,{'test_index':idx,'category':d['current_label'],'pairs':len(pairs),'complete':True,'pairs_sha256':sha(path),
                                            'completed_at_local':now(),'peak_rss_bytes':peak_bytes()})
            print(f'DONE Tweet={idx} ({sample["sample_order"]+1}/245) pairs={total}/{m["planned_new_joint_forwards"]} elapsed={time.perf_counter()-began:.1f}s peakRSS={peak_bytes()/1e9:.2f}GB',flush=True)
        require([p._version for p in model.parameters()]==parameter_versions,'Model weights changed')
        require(total==m['planned_new_joint_forwards'],'Incomplete coverage')
        session['complete']=True
    finally:
        session.update(ended_at_local=now(),inference_wall_seconds=time.perf_counter()-began,completed_pairs=total,peak_rss_bytes=peak_bytes(),disk_bytes= disk_bytes(OUT))
        n=len(list((OUT/'sessions').glob('*.json')))+1;write_json(OUT/f'sessions/{n:03d}.json',session)
    changed=[p for p,h in m['protected_prior_sha256'].items() if sha(ROOT/p)!=h]
    require(not changed,'Prior research modified: '+str(changed))
    print(json.dumps(session),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();prepare() if a.prepare else run(a.resume)
