"""Independent hashtag-removal experiment. No writes to historical outputs."""
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
import regex

from analyze_level2_phase2_joint_faithfulness import rho, structured_random
from boundary_sensitivity import prepare_assignment
from random_attribution_baseline import ranking_comparison
from run_full800_faithfulness import verify_run
from validate_word_units import validate

ROOT = Path(__file__).resolve().parent
O = ROOT/'outputs'
OUT = O/'hashtag_removal_sensitivity_2026-12-04'
L1 = O/'full311_faithfulness_800'
L2 = O/'level2_phase3_formal_joint_faithfulness_2026-11-27'
PILOT = O/'level2_phase1_exploratory_pairs_2026-11-26'
TAG = regex.compile(r'(?<![\p{L}\p{M}\p{N}_])#(?:not|irony|sarcasm)(?![\p{L}\p{M}\p{N}_])',regex.I)
URL = regex.compile(r'(?:https?://|www\.)[^\s]+',regex.I)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def readcsv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(path, value):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def transform(text, old_units):
    urls = [(m.start(),m.end()) for m in URL.finditer(text)]
    drops = []
    for m in TAG.finditer(text):
        s,e=m.span()
        if any(s<u and v<e for v,u in urls):
            continue
        overlaps = [u for u in old_units if s<u['end'] and u['start']<e]
        drops.append(dict(start=s,end=e,text=m.group(),old_units=[u['unit_index'] for u in overlaps],
                          inside_quoted_unit=any(u['kind']=='quoted' for u in overlaps)))
    deleted = {i for d in drops for i in range(d['start'],d['end'])}
    kept = [i for i in range(len(text)) if i not in deleted]
    new=[]; whitespace=[]
    for is_space,run in itertools.groupby(kept,lambda i:text[i]==' '):
        r=list(run)
        if is_space and any(b>a+1 for a,b in zip(r,r[1:])):
            first,last=r[0],r[-1]
            keep=r[:1] if (first!=kept[0] and last!=kept[-1]) else []
        elif is_space and ((r[0]==kept[0] and r[0]>0) or (r[-1]==kept[-1] and r[-1]<len(text)-1)):
            keep=[]
        else:
            keep=r
        new.extend(keep)
        if keep!=r:whitespace.extend(i for i in r if i not in keep)
    newtext=''.join(text[i] for i in new)
    return newtext,new,drops,whitespace


def index_map(old_units, new_units, chars, exclusions):
    # An unchanged unit owns exactly the same ordered original characters.
    inv={(tuple(range(u['start'],u['end'])),u['kind'],u['text']):u['unit_index']
         for u in old_units if u['unit_index'] not in exclusions}
    match={}
    for u in new_units:
        k=(tuple(chars[u['start']:u['end']]),u['kind'],u['text'])
        if k in inv:match[inv[k]]=u['unit_index']
    return match


def tokenizer_and_model(manifest, with_model=True):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name=manifest['model'];rev=manifest['revision']
    tok=AutoTokenizer.from_pretrained(name,revision=rev,use_fast=True,local_files_only=True)
    assert hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()==manifest['tokenizer_hash']
    if not with_model:return tok
    import torch
    for name_,ver in manifest['frameworks'].items():assert importlib.metadata.version(name_)==ver
    torch.set_num_threads(2);torch.manual_seed(0)
    model=AutoModelForSequenceClassification.from_pretrained(name,revision=rev,local_files_only=True).eval()
    assert model.config.id2label=={0:'non_irony',1:'irony'}
    assert hashlib.sha256(model.config.to_json_string().encode()).hexdigest()==manifest['model_config_hash']
    assert next(model.parameters()).dtype==torch.float32 and str(next(model.parameters()).device)=='cpu'
    return tok,model


def prepare():
    old=load(L1/'manifest.json'); cfg=old['config']
    assert cfg['n_steps']==800 and cfg['target']==1 and cfg['random_ranking']['permutations']==10000
    assert load(L2/'analysis_plan.json')['random']['per_Tweet']==10000
    formal={int(r['test_index']) for r in readcsv(L2/'formal_sample_indices.csv')}
    pilot={int(r['test_index']) for r in readcsv(PILOT/'sample_indices.csv')}
    assert len(formal)==245 and len(pilot)==30 and not formal&pilot
    source_files=[L1/'manifest.json',L1/'analysis_001/full311_faithfulness_800.csv', L2/'analysis_plan.json',
                  L2/'formal_sample_indices.csv', L2/'per_tweet_results.csv',L2/'all_pair_results.csv',PILOT/'sample_indices.csv',
                  OUT/'protocol.json',Path(__file__),ROOT/'lig_core.py',ROOT/'validate_word_units.py',ROOT/'boundary_sensitivity.py',
                  ROOT/'random_attribution_baseline.py',ROOT/'analyze_level2_phase2_joint_faithfulness.py',
                  O/'level2_linguistic_pair_case_analysis_v03/matched_candidates.csv']
    meta=dict(model=cfg['model'],revision=old['audit']['snapshot_revision'],frameworks=old['audit']['versions_expected'],
              tokenizer_hash=load(O/'word_units_validation_summary.json')['tokenizer_backend_sha256'],
              model_config_hash=load(O/'boundary_sensitivity_summary.json')['model_config_sha256'],
              preserved_config=cfg,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in source_files})
    tok=tokenizer_and_model(meta,False)
    for name in ('inputs','lig','single','checkpoints','pairs','joint_checkpoints','sessions'):
        (OUT/name).mkdir()
    planned=[]
    for r in readcsv(L1/'analysis_001/full311_faithfulness_800.csv'):
        if r['mapping_valid']!='True':continue
        i=int(r['test_index']);source=L1/f'checkpoints/{i}.json'; a=load(source)
        text=a['tweet_text']; assert text==r['tweet_text'] and a['current_label']==r['current_label']
        c,positions,drops,spaces=transform(text,a['units'])
        v=validate(c,tok)
        assignments,approx,warns,errs=prepare_assignment(v)
        removed=sorted({k for d in drops for k in d['old_units']})
        units=[dict(u,assigned_token_indices=ent) for u,ent in zip(v['units'],assignments)]
        mapping=index_map(a['units'],units,positions,removed)
        n=len(units)
        inp=dict(test_index=i,category=a['current_label'],original=text,stripped=c,char_map_new_to_old=positions,
                 deletions=drops,space_deletions=spaces,removed_old_units=removed,old_to_new=mapping,
                 strict_alignment=len(mapping)==n==len(a['units'])-len(removed),quoted_tag=any(d['inside_quoted_unit'] for d in drops),
                 formal=i in formal,pilot=i in pilot,source_checkpoint_hash=sha(source),units=units,
                 mapping=dict(token_ids=[t['token_id'] for t in v['token_mapping']],assignments=assignments,errors=errs),
                 approximation=approx,offset_warnings=warns)
        dump(OUT/f'inputs/{i}.json',inp)
        planned.append(dict(index=i,category=a['current_label'],units=n,formal=i in formal,pilot=i in pilot,
                            deleted=len(drops),quoted_tag=inp['quoted_tag'],strict_alignment=inp['strict_alignment'],
                            mapping_valid=not errs,single_queries=n if not errs else 0,
                            pair_queries=n*(n-1)//2 if not errs and i in formal else 0))
    assert len(planned)==310 and sum(r['formal'] for r in planned)==245
    meta.update(samples=planned,input_hashes={str(s['index']):sha(OUT/f'inputs/{s["index"]}.json') for s in planned})
    dump(OUT/'manifest.json',meta)
    print({k:sum(s[k] for s in planned) for k in ['deleted','quoted_tag','strict_alignment','mapping_valid','single_queries','pair_queries']})
    print('preflight invalid',[(s['index'],s['units']) for s in planned if not s['mapping_valid']])
    print('validation candidates',[(s['index'],s['formal'],s['quoted_tag'],s['strict_alignment'],s['deleted']) for s in planned if s['index'] in (64,119,146,757,105,139,537,589)])


def random_summary(r,score,level):
    if r is None:return None
    return dict(mean=float(r.mean()),median=float(np.median(r)),sd=float(r.std(ddof=1)),
                p025=float(np.quantile(r,.025)),p975=float(np.quantile(r,.975)),
                proportion_ge=float(np.mean(r>=score-(1e-12 if level==1 else 0))))


def run_selected(engineering=False):
    import torch
    from lig_core import LIGExplainer
    m=load(OUT/'manifest.json')
    for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h,path
    finished_engineering=OUT/'engineering_verified.json'
    if not engineering:assert finished_engineering.is_file()
    tok,model=tokenizer_and_model(m)
    weights=[v._version for v in model.parameters()]
    explainer=LIGExplainer(model,tok)
    session_start=time.perf_counter()
    counters=dict(lig=0,single=0,joint=0,original_scores=0)
    indices=[64,757,537,589]
    ss={s['index']:s for s in m['samples']}
    invalid=next((s['index'] for s in m['samples'] if not s['mapping_valid']),None)
    if invalid is not None:indices.append(invalid)
    def forward(text,num_masks):
        enc=tok(text,return_tensors='pt',truncation=False)
        assert int((enc['input_ids']==tok.mask_token_id).sum())==num_masks
        with torch.inference_mode():raw=model(**enc).logits[0].tolist()
        assert all(math.isfinite(v) for v in raw)
        return raw
    def part_rows(path,total,expected):
        if not path.exists():return []
        rs=[json.loads(z) for z in path.read_text().splitlines()]
        assert len(rs)<=total
        for k,r in enumerate(rs):assert r['units']==list(expected[k])
        return rs
    def append(f,r):
        f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    chosen=[ss[i] for i in dict.fromkeys(indices)] if engineering else m['samples']
    try:
        for n,s in enumerate(chosen,1):
            i=s['index'];path=OUT/f'inputs/{i}.json'
            assert sha(path)==m['input_hashes'][str(i)]
            d=load(path); text=d['stripped']; us=d['units']; errs=d['mapping']['errors']
            checkpoint=OUT/f'checkpoints/{i}.json'
            cp2=OUT/f'joint_checkpoints/{i}.json'
            if checkpoint.exists() and (not d['formal'] or cp2.exists()):
                continue
            masks=text.count('<mask>') if '<mask>' in text else 0
            assert masks==0,'Literal mask needs review before continuing'
            if not checkpoint.exists():
                t=time.perf_counter()
                lf=OUT/f'lig/{i}.json'
                if lf.exists():saved=load(lf);run=saved['run'];orig=saved['raw_logits']
                else:
                    orig=forward(text,0);counters['original_scores']+=1
                    run={'status':'success',**explainer.prepare(text).attribute(800)}
                    assert abs(orig[1]-run['original_logit'])<=1e-6
                    verify_run(run,d['mapping'])
                    dump(lf,dict(run=run,raw_logits=orig,input_sha256=sha(path)));counters['lig']+=1
                words=verify_run(run,d['mapping'])
                f1=reason=rstat=effects=None
                strict=run['absolute_delta']<=.005 and run['relative_delta']<=.01
                if errs:reason='mapping_invalid'
                else:
                    sf=OUT/f'single/{i}.jsonl'
                    expected=[(j,) for j in range(len(us))]
                    previous=part_rows(sf,len(expected),expected)
                    with sf.open('a',encoding='utf-8') as f:
                        for j in range(len(previous),len(us)):
                            u=us[j]; masked=text[:u['start']]+'<mask>'+text[u['end']:]
                            v=forward(masked,1)[1];counters['single']+=1
                            item=dict(units=[j],masked_text=masked,masked_logit=v,delta=orig[1]-v)
                            append(f,item);previous.append(item)
                    effects=[r['delta'] for r in previous]
                    f1,rr,reason=ranking_comparison(words,effects,i)
                    rstat=random_summary(rr,f1,1)
                dump(checkpoint,dict(test_index=i,category=d['category'],F1=f1,reason=reason,raw_logits=orig,
                                     strict_pass=strict,denominator_warning=abs(run['logit_difference'])<.05,
                                     absolute_delta=run['absolute_delta'],relative_delta=run['relative_delta'],
                                     signed_delta=run['signed_delta'],word_attributions=words,single_effects=effects,
                                     random=rstat,elapsed_seconds=time.perf_counter()-t))
            if d['formal'] and not cp2.exists():
                c=load(checkpoint)
                if errs:
                    dump(cp2,dict(F2=None,reason='mapping_invalid',n_pairs=0,random=None))
                else:
                    pp=list(itertools.combinations(range(len(us)),2))
                    jf=OUT/f'pairs/{i}.jsonl'
                    previous=part_rows(jf,len(pp),pp)
                    orig=c['raw_logits'][1]; words=c['word_attributions']; effects=c['single_effects']
                    with jf.open('a',encoding='utf-8') as f:
                        for j,k in pp[len(previous):]:
                            u,v=us[j],us[k]
                            assert u['end']<=v['start']
                            masked=text[:u['start']]+'<mask>'+text[u['end']:v['start']]+'<mask>'+text[v['end']:]
                            z=forward(masked,2)[1];counters['joint']+=1
                            item=dict(units=[j,k],masked_text=masked,masked_logit=z,delta=orig-z,
                                      Aij=words[j]+words[k],I=orig-z-(effects[j]+effects[k]))
                            append(f,item);previous.append(item)
                    f2,reason=rho([r['Aij'] for r in previous],[r['delta'] for r in previous])
                    random=None
                    if f2 is not None:
                        _,rs,re=structured_random(words,np.array(pp),[r['delta'] for r in previous],i)
                        assert re is None
                        random=random_summary(rs,f2,2)
                    dump(cp2,dict(F2=f2,reason=reason,n_pairs=len(previous),random=random))
            print(f'{n}/{len(chosen)} index={i} C saved; {counters}',flush=True)
        assert weights==[v._version for v in model.parameters()]
        if engineering:
            for s in chosen:
                i=s['index'];d=load(OUT/f'inputs/{i}.json');r=load(OUT/f'lig/{i}.json')['run']
                assert r['actual_positions_audit_passed'] and r['n_steps']==800
                assert ''.join(d['original'][k] for k in d['char_map_new_to_old'])==d['stripped']
                if not d['mapping']['errors']:
                    c=load(OUT/f'checkpoints/{i}.json')
                    assert c['F1'] is not None
                    from scipy.stats import spearmanr
                    assert abs(c['F1']-spearmanr(c['word_attributions'],c['single_effects']).statistic)<1e-12
                    if d['formal']:
                        z=load(OUT/f'joint_checkpoints/{i}.json')
                        assert z['F2'] is not None and z['n_pairs']==s['pair_queries']
            dump(finished_engineering,dict(indices=[s['index'] for s in chosen],passed=True,
                                           checks='Deletions / character map, model configuration, fixed-input LIG endpoints, signed aggregation, 1/2 masks, Level1 Spearman crosscheck, complete pair enumeration.',
                                           reused_for_full_run=True))
    finally:
        session=dict(engineering=engineering,wall_seconds=time.perf_counter()-session_start,
                     peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counters=counters)
        dump(OUT/'sessions'/f'{time.time_ns()}.json',session)
        print(session,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','engineering','run'))
    command=parser.parse_args().command
    if command=='prepare':prepare()
    else:run_selected(command=='engineering')
