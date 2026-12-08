"""Exploratory stratified random30, exhaustive unordered two-unit masking.

--prepare freezes the sample and query budget without loading model libraries.
--run makes ONLY joint-mask forwards. --resume preserves completed pair records.
Level 1 inputs and configuration are immutable. No LIG or single-mask reruns.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import random
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/level2_phase1_exploratory_pairs_2026-11-26'
SOURCE=ROOT/'outputs/full311_faithfulness_800'
LABEL=ROOT/'annotation_full_311_v03_human_revision_01/irony_test_311_labels_v03_human_revision_01.csv'
CATEGORIES=['polarity_contrast','situational_irony','other_verbal_irony']
SEED=20261126
CONFIG={'phase':'Level2 Phase1 exploratory exhaustive pairs','seed':SEED,'per_category':10,
 'population':'Level1 formal Primary mapping-valid rows, three concrete current_label types only',
 'sampling':'random.Random(seed), category order polarity/situational/other; sample10 from each sorted test-index pool, without replacement',
 'forbidden_sampling_inputs':['faithfulness','prediction','attribution','masking effects','residuals','length'],
 'model':'cardiffnlp/twitter-roberta-base-irony','revision':'3bf8f118bdf6b00c99658151ef10c9a0b9afd6bf',
 'target':1,'output':'raw logit','segmentation':'v0.1','guideline':'v0.3','annotation_field':'current_label',
 'device':'cpu','dtype':'float32','torch_threads':2,'model_eval':True,'batch_size':1,
 'joint_mask':'Replace both disjoint ORIGINAL character spans with one <mask> each; keep all other characters; retokenize without truncation',
 'positions':'Normal perturbed-input position IDs, as Level1 masking; original fixed positions apply only to reused LIG',
 'pairs':'All unordered i<j over ALL saved linguistic units; n(n-1)/2, including punctuation and quoted spans',
 'single_effect':'delta_i = original_logit - single_masked_logit_i',
 'joint_effect':'delta_ij = original_logit - joint_masked_logit',
 'interaction':'Iij = delta_ij - delta_i - delta_j',
 'absolute_non_additivity':'abs(Iij), unnormalized; no strong-interaction threshold',
 'distances':'index_distance=j-i; units_between=j-i-1; character_gap=start_j-end_i; Python Unicode code-point offsets',
 'new_lig_computations':0,'new_original_forwards':0,'new_single_mask_forwards':0,
 'validation_policy':'All30 indices reserved as exploration; future pair confirmation must exclude this list. No new confirmation sample selected.',
 'analysis':'Raw distributions, full matrices, Tweet-unit category descriptions and exploratory rank correlations; no hypothesis tests or final metric design'}

def require(ok,msg):
 if not ok:raise ValueError(msg)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_csv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_json(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def write_csv(p,rows):
 with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def select_indices(rows):
 rng=random.Random(SEED);chosen=[];pools={}
 for cat in CATEGORIES:
  pool=sorted(int(r['test_index']) for r in rows if r['mapping_valid']=='True' and r['current_label']==cat)
  require(len(pool)==len(set(pool)) and len(pool)>=10,'Invalid sampling population')
  pools[cat]=pool
  chosen.extend((cat,i) for i in rng.sample(pool,10))
 return chosen,pools

def joint_text(text,u,v):
 a,b=u['start'],u['end'];c,d=v['start'],v['end']
 require(0<=a<b<=c<d<=len(text),'Two original spans must be nonempty, ordered and disjoint')
 require(text[a:b]==u['text'] and text[c:d]==v['text'],'Unit text/span mismatch')
 return text[:a]+'<mask>'+text[b:c]+'<mask>'+text[d:]

def effects(f,fi,fj,fij):
 require(all(math.isfinite(x) for x in [f,fi,fj,fij]),'Nonfinite logit')
 di,dj,dij=f-fi,f-fj,f-fij
 return di,dj,dij,dij-di-dj

def verify_level1(d,singles):
 require(d['status']=='success' and d['mapping_valid'],'Sample is not Primary-valid')
 run=d['run'];units=d['units'];a=d['word_attributions'];e=d['masking_logit_differences']
 require(run['n_steps']==800 and run['actual_positions_audit_passed'],'Wrong LIG provenance')
 require(run['baseline_endpoint_gap']==run['original_logit_change']==0,'Level1 endpoint inconsistency')
 require(len(units)==len(a)==len(e)==len(singles),'Incomplete Level1 vectors')
 for j,(u,m) in enumerate(zip(units,singles)):
  require(u['unit_index']==j and m['unit_index']==j,'Unit order mismatch')
  require(d['tweet_text'][u['start']:u['end']]==u['text'],'Original text altered')
  require(m['masked_text']==d['tweet_text'][:u['start']]+'<mask>'+d['tweet_text'][u['end']:],'Mask text mismatch')
  require(abs(m['original_logit']-run['original_logit'])<1e-6,'Original logit mismatch')
  require(m['difference']==e[j] and abs(m['original_logit']-m['masked_logit']-e[j])<1e-6,'Mask sign mismatch')
  require(abs(sum(run['token_attributions'][k] for k in u['assigned_token_indices'])-a[j])<1e-12,'Signed aggregation mismatch')
 require(math.isfinite(d['faithfulness_spearman']),'Missing Level1 Faithfulness')

def verify_seal(folder):
 for line in (folder/'SHA256SUMS.txt').read_text().splitlines():
  h,p=line.split('  ',1);require(sha(folder/p)==h,'Source checksum changed: '+p)

def prepare():
 require(not OUT.exists(),'Output exists; no resampling or overwrite')
 verify_seal(SOURCE);verify_seal(LABEL.parent)
 full=read_csv(SOURCE/'analysis_001/full311_faithfulness_800.csv')
 require(sum(r['mapping_valid']=='True' for r in full)==310,'Primary size changed')
 # Sampling accesses ONLY index, mapping validity and category. No outcome-based redraw.
 chosen,pools=select_indices(full)
 labels={int(r['tweet_eval_index']):r for r in read_csv(LABEL)}
 protected={};skip={'.git','.venv','venv','node_modules','__pycache__','.cache','.pytest_cache'}
 for folder,dirs,files in os.walk(ROOT):
  dirs[:]=[x for x in dirs if x not in skip]
  for name in files:
   p=Path(folder)/name
   if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
 OUT.mkdir();(OUT/'inputs').mkdir();(OUT/'pairs').mkdir();(OUT/'tweet_checkpoints').mkdir();(OUT/'sessions').mkdir();(OUT/'errors').mkdir()
 sample=[]
 for order,(cat,i) in enumerate(chosen):
  p=SOURCE/f'checkpoints/{i}.json';d=json.loads(p.read_text());mp=SOURCE/f'masking/{i}.jsonl'
  singles=[json.loads(line) for line in mp.read_text().splitlines()]
  require(d['current_label']==cat==labels[i]['current_label'] and d['tweet_text']==labels[i]['tweet_text'],'Frozen label/text mismatch')
  verify_level1(d,singles)
  n=len(d['units']);pair_count=n*(n-1)//2
  require('<mask>' not in d['tweet_text'],'Existing literal mask requires explicit review; no sample replacement')
  source_hashes={str(p.relative_to(ROOT)):sha(p),str(mp.relative_to(ROOT)):sha(mp)}
  write_json(OUT/f'inputs/{i}.json',{'level1':d,'single_mask_records':singles,'source_sha256':source_hashes})
  sample.append({'sample_order':order,'test_index':i,'current_label':cat,'unit_count':n,'planned_pair_queries':pair_count,
                 'selection':'stratified random; no outcome/length/quality screening','role':'exploration_not_confirmation'})
 write_csv(OUT/'sample_indices.csv',sample)
 manifest={'config':CONFIG,'sample':sample,'sampling_pools':pools,'planned_new_joint_forwards':sum(r['planned_pair_queries'] for r in sample),
           'category_pair_budgets':{cat:sum(r['planned_pair_queries'] for r in sample if r['current_label']==cat) for cat in CATEGORIES},
           'source_manifest_sha256':sha(SOURCE/'manifest.json'),'runner_sha256':sha(Path(__file__)),
           'protected_sha256':protected,'recorded_before_model_loading':True,
           'legacy_sign_note':'This phase follows the user I=joint_drop-single_i_drop-single_j_drop; the old handoff f(x)-fi-fj+fij uses the opposite sign.'}
 write_json(OUT/'run_config_and_sample.json',manifest)
 write_json(OUT/'exclude_from_future_confirmation.json',{'indices':sorted(r['test_index'] for r in sample),'scope':'Exclude from future word-pair confirmation; exploration only','no_confirmation_samples_selected':True})
 print(json.dumps({'prepared':True,'seed':SEED,'joint_queries':manifest['planned_new_joint_forwards'],'category_budgets':manifest['category_pair_budgets'],'sample_indices':[r['test_index'] for r in sample]},ensure_ascii=False),flush=True)

def base_record(d,singles,i,j):
 u,v=d['units'][i],d['units'][j];f=d['run']['original_logit'];mi,mj=singles[i],singles[j]
 return {'tweet_index':d['test_index'],'tweet_text':d['tweet_text'],'irony_category':d['current_label'],
  'unit_i_index':i,'unit_j_index':j,'unit_i_text':u['text'],'unit_j_text':v['text'],
  'unit_i_start':u['start'],'unit_i_end':u['end'],'unit_j_start':v['start'],'unit_j_end':v['end'],
  'unit_i_kind':u['kind'],'unit_j_kind':v['kind'],'unit_index_distance':j-i,'units_between':j-i-1,'character_gap':v['start']-u['end'],
  'lig_i':d['word_attributions'][i],'lig_j':d['word_attributions'][j],
  'unit_i_assigned_token_count':len(u['assigned_token_indices']),'unit_j_assigned_token_count':len(v['assigned_token_indices']),
  'original_logit':f,'single_masked_logit_i':mi['masked_logit'],'single_masked_logit_j':mj['masked_logit'],
  'single_logit_i_origin':mi['origin'],'single_logit_j_origin':mj['origin'],
  'delta_i':d['masking_logit_differences'][i],'delta_j':d['masking_logit_differences'][j],
  'single_unit_faithfulness':d['faithfulness_spearman'],'lig_steps':800,'lig_absolute_delta':d['run']['absolute_delta'],
  'lig_relative_delta':d['run']['relative_delta'],'lig_strict_residual_pass':d['strict_residual_pass'],
  'boundary_approximation':d['boundary_approximation'],'joint_masked_text':joint_text(d['tweet_text'],u,v)}

def run(resume=False):
 require(OUT.exists(),'Run --prepare first')
 m=json.loads((OUT/'run_config_and_sample.json').read_text())
 require(m['config']==CONFIG and m['runner_sha256']==sha(Path(__file__)),'Runner/config changed after sample freeze')
 require(all(sha(ROOT/p)==h for p,h in m['protected_sha256'].items()),'A preexisting input changed')
 if not resume:require(not list((OUT/'pairs').glob('*.jsonl')),'Use --resume; never overwrite pair records')
 os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
 import torch
 from transformers import AutoModelForSequenceClassification,AutoTokenizer
 versions={k:importlib.metadata.version(k) for k in ['torch','captum','transformers','scipy']}
 expected=json.loads((SOURCE/'manifest.json').read_text())['audit']['versions_expected']
 require(versions==expected,'Framework versions differ from Level1')
 torch.set_num_threads(2);torch.manual_seed(0)
 t=time.perf_counter()
 tokenizer=AutoTokenizer.from_pretrained(CONFIG['model'],revision=CONFIG['revision'],use_fast=True,local_files_only=True)
 expected_tokenizer=json.loads((ROOT/'outputs/word_units_validation_summary.json').read_text())['tokenizer_backend_sha256']
 require(tokenizer.is_fast and hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()==expected_tokenizer,'Tokenizer changed')
 model=AutoModelForSequenceClassification.from_pretrained(CONFIG['model'],revision=CONFIG['revision'],local_files_only=True).eval()
 expected_config=json.loads((ROOT/'outputs/boundary_sensitivity_summary.json').read_text())['model_config_sha256']
 require(hashlib.sha256(model.config.to_json_string().encode()).hexdigest()==expected_config,'Model config changed')
 require(next(model.parameters()).dtype==torch.float32 and str(next(model.parameters()).device)=='cpu','Wrong dtype/device')
 parameter_versions=[p._version for p in model.parameters()]
 session={'config':CONFIG,'versions':versions,'model_load_seconds':time.perf_counter()-t,'new_joint_forwards':0,'resumed_pair_records':0,'no_original_or_single_or_lig_calls':True}
 began=time.perf_counter();total=0
 for sample in m['sample']:
  idx=sample['test_index'];data=json.loads((OUT/f'inputs/{idx}.json').read_text());d=data['level1'];singles=data['single_mask_records']
  require(all(sha(ROOT/p)==h for p,h in data['source_sha256'].items()),'Level1 record changed')
  pairs=list(itertools.combinations(range(len(d['units'])),2));path=OUT/f'pairs/{idx}.jsonl';previous=[]
  if path.exists():
   # Never trim an interrupted last record or silently retry an unknown forward.
   for line in path.read_text().splitlines():previous.append(json.loads(line))
  require(len(previous)<=len(pairs),'Extra pair records')
  for k,r in enumerate(previous):
   i,j=pairs[k];base=base_record(d,singles,i,j)
   require(all(r[key]==value for key,value in base.items()),'Resume pair mismatch')
   require(r['status']=='success' and math.isfinite(r['joint_masked_logit']),'Invalid resume record')
  session['resumed_pair_records']+=len(previous);total+=len(previous)
  print(f'BEGIN index={idx} units={len(d["units"])} pairs={len(pairs)} already={len(previous)}',flush=True)
  with path.open('a',encoding='utf-8') as f:
   for k in range(len(previous),len(pairs)):
    i,j=pairs[k];r=base_record(d,singles,i,j);start=time.perf_counter()
    try:
     encoded=tokenizer(r['joint_masked_text'],return_tensors='pt',truncation=False)
     require(int((encoded['input_ids']==tokenizer.mask_token_id).sum())==2,'Joint mask must contain exactly2 mask tokens')
     with torch.inference_mode():logit=float(model(**encoded).logits[0,1].item())
     require(math.isfinite(logit),'Nonfinite joint logit')
     # Preserve saved single effects verbatim; only joint effect is a new query.
     joint=r['original_logit']-logit;interaction=joint-r['delta_i']-r['delta_j']
     r.update(joint_masked_logit=logit,delta_ij=joint,interaction_signed=interaction,absolute_non_additivity=abs(interaction),
              joint_token_count=int(encoded['input_ids'].shape[1]),elapsed_seconds=time.perf_counter()-start,status='success')
    except Exception as exc:
     write_json(OUT/f'errors/{idx}_{i}_{j}.json',{'record':r,'error_type':type(exc).__name__,'error':str(exc),'automatic_retry':False})
     raise
    f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    session['new_joint_forwards']+=1;total+=1
  checkpoint=OUT/f'tweet_checkpoints/{idx}.json'
  if not checkpoint.exists():write_json(checkpoint,{'test_index':idx,'category':sample['current_label'],'unit_count':len(d['units']),'pairs':len(pairs),'complete':True,'pairs_sha256':sha(path)})
  print(f'DONE index={idx} total_pairs={total}/{m["planned_new_joint_forwards"]}',flush=True)
 require([p._version for p in model.parameters()]==parameter_versions,'Model weights mutated')
 session.update(wall_seconds_after_load=time.perf_counter()-began,completed_pair_records=total,model_parameters_unchanged=True,
                all_preexisting_files_unchanged=all(sha(ROOT/p)==h for p,h in m['protected_sha256'].items()))
 require(session['all_preexisting_files_unchanged'],'Historical file changed')
 count=len(list((OUT/'sessions').glob('*.json')))+1;write_json(OUT/f'sessions/{count:03d}.json',session)
 require(total==m['planned_new_joint_forwards'],'Incomplete pair coverage')
 print(json.dumps(session,ensure_ascii=False),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true')
 a=p.parse_args()
 if a.prepare:prepare()
 else:run(a.resume)

if __name__=='__main__':main()
