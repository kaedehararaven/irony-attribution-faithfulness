"""Pre-specified Phase3 protocol. No data or model computations on import."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/level2_phase3_formal_joint_faithfulness_2026-11-27'
LEVEL1=ROOT/'outputs/full311_faithfulness_800'
PILOT=ROOT/'outputs/level2_phase1_exploratory_pairs_2026-11-26'
PHASE2=ROOT/'outputs/level2_phase2_joint_faithfulness_2026-11-27'
LABEL=ROOT/'annotation_full_311_v03_human_revision_01/irony_test_311_labels_v03_human_revision_01.csv'
CATS=['polarity_contrast','situational_irony','other_verbal_irony']
EXPECTED=[147,45,53]
PLAN={
 'phase':'Level2 Phase3 formal held-out quantitative additive-pair evaluation',
 'eligible':'Level1 Primary mapping-valid, frozen current_label in three concrete irony classes, exclude all30 Phase1 pilot indices',
 'expected_counts':dict(zip(CATS,EXPECTED)),
 'sample_order':'category order polarity/situational/other, ascending test index within category; no outcome selection',
 'analysis_unit':'Tweet; never pair or Monte Carlo repetition',
 'model':'cardiffnlp/twitter-roberta-base-irony','revision':'3bf8f118bdf6b00c99658151ef10c9a0b9afd6bf',
 'cpu_threads':2,'device':'cpu','precision':'float32','model_eval':True,'target':1,'output':'raw logit',
 'segmentation':'v0.1','annotation_guideline':'v0.3','joint_masking':'Original disjoint spans each replaced by <mask>; all other characters unchanged; retokenize without truncation',
 'positions':'Same normal masking-forward positions as Phase1; fixed original positions apply only to reused Level1 LIG',
 'pair_scope':'all unordered i<j over all saved units; no importance/effect/nonadditivity filter',
 'reuse':'No new original, single-mask or LIG forwards; use frozen Level1 800-step signed units and saved logits/effects',
 'joint_attribution':'Aij=Ai+Aj; raw signed unit values, summed in float64',
 'joint_effect':'delta_ij=original class1 logit-joint masked class1 logit',
 'faithfulness':'F2=Spearman(Aij,delta_ij); F1=verified Level1 single-unit Spearman; D=F2-F1',
 'metric_rules':'Phase2 average midranks; exact float comparisons; mismatch/fewer than2/nonfinite/constant sequence =>NA and reason, never fill0',
 'primary':'All selected mapping-valid Tweets with defined relevant measure; retain residual failures',
 'sensitivity':'Same sample subset with absolute_delta<=0.005 AND relative_delta<=0.01; no denominator exemption; not independent validation',
 'random':{'seed':20261127,'per_Tweet':10000,'rng':'numpy PCG64 default_rng(SeedSequence([seed,test_index]))',
           'operation':'permute original signed UNIT VALUES, then sum along identical saved pair indices; do not permute pair scores/ranks',
           'batch_size':256,'preserve':'shared-unit graph and attribution multiset/ties',
           'save':'per-Tweet 10000 random scores CSV, seed/rule, descriptive quantiles; do not save large permutation arrays',
           'positions':'actual F2 compared to same random distribution; report random>=F2 and empirical CDF, not 10000 independent Tweets'},
 'statistics':{
  'alpha':.05,'alternative':'two-sided for all formal tests',
  'major_family':'Within EACH analysis (Primary/Sensitivity), Holm across3: overall Wilcoxon D; KW F2 three categories; KW D three categories. Primary main, Sensitivity supportive and overlapping.',
  'paired':'Wilcoxon signed-rank of precomputed D, zero_method=wilcox, correction=False, method=asymptotic; no rounding/tolerance coalescing',
  'paired_effect':'matched rank-biserial=(W_positive-W_negative)/(W_positive+W_negative); average ranks of |nonzero D|; positive favors F2',
  'paired_supplement_family':'Within EACH analysis Holm across7: overall exact sign test plus3 category sign tests plus3 category Wilcoxon tests',
  'sign_test':'two-sided exact binomial H0 P(D>0 | D!=0)=0.5, drop exact zeros and report denominator; complements symmetry-dependent signed-rank',
  'omnibus':'KW tie correction; H0 identical distributions across three independent category groups; do not reduce to mean/median null',
  'posthoc_gate':'Only if respective F2 or D KW adjusted p_holm_major<0.05, perform3 two-sided MWU; Holm within that metric and analysis (3 tests)',
  'MWU':'method=asymptotic, use_continuity=True, ties corrected',
  'category_effect':'Cliff delta=P(first>second)-P(first<second)=2U_first/(n_first*n_second)-1; ties0',
  'F1_reference':'Same held-out Tweets F1 KW is supplementary; Holm over Primary/Sensitivity F1 KW (2); gated3 MWU within analysis. Compare with recorded Level1 full-set findings; significance differences alone do not prove change.',
  'random_comparison':'Use per-Tweet F2 minus its random MEAN. Paired Tweet bootstrap mean/median difference CI, two-sided exact sign test wins among nonzero gaps, Holm4 tests (all+3 categories) within each analysis, as Level1 approach. Report above mean and above saved97.5th percentile counts.',
  'random_zero_tolerance':1e-12,
  'bootstrap':{'repetitions':10000,'seed':20261127,'unit':'Tweet','interval':'two-sided95% percentile, np.quantile linear; pointwise, not simultaneous/multiplicity-adjusted',
               'streams':'default_rng SeedSequence([seed, uint64(first8bytes sha256 of canonical JSON purpose key) split low32/high32])',
               'resampling':'within-category Tweet resampling for category descriptions, paired common indices for F1/F2/D and actual-random gap; pooled Tweet resampling for all-group',
               'reported':'F1/F2/D mean and median CIs; D paired rank-biserial bootstrapCI; actual-random paired mean/median gap CIs. SD descriptive ddof1.',
               'undefined_replicates':'exclude only undefined bootstrap statistics, report valid replicate count; no threshold tuning'},
  'allzero_D':'Wilcoxon statistic0/p1 convention and rank-biserial NA; sign test NA if no nonzero differences; report explicitly',
  'invalid':'measure-specific NA with reason; report excluded Tweet counts/indices, no outcome-based replacement'
 },
 'limits':'No new attribution method, causal/mechanism analysis, qualitative study, local metric, Level3, threshold/selection/direction tuning',
 'resource_policy':'singleton no-grad inference, two CPU threads, per-pair durable JSONL, per-Tweet checkpoint, bounded random/bootstrap batches; resource ru_maxrss process peak on macOS in bytes',
 'references':{'Wilcoxon':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html',
               'KW':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html',
               'MWU':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html',
               'Sensitivity_n':'https://arxiv.org/html/1711.06104v4#S4.SS1'}
}
