"""Production LIG with a position-consistent PAD reference.

Importing never loads a model or runs an experiment. Supply the existing
model/tokenizer, then call prepare(text).attribute(n_steps). No automatic retries.
"""
import math
import time
import warnings

import torch
from captum.attr import LayerIntegratedGradients

MODEL_NAME = "cardiffnlp/twitter-roberta-base-irony"
NEAR_ZERO_DIFFERENCE = 0.01  # Diagnostic flag in logit units, not an exclusion.


class LIGExplainer:
    def __init__(self, model, tokenizer):
        if not tokenizer.is_fast:
            raise ValueError("The validated fast tokenizer is required.")
        self.model = model.eval()
        self.tokenizer = tokenizer

    def prepare(self, text):
        return PreparedLIG(self.model, self.tokenizer, text)


class PreparedLIG:
    def __init__(self, model, tokenizer, text):
        self.model, self.tokenizer, self.text = model, tokenizer, text
        self.layer = model.roberta.embeddings.word_embeddings
        self.device = next(model.parameters()).device
        encoded = tokenizer(text, return_tensors="pt", truncation=False,
                            return_special_tokens_mask=True)
        self.ids = encoded["input_ids"].to(self.device)
        self.mask = encoded["attention_mask"].to(self.device)
        self.special_mask = encoded["special_tokens_mask"][0].tolist()
        self.positions = model.roberta.embeddings.create_position_ids_from_input_ids(
            self.ids, model.roberta.embeddings.padding_idx)
        if self.positions.max().item() >= model.roberta.embeddings.position_embeddings.num_embeddings:
            raise ValueError("Input exceeds positional capacity; no truncation applied.")
        if self.ids[0, 0].item() != tokenizer.bos_token_id or self.ids[0, -1].item() != tokenizer.eos_token_id:
            raise ValueError("Expected BOS/EOS single-sentence input.")
        self.reference = torch.full_like(self.ids, tokenizer.pad_token_id)
        self.reference[0, 0] = tokenizer.bos_token_id
        self.reference[0, -1] = tokenizer.eos_token_id
        self.tokens = tokenizer.convert_ids_to_tokens(self.ids[0].tolist())
        self.endpoints = self._check_endpoints()
        self.lig = LayerIntegratedGradients(self.forward, self.layer, multiply_by_inputs=True)

    def forward(self, ids, mask, positions):
        if self.model.training:
            raise ValueError("LIG requires model.eval().")
        if not torch.equal(positions, self.positions.expand(ids.shape[0], -1)):
            raise ValueError("Original position IDs were not preserved through Captum.")
        if not torch.equal(mask, self.mask.expand(ids.shape[0], -1)):
            raise ValueError("Original attention mask was not preserved through Captum.")
        return self.model(input_ids=ids, attention_mask=mask, position_ids=positions).logits

    def _hooked_endpoint(self, layer_output):
        # Diagnostic ONLY. No replacement hook remains during attribution.
        hook = self.layer.register_forward_hook(lambda module, args, output: layer_output)
        try:
            with torch.no_grad():
                return self.forward(self.ids, self.mask, self.positions)[0, 1].item()
        finally:
            hook.remove()

    def _check_endpoints(self):
        with torch.no_grad():
            old_logit = self.model(input_ids=self.ids, attention_mask=self.mask).logits[0, 1].item()
            input_logit = self.forward(self.ids, self.mask, self.positions)[0, 1].item()
            baseline_logit = self.forward(self.reference, self.mask, self.positions)[0, 1].item()
            baseline_output = self.layer(self.reference).detach()
            input_output = self.layer(self.ids).detach()
        path_start = self._hooked_endpoint(baseline_output)
        path_end = self._hooked_endpoint(input_output)
        if not all(math.isfinite(v) for v in [old_logit,input_logit,baseline_logit,path_start,path_end]):
            raise ValueError("Nonfinite endpoint logit.")
        if max(abs(path_start-baseline_logit),abs(path_end-input_logit),abs(input_logit-old_logit))>1e-6:
            raise ValueError("Endpoint inconsistency or changed original logit.")
        return {"original_logit":input_logit,"baseline_logit":baseline_logit,
                "logit_difference":input_logit-baseline_logit,
                "actual_path_start_logit":path_start,"actual_path_end_logit":path_end,
                "baseline_endpoint_gap":path_start-baseline_logit,
                "original_logit_change":input_logit-old_logit}

    def attribute(self,n_steps):
        if not isinstance(n_steps,int) or n_steps<1:
            raise ValueError("n_steps must be a positive integer.")
        observed_batches=[]
        def audit_positions(module,args):
            actual=args[0]
            if not torch.equal(actual,self.positions.expand(actual.shape[0],-1)):
                raise ValueError("RoBERTa used unexpected position IDs.")
            observed_batches.append(actual.shape[0])
        audit=self.model.roberta.embeddings.position_embeddings.register_forward_pre_hook(audit_positions)
        start=time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                attrs,delta=self.lig.attribute(inputs=self.ids,baselines=self.reference,
                    additional_forward_args=(self.mask,self.positions),target=1,
                    n_steps=n_steps,method="gausslegendre",internal_batch_size=None,
                    attribute_to_layer_input=False,return_convergence_delta=True)
            elapsed=time.perf_counter()-start
        finally:
            audit.remove()
        total=attrs.sum().item()
        scores=attrs.sum(dim=-1).squeeze(0).detach().tolist()
        signed_delta=delta.item()  # Actual Captum result, never offset-corrected.
        del attrs
        if not all(math.isfinite(v) for v in scores+[signed_delta,total]):
            raise ValueError("Nonfinite attribution or Captum convergence delta.")
        difference=self.endpoints["logit_difference"]
        if not math.isclose(total-difference,signed_delta,abs_tol=2e-5):
            raise ValueError("Captum delta does not match measured endpoint difference.")
        return {"n_steps":n_steps,**self.endpoints,
                "signed_delta":signed_delta,"absolute_delta":abs(signed_delta),
                "relative_delta":abs(signed_delta)/max(abs(difference),1e-8),
                "near_zero_logit_difference":abs(difference)<NEAR_ZERO_DIFFERENCE,
                "all_token_attribution_sum":total,"token_attributions":scores,
                "input_ids":self.ids[0].tolist(),"tokens":self.tokens,
                "special_tokens_mask":self.special_mask,
                "elapsed_seconds":elapsed,"actual_positions_audit_passed":bool(observed_batches),
                "observed_forward_batch_sizes":sorted(set(observed_batches)),
                "warnings":[str(w.message) for w in caught]}
