"""Inference backends.

The whole product depends on ONE contract:

    predict(source, mean_global, perturbation) -> {gene_symbol: signed_shift}

where signed_shift > 0 means the gene is predicted to rise relative to the
dataset-wide mean response.

STATUS: the prompt format below is now the documented CellGemma format, taken
from Google's official inference docs (gemma.ai/models/cellgemma/inference).
Three things still need checking against the model card before a production
screen -- each is marked VERIFY in the code:
  1. exact whitespace/newlines inside the fixed preamble
  2. the `<turn|>` token id lookup on your tokenizer build
  3. whether you want stage 2 (ExpressionDecoder) for calibrated deltas

Key facts the format encodes:
  * CellGemma is NOT conversational. No system prompt, no <|think|> token --
    the docs warn both degrade predictions.
  * It predicts the RESIDUAL from a dataset-wide mean, so the prompt must
    carry both `Source:` (the control cell) and `Mean Global prediction:`.
  * Output is a ranked list of residual DEGs as `+GENE` / `-GENE`, ordered by
    magnitude. Rank position IS the magnitude signal.
"""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Protocol

MODEL_ID = "google/cellgemma-e4b"
TOP_K_GENES = 1000  # the docs specify top 1,000 for both Source and Mean Global

# VERIFY(1): the docs quote the preamble in four pieces. Joined with single
# spaces here. Confirm the exact separators in the card's own build_prompt
# before a production run -- it is a fixed string and must not be reworded.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
    "to the perturbation under the stated experimental conditions. "
    "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
    "and you need to predict the residual from that mean to the true final expression."
)

CHAT_WRAP = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------
def drug_block(name: str, smiles: str, concentration: str = "0.5 uM") -> str:
    """Perturbation metadata for a small molecule.

    Concentration needs explicit units. For cytokines, write the gene name plus
    its kg_sentences.json sentence instead; for knockdowns use
    'Gene knockdown:' plus that sentence. Combinations: stack the blocks.
    """
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {concentration}"


def build_prompt(perturbation: str, source_genes: str, mean_global_genes: str) -> str:
    """Assemble in the documented order, sections separated by blank lines.

    1 preamble  2 perturbation metadata  3 Source:  4 Mean Global prediction:
    5 'Target: ' as the final line with nothing after it.
    """
    return "\n\n".join(
        [
            PREAMBLE,
            perturbation,
            f"Source: {source_genes}",
            f"Mean Global prediction: {mean_global_genes}",
            "Target: ",
        ]
    )


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------
TOKEN_RE = re.compile(r"([+-])([A-Za-z0-9][A-Za-z0-9._-]{0,20})")


def parse_response(text: str, genes_of_interest, decay: float = 0.004) -> Dict[str, float]:
    """`+GENE -GENE ...` ranked by magnitude -> signed score per gene.

    Without the ExpressionDecoder we have ranks, not calibrated deltas, so
    magnitude is derived from rank position: first-listed genes carry the
    largest shift. exp(-decay * rank) gives a smooth 1.0 -> ~0.02 falloff over
    1,000 positions. A gene the model does not list scores 0 -- meaning 'no
    predicted residual', which is the correct reading.

    For calibrated log-fold changes, run stage 2 (ExpressionDecoder, matched to
    your assay: `tahoe` for drugs, `k562` for CRISPR) and use its deltas here
    instead.
    """
    import math

    wanted = set(genes_of_interest)
    out: Dict[str, float] = {g: 0.0 for g in wanted}
    for rank, (sign, gene) in enumerate(TOKEN_RE.findall(text)):
        if gene in wanted and out[gene] == 0.0:
            out[gene] = (1.0 if sign == "+" else -1.0) * math.exp(-decay * rank)
    return out


# --------------------------------------------------------------------------
class Backend(Protocol):
    def predict_batch(
        self,
        sources: List[str],
        mean_globals: List[str],
        perturbations: List[dict],
        genes_of_interest: List[str],
        metas: List[dict] | None = None,
    ) -> List[Dict[str, float]]: ...


class MockBackend:
    """Deterministic pseudo-predictions -- develop and test with no GPU.

    NOT biology. It exists so scoring, the API, the UI and the validation
    harness can be exercised on a laptop.
    """

    def __init__(self, planted: Dict[tuple, float] | None = None, conditional: bool = True):
        self.planted = planted or {}
        self.conditional = conditional

    @staticmethod
    def _h(*parts: str) -> float:
        d = hashlib.sha256("|".join(parts).encode()).digest()
        return (int.from_bytes(d[:4], "big") / 0xFFFFFFFF) * 2 - 1

    def predict_batch(self, sources, mean_globals, perturbations, genes_of_interest, metas=None):
        out = []
        metas = metas or [{} for _ in sources]
        for pert, meta in zip(perturbations, metas):
            comp = pert["name"]
            arm = str(meta.get("arm", "neu"))
            line = str(meta.get("cell_line", "x"))
            res = {}
            for gene in genes_of_interest:
                v = self._h(comp, gene, line) * 0.4
                planted = self.planted.get((comp, gene))
                if planted is not None and (arm == "pos" or not self.conditional):
                    v += planted
                res[gene] = round(v, 4)
            out.append(res)
        return out


class CellGemmaBackend:
    """Real inference.

    n_samples > 1 matters: the documented sampling is stochastic
    (do_sample=True, temperature 0.7), so a single generation per compound is a
    draw, not an estimate. Averaging a few draws is the cheapest accuracy you
    will ever buy on this project.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        four_bit: bool = False,
        max_new_tokens: int = 8192,
        n_samples: int = 3,
        temperature: float = 0.7,
        top_k: int = 64,
        top_p: float = 0.95,
    ):
        self.max_new_tokens = max_new_tokens
        self.n_samples = n_samples
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.mode = None

        try:
            from vllm import LLM, SamplingParams  # type: ignore

            self.llm = LLM(model=model_id, dtype="bfloat16", trust_remote_code=True)
            self.sp = SamplingParams(
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_tokens=max_new_tokens,
                n=n_samples,
                stop=["<turn|>"],
            )
            self.mode = "vllm"
        except Exception:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            kw = {"trust_remote_code": True, "device_map": "auto"}
            if four_bit:
                from transformers import BitsAndBytesConfig  # type: ignore

                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
                )
            else:
                kw["torch_dtype"] = torch.bfloat16
            self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
            # VERIFY(2): stop on BOTH eos and the <turn|> token, per the docs.
            turn_id = self.tok.convert_tokens_to_ids("<turn|>")
            self.eos_ids = [self.tok.eos_token_id]
            if turn_id is not None and turn_id >= 0:
                self.eos_ids.append(turn_id)
            self.mode = "transformers"

    def _wrap(self, prompt: str) -> str:
        return CHAT_WRAP.format(prompt=prompt)

    def predict_batch(self, sources, mean_globals, perturbations, genes_of_interest, metas=None):
        prompts = [
            self._wrap(build_prompt(self._pert_text(p), s, m))
            for s, m, p in zip(sources, mean_globals, perturbations)
        ]

        if self.mode == "vllm":
            outs = self.llm.generate(prompts, self.sp)
            return [
                self._average([c.text for c in o.outputs], genes_of_interest) for o in outs
            ]

        results = []
        for pr in prompts:
            ids = self.tok(pr, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            texts = []
            for _ in range(self.n_samples):
                gen = self.model.generate(
                    **ids,
                    do_sample=True,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    max_new_tokens=self.max_new_tokens,
                    eos_token_id=self.eos_ids,
                )
                texts.append(
                    self.tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
                )
            results.append(self._average(texts, genes_of_interest))
        return results

    @staticmethod
    def _pert_text(p: dict) -> str:
        if p.get("raw"):  # pre-built block (cytokine, knockdown, combination)
            return p["raw"]
        return drug_block(p["name"], p.get("smiles", ""), p.get("concentration", "0.5 uM"))

    @staticmethod
    def _average(texts, genes_of_interest) -> Dict[str, float]:
        parsed = [parse_response(t, genes_of_interest) for t in texts]
        if not parsed:
            return {g: 0.0 for g in genes_of_interest}
        return {
            g: round(sum(p[g] for p in parsed) / len(parsed), 5) for g in genes_of_interest
        }


def get_backend(name: str, **kw) -> Backend:
    if name == "mock":
        return MockBackend(**kw)
    if name == "cellgemma":
        return CellGemmaBackend(**kw)
    raise ValueError(f"unknown backend: {name}")
