"""Inference backends.

The whole product depends on ONE contract:

    predict(source, mean_global, perturbation) -> {gene_symbol: signed_shift}

where signed_shift > 0 means the gene is predicted to rise relative to the
dataset-wide mean response.

STATUS: VERIFIED against the official model card
(huggingface.co/google/cellgemma-e4b, README.md "Getting Started").
The preamble, section order, separators, chat wrap, sampling parameters and
output parsing below all match Google's reference implementation exactly.
tests/test_prompt.py asserts this and will fail if anyone "tidies" it.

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
from typing import Dict, List, Protocol

MODEL_ID = "google/cellgemma-e4b"
TOP_K_GENES = 1000  # the docs specify top 1,000 for both Source and Mean Global

# Verified character-for-character against the model card. Do NOT reword:
# CellGemma was trained on a fixed template and changes degrade predictions.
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
    """Assemble exactly as the model card does.

    Note the separators: blank lines between the first four sections, but a
    SINGLE newline before "Target: ". That asymmetry is in Google's reference
    build_prompt and is not a typo -- the model was trained on it.
    """
    return (
        f"{PREAMBLE}\n\n{perturbation}\n\n"
        f"Source: {source_genes}\n\n"
        f"Mean Global prediction: {mean_global_genes}\n"
        "Target: "
    )


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------
def parse_response(text: str, genes_of_interest, decay: float = 0.004) -> Dict[str, float]:
    """`+GENE -GENE ...` -> signed score per gene, matching the card's parser.

    The card splits on whitespace and keeps tokens that START with + or -,
    uppercased, discarding anything not in the gene list. A looser regex over
    the whole string would match inside ordinary text -- "1.5-fold" would
    yield a downregulated gene called FOLD.

    Rank is counted WITHIN each direction, as the official decoder features
    do (rank, len(up), len(down) per list), not across the combined output.
    Magnitude decays with rank: earlier genes carry larger residual changes.

    For calibrated log-fold changes rather than rank proxies, run the
    ExpressionDecoder (see scripts/train_decoder.py).
    """
    import math

    wanted = {g.upper() for g in genes_of_interest}
    out: Dict[str, float] = {g: 0.0 for g in genes_of_interest}
    upper_to_orig = {g.upper(): g for g in genes_of_interest}

    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]

    for sign, lst in ((1.0, up), (-1.0, down)):
        rank = 0
        for g in lst:
            if g not in wanted:
                continue
            key = upper_to_orig[g]
            if out[key] == 0.0:
                out[key] = sign * math.exp(-decay * rank)
            rank += 1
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


def pick_dtype():
    """ALWAYS bfloat16. fp16 silently destroys this model.

    Measured, the hard way: fp16 compute on a T4 crashes inside
    torch.multinomial with a CUDA device-side assert. multinomial asserts
    when its probabilities contain NaN or inf. Gemma-family models were
    trained in bf16 and carry activation magnitudes that OVERFLOW fp16
    (max 65504), so the logits go to inf and softmax yields NaN. This is a
    Gemma property, not a T4 bug, and it is not fixable by clamping.

    On pre-Ampere cards (T4 capability 7.5, P100 6.0) bf16 is emulated and
    therefore slower -- but correct, which beats fast and wrong. The real
    throughput levers there are the token cap and batching, not the dtype:
    the smoke test's 1184 s was ~8192 generated tokens at ~6.9 tok/s, so
    capping output cuts it almost proportionally.
    """
    import torch

    native = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16, ("native bf16" if native else
                            "bf16 (emulated on pre-Ampere; required -- fp16 gives NaN)")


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
        # Measured on a Colab T4 (16GB), 4-bit, 2026-12-04 — see benchmarks/t4.md.
        # The card's default is 8192, but that is ~22 min/prompt on a T4.
        # 256 tokens returns ~128 ranked genes at 47.1 s/prompt; 128 tokens
        # returns only ~64 genes, which risks dropping the target from the list.
        max_new_tokens: int = 256,
        n_samples: int = 3,
        temperature: float = 0.7,
        top_k: int = 64,
        top_p: float = 0.95,
        # Batching OOMs on a T4: a 4234-token prompt x4 blows the KV cache
        # with only ~5.9GB free after the 9.6GB 4-bit model. Raise on A100/L4.
        batch_size: int = 1,
    ):
        self.batch_size = batch_size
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
            # LEFT padding is mandatory for batched decoder-only generation:
            # right padding puts pad tokens between the prompt and the first
            # generated token, and the output is garbage.
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
            # Stop on BOTH eos and <turn|>, as the card's generate() does.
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

        # Batched generation. At batch 1 a GPU spends most of its time moving
        # weights, not computing, so throughput scales almost linearly with
        # batch size until memory runs out. This is the single biggest win
        # available on a slow card.
        results = []
        bs = max(1, self.batch_size)
        for i in range(0, len(prompts), bs):
            chunk = prompts[i : i + bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            per_prompt: list[list[str]] = [[] for _ in chunk]
            for _ in range(self.n_samples):
                gen = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tok.pad_token_id,
                    eos_token_id=self.eos_ids,
                )
                start = enc["input_ids"].shape[1]
                for j, row in enumerate(gen):
                    per_prompt[j].append(
                        self.tok.decode(row[start:], skip_special_tokens=True)
                    )
            results.extend(self._average(t, genes_of_interest) for t in per_prompt)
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
