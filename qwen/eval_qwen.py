"""Long-context perplexity: no scaling vs PI vs NTK vs YaRN on a real small model.

Default model is TinyLlama-1.1B, trained on 2048 tokens, so 4k/8k/16k really are 2x/4x/8x beyond
training and fit a free Colab T4 (fp16, memory-efficient SDPA). Qwen2.5-0.5B (trained on 32k) also
works (--model Qwen/Qwen2.5-0.5B --trained-ctx 32768) but needs >32k tokens and a bigger GPU.

Usage (Colab T4):  python qwen/eval_qwen.py
Writes results/qwen/results.json, results.md and perplexity_vs_length.png.
"""
import argparse, json, math, random
from pathlib import Path

import numpy as np
import torch

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
DEFAULT_TRAINED_CTX = 2048
OUT = Path(__file__).resolve().parent.parent / "results" / "qwen"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_tokens(tok, n_needed):
    from datasets import load_dataset
    # Concatenate wikitext-103 test+validation+train docs until we have enough tokens.
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    if len(ids) < n_needed:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        text += "\n" + "\n".join(t for t in ds["text"] if t.strip())
        ids = tok(text, return_tensors="pt").input_ids[0]
    return ids


def load_model(model_name, trained_ctx, method, factor, device):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_name)
    if method != "none":
        # "pi" = HF "linear", "ntk" = HF "dynamic" is NOT the same; static NTK is emulated by
        # raising rope_theta with the NTK-aware formula (dim/(dim-2) exponent), like the repo's ntk.
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        theta = getattr(cfg, "rope_theta", None) or getattr(cfg, "rope_parameters", {}).get("rope_theta", 10000.0)
        params = {"rope_theta": theta}
        if method == "pi":
            params.update(rope_type="linear", factor=float(factor))
        elif method == "ntk":
            params.update(rope_type="default", rope_theta=theta * factor ** (head_dim / (head_dim - 2)))
        elif method == "yarn":
            params.update(rope_type="yarn", factor=float(factor),
                          original_max_position_embeddings=trained_ctx)
        if hasattr(cfg, "rope_parameters"):
            cfg.rope_parameters = params
        else:
            cfg.rope_theta = params["rope_theta"]
            cfg.rope_scaling = {k: v for k, v in params.items() if k != "rope_theta"} or None
            if method == "ntk":
                cfg.rope_scaling = None
        cfg.max_position_embeddings = int(trained_ctx * max(factor, 1))
    model = AutoModelForCausalLM.from_pretrained(model_name, config=cfg, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                                                 attn_implementation="sdpa").to(device).eval()
    return model


@torch.no_grad()
def window_nll(model, ids, device, chunk=2048):
    """Mean next-token NLL over one window; lm_head applied in chunks so 32k x 151k logits never exist at once."""
    ids = ids.unsqueeze(0).to(device)
    h = model.model(input_ids=ids).last_hidden_state[0, :-1]
    tgt = ids[0, 1:]
    total = 0.0
    for i in range(0, h.shape[0], chunk):
        logits = model.lm_head(h[i:i + chunk]).float()
        total += torch.nn.functional.cross_entropy(logits, tgt[i:i + chunk], reduction="sum").item()
    return total / tgt.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    ap.add_argument("--factors", type=float, nargs="+", default=[2, 4, 8])
    ap.add_argument("--windows", type=int, default=4, help="windows per length")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--trained-ctx", type=int, default=DEFAULT_TRAINED_CTX)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = load_tokens(tok, max(a.lengths) * a.windows)
    print(f"{len(ids)} tokens available")
    rows = []
    configs = [("none", 1)] + [(m, f) for f in a.factors for m in ("pi", "ntk", "yarn")]
    for method, factor in configs:
        model = load_model(a.model, a.trained_ctx, method, factor, device)
        for L in a.lengths:
            n = min(a.windows, len(ids) // L)
            if n == 0:
                continue
            nll = np.mean([window_nll(model, ids[i * L:(i + 1) * L], device) for i in range(n)])
            ppl = math.exp(nll)
            rows.append(dict(method=method, factor=factor, length=L, windows=n, ppl=ppl))
            print(f"{method:5s} x{factor:<3g} len {L:6d}  ppl {ppl:8.3f}  ({n} windows)", flush=True)
        del model; torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    write_report(rows, a.lengths, a.trained_ctx)


def write_report(rows, lengths, trained_ctx):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = sorted({(r["method"], r["factor"]) for r in rows}, key=lambda x: (x[1], x[0]))
    md = ["| Method | factor | " + " | ".join(str(L) for L in lengths) + " |", "| --- | ---: |" + " ---: |" * len(lengths)]
    facs = sorted({f for _, f in labels if f > 1})
    fig, axes = plt.subplots(1, len(facs), figsize=(5.5 * len(facs), 4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, fac in zip(axes, facs):
        for m, f in labels:
            if f not in (1, fac):
                continue
            pts = sorted((r["length"], r["ppl"]) for r in rows if r["method"] == m and r["factor"] == f)
            ax.plot(*zip(*pts), marker="o", label=m)
        ax.axvline(trained_ctx, color="grey", ls="--", lw=1)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"scaling factor {fac:g}")
        ax.set_xlabel("tokens"); ax.legend()
    axes[0].set_ylabel("perplexity (lower is better)")
    fig.tight_layout(); fig.savefig(OUT / "perplexity_vs_length.png", dpi=150)
    for m, f in labels:
        d = {r["length"]: r["ppl"] for r in rows if r["method"] == m and r["factor"] == f}
        md.append(f"| {m} | {f:g} | " + " | ".join(f"{d[L]:.2f}" if L in d else "-" for L in lengths) + " |")
    (OUT / "results.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
