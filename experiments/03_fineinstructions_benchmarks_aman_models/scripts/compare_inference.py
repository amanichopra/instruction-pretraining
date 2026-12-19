"""Side-by-side inference on Aman's raw_135m and sft_low_135m.

Each model gets the template the paper's protocol gives it (FineInstructions §4.3, the same as
experiment 03b): raw  -> "Instruction: {prompt}\\n\\nAnswer: "
         sft_low -> ChatML "<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"
--template instruction|chatml puts both models on one template instead.
Decoding is greedy, the same as the benchmarks.

  python3 scripts/compare_inference.py                          # built-in sample prompts
  python3 scripts/compare_inference.py -p "What is the capital of France?"
  python3 scripts/compare_inference.py --interactive
  MODELS_DIR=/path/with/raw_135m,sft_low_135m python3 scripts/compare_inference.py --device cpu
"""
import argparse, os, sys, textwrap
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from external_generate import TEMPLATES, cut_answer  # noqa: E402  (same templates as the benchmarks)

MODELS_DIR = os.environ.get(
    "MODELS_DIR", os.path.join(HERE, "../../../../scratch/aman_models"))
NATIVE = {"raw": "instruction", "sft_low": "chatml"}
SAMPLES = [
    "What is the capital of France?",
    "Explain why the sky is blue in two sentences.",
    "Give me three tips for staying focused while studying.",
    "Write a short poem about the ocean.",
    "If I have 3 apples and buy 5 more, how many apples do I have?",
    "Translate 'Good morning, how are you?' into Spanish.",
]


def load(name, device):
    path = os.path.join(MODELS_DIR, f"{name}_135m")
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return tok, model


@torch.no_grad()
def answer(tok, model, prompt, template, max_new_tokens, device):
    pre, mid = TEMPLATES[template]
    enc = tok(pre + prompt + mid, return_tensors="pt", add_special_tokens=False).to(device)
    stops = [tok.eos_token_id] + [t for t in [tok.convert_tokens_to_ids("<|im_end|>")]
                                  if t is not None and t != tok.unk_token_id]
    # use_cache=True: the exported generation_config sets it False, which is ~5-10x slower
    g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                       repetition_penalty=None, pad_token_id=tok.eos_token_id, eos_token_id=stops)
    return cut_answer(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--prompt", action="append", help="repeatable; default: built-in samples")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--template", choices=["native", *TEMPLATES], default="native")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    models = {n: load(n, a.device) for n in NATIVE}
    tmpl = {n: (NATIVE[n] if a.template == "native" else a.template) for n in NATIVE}

    def run(prompt):
        print("=" * 100 + f"\nPROMPT: {prompt}")
        for n, (tok, model) in models.items():
            out = answer(tok, model, prompt, tmpl[n], a.max_new_tokens, a.device)
            print(f"\n--- {n} [{tmpl[n]}] ---")
            print(textwrap.fill(out, 100, replace_whitespace=False) if out else "(empty)")
        print()

    if a.interactive:
        while True:
            try:
                q = input("prompt> ").strip()
            except EOFError:
                break
            if q:
                run(q)
    else:
        for q in a.prompt or SAMPLES:
            run(q)


if __name__ == "__main__":
    main()
