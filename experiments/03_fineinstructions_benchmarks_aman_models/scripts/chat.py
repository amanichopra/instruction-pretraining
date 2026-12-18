#!/usr/bin/env python3
"""Try Aman's 135M models by hand.

Each model is prompted in its own format, as in experiment 03b (the paper's protocol):
  raw      -> "Instruction: {prompt}\n\nAnswer: "
  sft_low  -> ChatML  "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

  python chat.py                       # interactive: type a prompt, both models answer
  python chat.py -p "What is DNA?"     # one prompt, both models
  python chat.py -m sft_low -p "..."   # one model only
  python chat.py --sample              # temperature 0.7 / top-p 0.9 instead of greedy
"""
import argparse, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "raw": ("raw_135m", "Instruction: {p}\n\nAnswer: "),
    "sft_low": ("sft_low_135m", "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"),
}
STOPS = ["<|im_end|>", "<|im_start|>", "<|endoftext|>", "\nInstruction:"]


def load(name):
    path = os.path.join(HERE, MODELS[name][0])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
    return tok, model


@torch.no_grad()
def answer(name, tok, model, prompt, max_new, sample):
    text = MODELS[name][1].format(p=prompt)
    ids = tok(text, return_tensors="pt").to(model.device)
    kw = dict(do_sample=True, temperature=0.7, top_p=0.9) if sample else dict(do_sample=False)
    out = model.generate(**ids, max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
                         repetition_penalty=1.0, **kw)
    s = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
    for m in STOPS:
        s = s.split(m)[0]
    return s.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--prompt")
    ap.add_argument("-m", "--model", choices=["raw", "sft_low", "both"], default="both")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=256)
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    names = ["raw", "sft_low"] if a.model == "both" else [a.model]
    loaded = {n: load(n) for n in names}

    def run(prompt):
        for n in names:
            print(f"\n=== {n} ===\n{answer(n, *loaded[n], prompt, a.max_new_tokens, a.sample)}")
        print()

    if a.prompt:
        run(a.prompt)
        return
    print("Type a prompt (Ctrl-D to quit).")
    while True:
        try:
            p = input("> ").strip()
        except EOFError:
            break
        if p:
            run(p)


if __name__ == "__main__":
    sys.exit(main())
