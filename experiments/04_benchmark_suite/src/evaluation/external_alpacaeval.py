"""AlpacaEval 2.0 head-to-head, as in the paper: FineInstructions arm vs each baseline arm.

Runs the official `alpaca_eval` package (length-controlled win rate) with the baseline
arm's outputs as the reference. Needs its own venv, because alpaca_eval pins versions
that conflict with the training stack:

    python3 -m venv .venv-alpaca && .venv-alpaca/bin/pip install alpaca-eval "setuptools<81"
    .venv-alpaca/bin/python src/evaluation/external_alpacaeval.py \\
        --model arm_b_sft_from_scratch --baselines arm_a_pretrain arm_c_pretrain_then_sft

Judge: the official weighted_alpaca_eval_gpt4_turbo prompt and logprob scoring with the model
set to gpt-4o-2024-11-20, since OpenAI retired the paper's gpt-4-turbo
(src/evaluation/alpaca_configs/).
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "alpaca_configs", "weighted_alpaca_eval_gpt-4o-2024-11-20", "configs.yaml")


def outputs(gen, label):
    return [dict(instruction=it["instruction"], output=g["text"], generator=label, dataset=it["dataset"])
            for it, g in zip(gen["items"], gen["models"][label]["generations"])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="arm_b_sft_from_scratch", help="the arm whose win rate is reported")
    p.add_argument("--baselines", nargs="+", default=["arm_a_pretrain", "arm_c_pretrain_then_sft"])
    p.add_argument("--annotators-config", default=CONFIG)
    p.add_argument("--dir", default="results/external")
    p.add_argument("--max-instances", type=int, default=None, help="pilot / cost check")
    a = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY") and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENAI_API_KEY="):
                os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
    from alpaca_eval import evaluate

    gen = json.load(open(f"{a.dir}/generations_alpacaeval.json"))
    suffix = "" if a.max_instances is None else f"_pilot{a.max_instances}"
    out_path = f"{a.dir}/alpacaeval{suffix}.json"
    report = json.load(open(out_path)) if os.path.exists(out_path) else {}
    report.update(judge=os.path.basename(os.path.dirname(a.annotators_config)), model=a.model)
    report.setdefault("vs", {})
    for base in a.baselines:
        run_dir = f"{a.dir}/alpacaeval_{a.model}_vs_{base}{suffix}"
        os.makedirs(run_dir, exist_ok=True)
        print(f"== {a.model} vs {base} ==", flush=True)
        board, ann = evaluate(model_outputs=outputs(gen, a.model), reference_outputs=outputs(gen, base),
                              annotators_config=a.annotators_config, name=a.model,
                              output_path=run_dir, precomputed_leaderboard=None,
                              is_return_instead_of_print=True, max_instances=a.max_instances,
                              caching_path=f"{run_dir}/annotations_cache.json")
        row = board.loc[a.model].to_dict()
        n = row["n_total"]
        # paper's "delta win margin": wins minus losses (draws count for neither)
        row["win_margin"] = 100 * (row["n_wins"] - row["n_wins_base"]) / n
        row = {k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()}
        report["vs"][base] = row
        print(json.dumps({k: row[k] for k in ["length_controlled_winrate", "win_rate", "standard_error",
                                              "win_margin", "n_wins", "n_wins_base", "n_draws", "n_total"]
                          if k in row}), flush=True)
        json.dump(report, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
