"""
inference.py — Knowledge Inference from Data (API version)
Instructs the model to produce concise Rule 1/2/3 format matching galactica output.
Windows-compatible.
"""
import argparse, os, json, random, sys
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from llm_client import LLMClient, LLMConfig

# Force UTF-8 stdout on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ── System prompt: enforces the exact galactica-style output format ──────────
INFERENCE_SYSTEM_PROMPT = """\
You are a chemistry expert analyzing molecular SMILES strings and their activity labels.

STRICT OUTPUT FORMAT — follow exactly, no exceptions:
- Output exactly 3 rules, numbered Rule 1, Rule 2, Rule 3.
- Each rule must be a single short paragraph (2-4 sentences maximum).
- Start each rule with "Rule X: If [structural/property condition], then [prediction]."
- Do NOT use markdown headers (no ###, no **, no bullet points).
- Do NOT include a summary section.
- Do NOT repeat or restate the SMILES strings in your answer.
- Do NOT explain your reasoning steps or methodology.
- Total response must be under 200 words.

Example of correct format:
Rule 1: If the molecule contains a sulfonamide group (-SO2NH-), it may have adverse effects. This rule applies to molecules labeled as 1.
Rule 2: If the molecular structure contains a heterocyclic ring with nitrogen atoms, it may contribute to adverse effects. This pattern appears in several label-1 molecules.
Rule 3: If the molecule has multiple aromatic rings connected by conjugated double bonds, it may increase membrane permeability and cause adverse effects.\
"""

# ── helpers ──────────────────────────────────────────────────────

def load_dataset(file_path: str):
    df = pd.read_csv(file_path)
    rows = df.iloc[:].to_string(index=False, header=False).split("\n")
    return [r.strip() for r in rows]

def get_inference_prompt(args):
    prompt_file = Path(args.prompt_folder) / args.prompt_file
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt_dict = json.load(f)
    if args.dataset in prompt_dict and not args.subtask:
        return prompt_dict[args.dataset]
    elif args.subtask:
        return prompt_dict[args.dataset][args.subtask]
    raise NotImplementedError(f"No prompt for {args.dataset} {args.subtask}")

def build_sublists(smile_list, list_num, max_per_sublist=40):
    """Split SMILES list into list_num random sublists."""
    sublists = []
    for _ in range(list_num):
        sample_size = min(max_per_sublist, len(smile_list))
        sublists.append(random.sample(smile_list, sample_size))
    return sublists

# ── main ─────────────────────────────────────────────────────────

def main(args, client: LLMClient):
    qm9_subtasks = {"alpha","c_v","Delta_epsilon","epsilon_HOMO","epsilon_LUMO",
                    "G","H","mu","R^2","U_0","U","ZPVE"}
    if args.dataset in qm9_subtasks:
        file_folder = Path(args.input_folder) / "qm9"
    else:
        file_folder = Path(args.input_folder) / args.dataset

    train_file = args.subtask + "_train.csv" if args.subtask else args.dataset + "_train.csv"
    smile_list = load_dataset(str(file_folder / train_file))

    dk_prompt = get_inference_prompt(args)
    sublists  = build_sublists(smile_list, args.list_num)
    print(f"[inference] {len(sublists)} sublists, ~{len(sublists[0])} molecules each")

    if args.dataset in qm9_subtasks:
        out_folder = Path(args.output_folder) / args.model / "qm9"
        out_name   = f"{args.model}_qm9_{args.dataset}_dk_response_sample_{args.list_num}.txt"
    elif args.subtask:
        out_folder = Path(args.output_folder) / args.model / args.dataset
        out_name   = f"{args.model}_{args.dataset}_{args.subtask}_dk_response_sample_{args.list_num}.txt"
    else:
        out_folder = Path(args.output_folder) / args.model / args.dataset
        out_name   = f"{args.model}_{args.dataset}_dk_response_sample_{args.list_num}.txt"

    out_folder.mkdir(parents=True, exist_ok=True)
    out_file = out_folder / out_name

    with open(out_file, "w", encoding="utf-8") as f:
        for sublist in tqdm(sublists, desc="inference"):
            user_msg = dk_prompt + "\n" + "\n".join(sublist)
            response = client.chat(
                user_msg,
                system=INFERENCE_SYSTEM_PROMPT,
                max_tokens=400,   # tight cap — 3 short rules fit easily in 400 tokens
            )
            f.write(response)
            f.write("\n\n================================\n\n")

    print(f"[inference] Saved -> {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_folder",  type=str, default="prompt_file")
    parser.add_argument("--prompt_file",    type=str, default="inference_prompt.json")
    parser.add_argument("--input_folder",   type=str, default="scaffold_datasets")
    parser.add_argument("--output_folder",  type=str, default="inference_model_response")
    parser.add_argument("--dataset",        type=str, default="bbbp")
    parser.add_argument("--subtask",        type=str, default="")
    parser.add_argument("--list_num",       type=int, default=30)
    parser.add_argument("--model",          type=str, default="gpt-4o-mini")
    parser.add_argument("--api_key",        type=str, default="")
    parser.add_argument("--base_url",       type=str, default="https://api.gapgpt.app/v1")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    client  = LLMClient(LLMConfig(api_key=api_key, base_url=args.base_url, model=args.model))
    main(args, client)
