"""
synthesize.py — Knowledge Synthesis from Scientific Literature (API version)
Enforces concise Rule 1/2/3 format matching galactica-style output.
Windows-compatible.
"""
import argparse, os, json, time, sys
from pathlib import Path
from llm_client import LLMClient, LLMConfig

# Force UTF-8 stdout on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SYNTHESIZE_SYSTEM_PROMPT = """\
You are a chemistry expert generating molecular property rules from scientific knowledge.

STRICT OUTPUT FORMAT — follow exactly, no exceptions:
- Output exactly the number of rules requested (typically 20-30).
- Number each rule: Rule 1: ..., Rule 2: ..., etc.
- Each rule must start with "Calculate..." and be a single short sentence (under 20 words).
- Do NOT use markdown headers (no ###, no **, no bullet points).
- Do NOT add explanations, summaries, or commentary between rules.
- Do NOT add a preamble or closing statement.

Example of correct format:
Rule 1: Calculate the number of hydrogen bond donors in the molecule.
Rule 2: Calculate the molecular weight and check if it exceeds 500 Da.
Rule 3: Calculate the number of aromatic rings present.\
"""

def get_synthesize_prompt(args):
    prompt_file = Path(args.input_folder) / args.input_file
    with open(prompt_file, "r", encoding="utf-8") as f:
        prompt_dict = json.load(f)

    dataset_key = args.dataset + "_big"
    print(f"Extracting [{dataset_key}] prompt ...")

    task_list, pk_prompt_list = [], []
    if not args.subtask:
        task_list.append(args.dataset)
        pk_prompt_list.append(prompt_dict[dataset_key])
    else:
        task_list.append(f"{args.dataset}_{args.subtask}")
        pk_prompt_list.append(prompt_dict[dataset_key][args.subtask])
    return task_list, pk_prompt_list

def main(args, client: LLMClient):
    task_list, pk_prompt_list = get_synthesize_prompt(args)
    response_list = []
    for i, pk_prompt in enumerate(pk_prompt_list):
        print(f"[synthesize] Querying for: {task_list[i]} ...")
        response = client.chat(
            pk_prompt,
            system=SYNTHESIZE_SYSTEM_PROMPT,
            max_tokens=800,   # 30 short rules fit well within 800 tokens
        )
        safe = response[:300].encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
        print(safe, "...\n")
        response_list.append(response)

    out_folder = Path(args.output_folder) / args.model / args.dataset
    out_folder.mkdir(parents=True, exist_ok=True)
    subtask_name = f"_{args.subtask}" if args.subtask else ""
    out_file = out_folder / f"{args.model}{subtask_name}_pk_response.txt"

    with open(out_file, "w", encoding="utf-8") as f:
        for i in range(len(task_list)):
            f.write(f"task name: {task_list[i]}\n")
            f.write("Response from model:\n")
            f.write(response_list[i])
            f.write("\n\n================================\n\n")
    print(f"[synthesize] Saved -> {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",       type=str, default="bbbp")
    parser.add_argument("--subtask",       type=str, default="")
    parser.add_argument("--model",         type=str, default="gpt-4o-mini")
    parser.add_argument("--input_folder",  type=str, default="prompt_file")
    parser.add_argument("--input_file",    type=str, default="synthesize_prompt.json")
    parser.add_argument("--output_folder", type=str, default="synthesize_model_response")
    parser.add_argument("--api_key",       type=str, default="")
    parser.add_argument("--base_url",      type=str, default="https://api.gapgpt.app/v1")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    cfg = LLMConfig(api_key=api_key, base_url=args.base_url, model=args.model)
    client = LLMClient(cfg)

    t0 = time.time()
    main(args, client)
    print(f"Elapsed: {time.time()-t0:.1f}s")
