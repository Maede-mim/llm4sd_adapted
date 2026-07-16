"""
summarize_rules.py — Summarize inference responses via LLM API (no tiktoken dependency on gpt-4-turbo).
Windows-compatible.
"""
import argparse, os, time
from pathlib import Path
from llm_client import LLMClient, LLMConfig

SUMMARIZE_PROMPT = (
    "Please extract and summarise rules to the following format "
    "(you can exclude duplicate rules):\n"
    "Rule X: .....\nRule X+1: .......\n"
    "----------Please Summarise Based on the Context Below--------------\n"
    "{instruction}"
)

CHARS_PER_CHUNK = 12000   # conservative estimate (~3 000 tokens)

def load_rule_file(path: str):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    parts = content.split("\n\n================================\n\n")
    print(f"[summarize] Loaded {len(parts)-1} response blocks from {path}")
    return [p.strip() for p in parts if p.strip()]

def chunk_rules(rules, max_chars=CHARS_PER_CHUNK):
    chunks, current, cur_len = [], [], 0
    for rule in rules:
        if cur_len + len(rule) > max_chars and current:
            chunks.append(current)
            current, cur_len = [], 0
        current.append(rule)
        cur_len += len(rule) + 1
    if current:
        chunks.append(current)
    return chunks

def main(args, client: LLMClient):
    task_name  = f"{args.dataset}_{args.subtask}" if args.subtask else args.dataset
    in_name    = f"{args.input_model_folder}_{task_name}_dk_response_sample_{args.list_num}.txt"
    in_path    = Path(args.input_folder) / args.input_model_folder / args.dataset / in_name

    rules = load_rule_file(str(in_path))
    chunks = chunk_rules(rules)
    print(f"[summarize] {len(chunks)} chunk(s) to summarize")

    all_lines = []
    for i, chunk in enumerate(chunks):
        body    = "\n".join(chunk)
        prompt  = SUMMARIZE_PROMPT.format(instruction=body)
        print(f"[summarize] Chunk {i+1}/{len(chunks)} → querying ...")
        resp = client.chat(prompt, max_tokens=client.config.summarize_max_tokens)
        all_lines.extend(resp.split("\n"))

    out_folder = Path(args.output_folder) / args.input_model_folder / args.dataset
    out_folder.mkdir(parents=True, exist_ok=True)
    stem       = in_name.replace(".txt", "")
    out_file   = out_folder / f"{stem}_summarized_rules.txt"

    with open(out_file, "w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")
    print(f"[summarize] Saved → {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder",       type=str, default="inference_model_response")
    parser.add_argument("--input_model_folder", type=str, default="gpt-4o-mini")
    parser.add_argument("--dataset",            type=str, default="bbbp")
    parser.add_argument("--subtask",            type=str, default="")
    parser.add_argument("--list_num",           type=int, default=30)
    parser.add_argument("--output_folder",      type=str, default="summarized_inference_rules")
    parser.add_argument("--api_key",            type=str, default="")
    parser.add_argument("--base_url",           type=str, default="https://api.gapgpt.app/v1")
    parser.add_argument("--model",              type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    client  = LLMClient(LLMConfig(api_key=api_key, base_url=args.base_url, model=args.model))
    main(args, client)
