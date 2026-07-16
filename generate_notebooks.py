"""
Generates run_<dataset>.ipynb notebooks for LLM4SD (API version).
Run this script once: python generate_notebooks.py
"""
import json, os

def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3","language": "python","name": "python3"},
                     "language_info": {"name": "python","version": "3.11.0"}},
        "cells": cells
    }

def md(src): return {"cell_type":"markdown","metadata":{},"source":src,"id":"md"}
def code(src, outputs=None):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":outputs or [],
            "source":src,"id":"code"}

# ─── dataset configs ───────────────────────────────────────────────────────────
DATASETS = {
    "bbbp":   {"subtasks":[""],"list_num":30,"metric":"ROC-AUC","task":"blood–brain barrier permeability","clf":True},
    "bace":   {"subtasks":[""],"list_num":30,"metric":"ROC-AUC","task":"BACE-1 inhibition","clf":True},
    "clintox":{"subtasks":[""],"list_num":30,"metric":"ROC-AUC","task":"clinical toxicity","clf":True},
    "hiv":    {"subtasks":[""],"list_num":30,"metric":"ROC-AUC","task":"HIV replication inhibition","clf":True},
    "esol":   {"subtasks":[""],"list_num":30,"metric":"RMSE",   "task":"aqueous solubility","clf":False},
    "freesolv":{"subtasks":[""],"list_num":30,"metric":"RMSE",  "task":"hydration free energy","clf":False},
    "lipophilicity":{"subtasks":[""],"list_num":30,"metric":"RMSE","task":"lipophilicity (logD)","clf":False},
    "tox21":  {"subtasks":["nr-ar","nr-ar-lbd","nr-ahr","nr-aromatase","nr-er","nr-er-lbd",
                            "nr-ppar-gamma","sr-are","sr-atad5","sr-hse","sr-mmp","sr-p53"],
               "list_num":30,"metric":"ROC-AUC","task":"Tox21 toxicity endpoints","clf":True},
    "sider":  {"subtasks":[
                "cardiac disorders",
                "neoplasms benign, malignant and unspecified (incl cysts and polyps)",
                "hepatobiliary disorders",
                "metabolism and nutrition disorders",
                "product issues",
                "eye disorders",
                "investigations",
                "musculoskeletal and connective tissue disorders",
                "gastrointestinal disorders",
                "social circumstances",
                "immune system disorders",
                "reproductive system and breast disorders",
                "general disorders and administration site conditions",
                "endocrine disorders",
                "surgical and medical procedures",
                "vascular disorders",
                "blood and lymphatic system disorders",
                "skin and subcutaneous tissue disorders",
                "congenital, familial and genetic disorders",
                "infections and infestations",
                "respiratory, thoracic and mediastinal disorders",
                "psychiatric disorders",
                "renal and urinary disorders",
                "pregnancy, puerperium and perinatal conditions",
                "ear and labyrinth disorders",
                "nervous system disorders",
                "injury, poisoning and procedural complications",
            ],
               "list_num":30,"metric":"ROC-AUC","task":"SIDER side-effect prediction","clf":True},
    "qm9":    {"subtasks":["alpha","c_v","Delta_epsilon","epsilon_HOMO","epsilon_LUMO",
                            "G","H","mu","R^2","U_0","U","ZPVE"],
               "list_num":50,"metric":"MAE","task":"QM9 quantum properties","clf":False},
}

def make_notebook(dataset, cfg):
    subtasks   = cfg["subtasks"]
    list_num   = cfg["list_num"]
    metric     = cfg["metric"]
    task_desc  = cfg["task"]
    multi      = len(subtasks) > 1 and subtasks[0] != ""
    first_sub  = subtasks[0] if multi else ""
    sub_list   = json.dumps(subtasks)

    cells = []

    # ── 1. Title ──────────────────────────────────────────────────
    cells.append(md(f"""# LLM4SD — {dataset.upper()} Pipeline
## Dataset: {task_desc}

**Paper:** *Large Language Models for Scientific Synthesis, Inference and Explanation*

This notebook runs the full LLM4SD pipeline for the **{dataset}** dataset using any
OpenAI-compatible API (GapGPT, OpenAI GPT-4o, etc.).

### Steps
1. Environment setup & API key  
2. Generate prompt files (`create_prompt.py`)  
3. Knowledge **synthesis** from literature (`synthesize.py`)  
4. Knowledge **inference** from data (`inference.py`)  
5. Summarize inference rules (`summarize_rules.py`)  
6. Code generation & evaluation (`code_gen_and_eval.py`)

> ⚠️ **Windows users:** Run cells sequentially. No bash required.
"""))

    # ── 2. Setup ──────────────────────────────────────────────────
    cells.append(md("## Cell 1 — Install dependencies"))
    cells.append(code("""\
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "openai>=1.0", "tqdm", "pandas", "scikit-learn",
    "rdkit", "mordred", "tiktoken"])
print("✅ Dependencies installed")
"""))

    # ── 3. API key ────────────────────────────────────────────────
    cells.append(md("## Cell 2 — API key & configuration"))
    cells.append(code(f"""\
import getpass, os, sys
from pathlib import Path

# ── Edit these ────────────────────────────────────────────
API_KEY  = getpass.getpass("Paste your API key (input hidden): ")
BASE_URL = "https://api.gapgpt.app/v1"   # change for OpenAI: "https://api.openai.com/v1"
MODEL    = "gpt-4o-mini"                  # e.g. "gpt-4o", "gpt-5"

DATASET  = "{dataset}"
SUBTASKS = {sub_list}
LIST_NUM = {list_num}                     # number of SMILES sublists for inference

# ── Paths — Windows-safe ──────────────────────────────────
PROJECT_DIR = Path.cwd()                  # notebook must be in the LLM4SD root folder
sys.path.insert(0, str(PROJECT_DIR))

os.environ["OPENAI_API_KEY"] = API_KEY
print(f"Project dir : {{PROJECT_DIR}}")
print(f"Model       : {{MODEL}}")
print(f"Endpoint    : {{BASE_URL}}")
"""))

    # ── 4. Import LLMClient ───────────────────────────────────────
    cells.append(md("## Cell 3 — Initialise LLM client"))
    cells.append(code("""\
from llm_client import LLMClient, LLMConfig

cfg    = LLMConfig(api_key=API_KEY, base_url=BASE_URL, model=MODEL)
client = LLMClient(cfg)

# Quick connectivity test
test_resp = client.chat("Reply with exactly: READY", max_tokens=10)
print("API response:", test_resp)
assert "READY" in test_resp.upper(), "API connectivity issue — check key/URL"
print("✅ API connection OK")
"""))

    # ── 5. Step 1: prompts ────────────────────────────────────────
    cells.append(md("## Step 1 — Generate prompt files"))
    cells.append(code("""\
import subprocess, sys
for task in ["synthesize", "inference"]:
    result = subprocess.run(
        [sys.executable, "create_prompt.py", "--task", task],
        capture_output=True, text=True
    )
    print(result.stdout[-500:] if result.stdout else "")
    if result.returncode != 0:
        print("STDERR:", result.stderr[-300:])
print("✅ Prompt files generated")
"""))

    # ── 6. Step 2: synthesize ─────────────────────────────────────
    cells.append(md("## Step 2 — Knowledge Synthesis (from literature)"))
    if multi:
        cells.append(code(f"""\
import subprocess, sys
from tqdm import tqdm

for subtask in tqdm(SUBTASKS, desc="synthesize"):
    cmd = [sys.executable, "synthesize.py",
           "--dataset", DATASET,
           "--subtask", subtask,
           "--model",   MODEL,
           "--api_key", API_KEY,
           "--base_url", BASE_URL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"Error for {{subtask}}:", r.stderr[-200:])
    else:
        print(f"✅ {{subtask}} done")
"""))
    else:
        cells.append(code(f"""\
import subprocess, sys
cmd = [sys.executable, "synthesize.py",
       "--dataset", DATASET, "--subtask", "",
       "--model",   MODEL, "--api_key", API_KEY, "--base_url", BASE_URL]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-1000:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-300:])
else:
    print("✅ Synthesis done")
"""))

    # ── 7. Step 3: inference ──────────────────────────────────────
    cells.append(md(f"## Step 3 — Knowledge Inference from Data (list_num={list_num})"))
    if multi:
        cells.append(code(f"""\
import subprocess, sys
from tqdm import tqdm

for subtask in tqdm(SUBTASKS, desc="inference"):
    cmd = [sys.executable, "inference.py",
           "--dataset",  DATASET,
           "--subtask",  subtask,
           "--model",    MODEL,
           "--list_num", str(LIST_NUM),
           "--api_key",  API_KEY,
           "--base_url", BASE_URL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"Error {{subtask}}: {{r.stderr[-200:]}}")
    else:
        print(f"✅ {{subtask}}")
"""))
    else:
        cells.append(code(f"""\
import subprocess, sys
cmd = [sys.executable, "inference.py",
       "--dataset",  DATASET, "--subtask", "",
       "--model",    MODEL, "--list_num", str(LIST_NUM),
       "--api_key",  API_KEY, "--base_url", BASE_URL]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-1500:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-400:])
else:
    print("✅ Inference done")
"""))

    # ── 8. Step 4: summarize ──────────────────────────────────────
    cells.append(md("## Step 4 — Summarize Inference Rules"))
    if multi:
        cells.append(code(f"""\
import subprocess, sys
from tqdm import tqdm

for subtask in tqdm(SUBTASKS, desc="summarize"):
    cmd = [sys.executable, "summarize_rules.py",
           "--input_model_folder", MODEL,
           "--dataset",  DATASET, "--subtask", subtask,
           "--list_num", str(LIST_NUM),
           "--model",    MODEL,
           "--api_key",  API_KEY, "--base_url", BASE_URL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"Error {{subtask}}: {{r.stderr[-200:]}}")
    else:
        print(f"✅ {{subtask}}")
"""))
    else:
        cells.append(code(f"""\
import subprocess, sys
cmd = [sys.executable, "summarize_rules.py",
       "--input_model_folder", MODEL,
       "--dataset",  DATASET, "--subtask", "",
       "--list_num", str(LIST_NUM),
       "--model",    MODEL,
       "--api_key",  API_KEY, "--base_url", BASE_URL]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-1500:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-400:])
else:
    print("✅ Summarize done")
"""))

    # ── 9. Step 5: code gen + eval ────────────────────────────────
    cells.append(md(f"## Step 5 — Code Generation & Evaluation (metric: {metric})"))
    if multi:
        cells.append(code(f"""\
import subprocess, sys
from tqdm import tqdm

for subtask in tqdm(SUBTASKS, desc="code-gen+eval"):
    for ktype in ["synthesize", "inference", "all"]:
        cmd = [sys.executable, "code_gen_and_eval.py",
               "--dataset",         DATASET,
               "--subtask",         subtask,
               "--model",           MODEL,
               "--knowledge_type",  ktype,
               "--list_num",        str(LIST_NUM),
               "--api_key",         API_KEY,
               "--base_url",        BASE_URL,
               "--output_dir",      "llm4sd_results",
               "--code_gen_folder", "llm4sd_code_generation"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"{{subtask}}/{{ktype}} ERROR: {{r.stderr[-200:]}}")
        else:
            # Print last metric line
            lines = [l for l in r.stdout.splitlines() if "{metric}" in l]
            print(f"{{subtask}}/{{ktype}}: {{lines[-1] if lines else 'done'}}")
"""))
    else:
        cells.append(code(f"""\
import subprocess, sys

for ktype in ["synthesize", "inference", "all"]:
    print(f"\\n--- knowledge_type: {{ktype}} ---")
    cmd = [sys.executable, "code_gen_and_eval.py",
           "--dataset",         DATASET, "--subtask", "",
           "--model",           MODEL,
           "--knowledge_type",  ktype,
           "--list_num",        str(LIST_NUM),
           "--api_key",         API_KEY, "--base_url", BASE_URL,
           "--output_dir",      "llm4sd_results",
           "--code_gen_folder", "llm4sd_code_generation"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-400:])
"""))

    # ── 10. Results summary ───────────────────────────────────────
    cells.append(md("## Results Summary"))
    cells.append(code(f"""\
from pathlib import Path
import glob

result_dir = Path("llm4sd_results") / MODEL / DATASET
print(f"Searching in: {{result_dir}}")
files = sorted(result_dir.rglob("*.txt"))
for fp in files:
    print("\\n" + "="*60)
    print(fp)
    print(fp.read_text(encoding="utf-8")[-400:])
"""))

    return nb(cells)


# ── generate all notebooks ────────────────────────────────────────
if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    for ds, cfg in DATASETS.items():
        notebook = make_notebook(ds, cfg)
        path = os.path.join(out, f"run_{ds}.ipynb")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(notebook, f, indent=1, ensure_ascii=False)
        print(f"✅  Generated: run_{ds}.ipynb")
    print("\nAll notebooks generated.")
