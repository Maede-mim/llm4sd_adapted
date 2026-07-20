"""
code_gen_and_eval.py — API version.
Generates RDKit feature-extraction functions from rules, validates them,
then trains a Random Forest and reports metrics.
Windows-compatible; multiprocessing replaced with sequential execution
(safe on Windows where fork is not available).
"""
import argparse, os, re, math, json, time, warnings
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd
from tqdm import tqdm

import rdkit
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, Descriptors, Crippen, Lipinski, MolSurf, Fragments
from rdkit.Chem.rdMolDescriptors import CalcNumAliphaticCarbocycles, CalcNumAromaticCarbocycles
from rdkit.Chem import rdchem, rdmolops, AllChem
from mordred import Weight, WienerIndex, RotatableBond, EccentricConnectivityIndex

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error

from llm_client import LLMClient, LLMConfig

# ── Unicode sanitiser ─────────────────────────────────────────────
# Replaces typographic characters that cause SyntaxError when exec()-ed
UNICODE_REPLACEMENTS = {
    "\u2013": "-",   # en-dash  –
    "\u2014": "-",   # em-dash  —
    "\u2018": "'",   # left single quote  '
    "\u2019": "'",   # right single quote '
    "\u201c": '"',   # left double quote  "
    "\u201d": '"',   # right double quote "
    "\u2192": "->",  # arrow →
    "\u2190": "<-",  # arrow ←
    "\u00b7": "*",   # middle dot ·
    "\u2265": ">=",  # ≥
    "\u2264": "<=",  # ≤
}

def sanitise(text: str) -> str:
    for bad, good in UNICODE_REPLACEMENTS.items():
        text = text.replace(bad, good)
    return text

# ── prompts ───────────────────────────────────────────────────────
CODEGEN_PROMPT = (
    "Question: Please generate the following rules to code like the examples below. "
    "Each rule can have multiple functions. All functions MUST return a number and take "
    "exactly one argument `mol` (an RDKit Mol object). Do not skip any rule. "
    "Do not call attributes that do not exist in rdkit.\n\n"
    "# Rule 1: Molecule should have a minimum of two hydrogen bond donors\n"
    "def rule55302_hb_donors(mol):\n    return rdMolDescriptors.CalcNumHBD(mol)\n\n"
    "# Rule 2: At least three hydrogen bond acceptors\n"
    "def rule950021_hb_acceptors(mol):\n    return rdMolDescriptors.CalcNumHBA(mol)\n"
    "---------------------\n"
)
FIX_PROMPT = "Please regenerate and ensure all the code is executable and correct!"

# ── data loading ──────────────────────────────────────────────────
def load_data(args, which="train"):
    qm9_subtasks = {"alpha","c_v","Delta_epsilon","epsilon_HOMO","epsilon_LUMO",
                    "G","H","mu","R^2","U_0","U","ZPVE"}
    if args.dataset in qm9_subtasks:
        folder = Path("scaffold_datasets") / "qm9"
    else:
        folder = Path("scaffold_datasets") / args.dataset

    fname = (args.subtask if args.subtask else args.dataset) + f"_{which}.csv"
    df    = pd.read_csv(folder / fname)

    label_map = {
        "bbbp": "p_np", "clintox": "CT_TOX", "hiv": "HIV_active",
        "bace": "Class", "lipophilicity": "exp",
        "esol": "ESOL predicted log solubility in mols per litre",
        "freesolv": "calc",
    }
    if args.dataset in label_map:
        y = df[label_map[args.dataset]].tolist()
    elif args.dataset in ("tox21","sider","qm9"):
        y = df[args.subtask].tolist()
    else:
        raise NotImplementedError(f"Unknown dataset: {args.dataset}")

    smiles = df["mol" if args.dataset == "bace" else "smiles"].tolist()
    return smiles, y

# ── code generation ───────────────────────────────────────────────
def extract_functions(text: str) -> str:
    pattern = r"(def [a-zA-Z_]\w*\([^)]*\):[^\S\n]*\n(?:[ \t]+.+\n?)+)"
    matches = re.findall(pattern, text, re.MULTILINE)
    return "\n".join(matches)

def auto_gen_code(content: str, client: LLMClient) -> str:
    prompt = CODEGEN_PROMPT + content
    resp   = client.chat(prompt, max_tokens=client.config.codegen_max_tokens, temperature=0.1)
    return extract_functions(resp)

def split_into_parts(text: str, max_lines=10) -> list:
    lines  = text.splitlines()
    n      = math.ceil(len(lines) / max_lines)
    pts    = [len(lines)*i//n for i in range(n+1)]
    return ["\n".join(lines[pts[i]:pts[i+1]]) for i in range(n)]

# ── code validation ───────────────────────────────────────────────
def get_code_repo_path(args) -> Path:
    sub = f"_{args.subtask}" if args.subtask else ""
    sf  = f"sample_{args.list_num}" if args.knowledge_type == "inference" else ""
    folder = Path(args.code_gen_folder) / args.model / args.dataset / args.knowledge_type / sf
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{args.model}_{args.dataset}{sub}_{args.knowledge_type}_rules.txt"

def validate_functions(generated_code: str, args):
    exec(generated_code, globals())
    repo = get_code_repo_path(args)
    repo.write_text(generated_code, encoding="utf-8")

    func_names = [l.split()[1].split("(")[0] for l in generated_code.splitlines()
                  if l.startswith("def ")]
    valid_names = []
    mol_test    = Chem.MolFromSmiles("CC")

    for name in func_names:
        try:
            result = globals()[name](mol_test)
            if isinstance(result, (int, float)):
                valid_names.append(name)
        except Exception as e:
            print(f"[validate] Skipping {name}: {e}")

    return valid_names

# ── feature extraction ────────────────────────────────────────────
def exec_code(generated_code: str, smiles_list: list, func_names: list) -> list:
    exec(generated_code, globals())
    feats = []
    for smi in smiles_list:
        mol  = Chem.MolFromSmiles(smi)
        row  = []
        for fn in func_names:
            try:
                v = globals()[fn](mol)
                row.append(v if isinstance(v, (int, float)) else float("nan"))
            except Exception:
                row.append(float("nan"))
        feats.append(row)
    return feats

def dropna(X):
    df = pd.DataFrame(X).dropna(axis=1)
    return df.values.tolist()

# ── evaluation ────────────────────────────────────────────────────
def evaluation(generated_code: str, func_names: list, args):
    X_tr, y_tr  = load_data(args, "train")
    X_va, y_va  = load_data(args, "valid")
    X_te, y_te  = load_data(args, "test")

    X_tr = dropna(exec_code(generated_code, X_tr, func_names))
    X_va = dropna(exec_code(generated_code, X_va, func_names))
    X_te = dropna(exec_code(generated_code, X_te, func_names))

    sub = f"_{args.subtask}" if args.subtask else ""
    sf  = f"sample_{args.list_num}" if args.knowledge_type in ("inference","all") else ""
    out_folder = Path(args.output_dir) / args.model / args.dataset / args.knowledge_type / sf
    out_folder.mkdir(parents=True, exist_ok=True)

    seeds = [0,1,2,3,4]
    clf_datasets = {"bbbp","clintox","hiv","bace","tox21","sider"}

    scaler  = StandardScaler()
    n_tr    = len(X_tr[0]) if X_tr else 0
    X_va    = [r[:n_tr] for r in X_va]
    X_te    = [r[:n_tr] for r in X_te]
    X_tr_sc = scaler.fit_transform(X_tr)
    X_va_sc = scaler.transform(X_va)
    X_te_sc = scaler.transform(X_te)

    if args.dataset in clf_datasets:
        with open("llm4sd_models.json","r") as fp:
            best_models = json.load(fp)
        test_aucs, valid_aucs = [], []
        for seed in seeds:
            params = best_models[args.dataset].get(args.subtask, best_models[args.dataset]) \
                     if args.dataset in ("sider","tox21") else best_models[args.dataset]
            params = dict(params); params["random_state"] = seed
            clf = RandomForestClassifier(**params)
            clf.fit(X_tr_sc, y_tr)
            test_aucs.append(roc_auc_score(y_te,  clf.predict_proba(X_te_sc)[:,1]))
            valid_aucs.append(roc_auc_score(y_va, clf.predict_proba(X_va_sc)[:,1]))
        print(f"ROC-AUC test  {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}")
        print(f"ROC-AUC valid {np.mean(valid_aucs):.4f} ± {np.std(valid_aucs):.4f}")
        fname = f"{args.model}_{args.dataset}{sub}_{args.knowledge_type}_rules_test_roc_auc.txt"
        _write_results(out_folder/fname, test_aucs, "ROC-AUC")

    elif args.dataset in ("esol","lipophilicity","freesolv"):
        with open("llm4sd_models.json","r") as fp:
            best_models = json.load(fp)
        test_rmse, valid_rmse = [], []
        for seed in seeds:
            params = dict(best_models[args.dataset]); params["random_state"] = seed
            clf = RandomForestRegressor(**params)
            clf.fit(X_tr_sc, y_tr)
            test_rmse.append(sqrt(mean_squared_error(y_te, clf.predict(X_te_sc))))
            valid_rmse.append(sqrt(mean_squared_error(y_va, clf.predict(X_va_sc))))
        print(f"RMSE test  {np.mean(test_rmse):.4f} ± {np.std(test_rmse):.4f}")
        fname = f"{args.model}_{args.dataset}{sub}_{args.knowledge_type}_rules_test_rmse.txt"
        _write_results(out_folder/fname, test_rmse, "RMSE")

    elif args.dataset == "qm9":
        X_tr_sc2 = StandardScaler().fit_transform(np.nan_to_num(X_tr_sc))
        X_va_sc2 = scaler.transform(np.nan_to_num(X_va_sc))
        X_te_sc2 = scaler.transform(np.nan_to_num(X_te_sc))
        test_mae, valid_mae = [], []
        for seed in seeds:
            clf = RandomForestRegressor(random_state=seed)
            clf.fit(X_tr_sc2, y_tr)
            test_mae.append(mean_absolute_error(y_te, clf.predict(X_te_sc2)))
            valid_mae.append(mean_absolute_error(y_va, clf.predict(X_va_sc2)))
        print(f"MAE test  {np.mean(test_mae):.4f} ± {np.std(test_mae):.4f}")
        fname = f"{args.model}_{args.subtask}_{args.knowledge_type}_rules_test_mae.txt"
        _write_results(out_folder/fname, test_mae, "MAE")

def _write_results(path, values, metric):
    with open(path, "w", encoding="utf-8") as f:
        for v in values: f.write(f"{v}\n")
        f.write(f"\nAverage {metric}: {np.mean(values):.6f}\n")
        f.write(f"Std     {metric}: {np.std(values):.6f}\n")
    print(f"[eval] Results → {path}")

# ── file path helpers ─────────────────────────────────────────────
def get_synthesize_file_path(args) -> Path:
    ds = args.subtask if args.dataset == "qm9" else args.dataset
    sub = f"_{args.subtask}" if args.dataset in ("sider","tox21") else ""
    return (Path("synthesize_model_response") / args.model / ds /
            f"{args.model}{sub}_pk_response.txt")

def get_inference_file_path(args) -> Path:
    sub = f"{args.subtask}_" if args.subtask else ""
    return (Path("summarized_inference_rules") / args.model / args.dataset /
            f"{args.model}_{args.dataset}_{sub}dk_response_sample_{args.list_num}_summarized_rules.txt")

# ── main ──────────────────────────────────────────────────────────
def reward_calculation(content: str, args, client: LLMClient):
    content = sanitise(content)
    parts = split_into_parts(content)
    code_parts = []
    for part in tqdm(parts, desc="code-gen"):
        code_parts.append(auto_gen_code(part, client))
    generated_code = sanitise("\n".join(code_parts))

    MAX_TRIES = 3
    for attempt in range(MAX_TRIES):
        try:
            valid_names = validate_functions(generated_code, args)
            print(f"[codegen] {len(valid_names)} valid functions")
            evaluation(generated_code, valid_names, args)
            return
        except Exception as e:
            print(f"[codegen] Attempt {attempt+1} failed: {e}. Retrying ...")
            resp = client.chat(FIX_PROMPT + "\n\n" + generated_code,
                               max_tokens=client.config.codegen_max_tokens)
            generated_code = sanitise(extract_functions(resp))
    print("[codegen] All attempts failed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",        type=str, default="bbbp")
    parser.add_argument("--subtask",        type=str, default="")
    parser.add_argument("--model",          type=str, default="gpt-4o-mini")
    parser.add_argument("--knowledge_type", type=str, default="synthesize")
    parser.add_argument("--list_num",       type=int, default=30)
    parser.add_argument("--output_dir",     type=str, default="llm4sd_results")
    parser.add_argument("--code_gen_folder",type=str, default="llm4sd_code_generation")
    parser.add_argument("--api_key",        type=str, default="aa-Js0W8xmVQlcgnD66Pd3Oj5u8A8ZzpNPi5CPnAqUB07Oi7Oe8")
    parser.add_argument("--base_url",       type=str, default="https://api.gapgpt.app/v1")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY","")
    client  = LLMClient(LLMConfig(api_key=api_key, base_url=args.base_url, model=args.model))

    if args.knowledge_type == "synthesize":
        content = get_synthesize_file_path(args).read_text(encoding="utf-8")
        reward_calculation(content, args, client)

    elif args.knowledge_type == "inference":
        content = get_inference_file_path(args).read_text(encoding="utf-8")
        reward_calculation(content, args, client)

    elif args.knowledge_type == "all":
        # Fix: raw response files contain prose like "task name: bbbp"
        # which is not valid Python — must go through reward_calculation()
        # so the LLM converts the prose rules into Python functions first.
        syn_path = get_synthesize_file_path(args)
        inf_path = get_inference_file_path(args)

        if not syn_path.exists():
            raise FileNotFoundError(f"Synthesize file not found: {syn_path}")
        if not inf_path.exists():
            raise FileNotFoundError(f"Inference file not found: {inf_path}")

        combined_rules = (syn_path.read_text(encoding="utf-8") + "\n" +
                          inf_path.read_text(encoding="utf-8"))
        reward_calculation(combined_rules, args, client)