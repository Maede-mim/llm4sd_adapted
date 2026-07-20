"""
rag_retrieval.py — Retrieval module for RAG-augmented synthesis stage.

Retrieves STRUCTURED PubChem physicochemical facts (never prose) for a
sample of a dataset's molecules, BM25-ranks them for task relevance, and
formats them as a guardrailed sanity-check block to append to the
synthesize prompt.

Guardrail design (derived from prior RAG ablations on this thesis, where
prose-based retrieval on the synthesis stage caused "specificity drift"
and consistently hurt AUC):
  1. Facts are STRUCTURED key:value numeric summaries, never prose
     paragraphs or PubChem "Description" text.
  2. Facts are explicitly framed as background sanity-checking only —
     the prompt tells the model not to copy numbers into rules and not
     to treat retrieved values as ground truth.
  3. Retrieval failure degrades gracefully to "" so the caller can fall
     back to a plain no-RAG prompt instead of crashing the run.

Requires: requests (stdlib-adjacent, usually present), rank_bm25 (optional
— falls back to naive top-k truncation if not installed).
    pip install requests rank_bm25 --break-system-packages
"""
import json, time, random
from pathlib import Path
import requests
import pandas as pd

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

PUBCHEM_PROP_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
    "{smiles}/property/MolecularWeight,XLogP,HBondDonorCount,"
    "HBondAcceptorCount,TPSA,RotatableBondCount,HeavyAtomCount/JSON"
)

CACHE_DIR = Path("rag_cache")
CACHE_DIR.mkdir(exist_ok=True)

# Short relevance hints used only to steer BM25 ranking of facts — not
# injected into the model prompt as prose.
DATASET_CONTEXT_HINTS = {
    "bbbp": "blood-brain barrier permeability CNS penetration",
    "hiv": "HIV replication inhibition antiviral activity",
    "bace": "BACE-1 enzyme inhibition beta-secretase Alzheimer's",
    "clintox": "clinical toxicity FDA approval failure",
    "tox21": "toxicity pathway nuclear receptor stress response",
    "sider": "drug side effects adverse reaction",
    "esol": "aqueous solubility",
    "lipophilicity": "octanol-water partition coefficient LogD",
    "freesolv": "hydration free energy",
}


# ── caching ───────────────────────────────────────────────────────
def _cache_path(key: str) -> Path:
    safe = key.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe}.json"

def _load_cache(key: str):
    p = _cache_path(key)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

def _save_cache(key: str, data):
    _cache_path(key).write_text(json.dumps(data), encoding="utf-8")


# ── retrieval ─────────────────────────────────────────────────────
def fetch_pubchem_properties(smiles: str, retries: int = 2, pause: float = 0.25) -> dict:
    """Fetch structured physicochemical properties for one SMILES via PubChem PUG REST.
    Already structured JSON (no prose) — this is the retrieval unit."""
    cached = _load_cache(f"pubchem_{smiles}")
    if cached is not None:
        return cached

    url = PUBCHEM_PROP_URL.format(smiles=smiles)
    for _ in range(retries + 1):
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                props = resp.json()["PropertyTable"]["Properties"][0]
                _save_cache(f"pubchem_{smiles}", props)
                time.sleep(pause)  # be polite to PubChem's rate limit
                return props
        except Exception as e:
            print(f"[rag] PubChem fetch failed for {smiles[:30]}...: {e}")
        time.sleep(pause)

    _save_cache(f"pubchem_{smiles}", {})
    return {}


def sample_representative_smiles(dataset: str, subtask: str, n: int = 8, seed: int = 0) -> list:
    """Pull a small random sample of SMILES from the train split as retrieval anchors."""
    qm9_subtasks = {"alpha", "c_v", "Delta_epsilon", "epsilon_HOMO", "epsilon_LUMO",
                     "G", "H", "mu", "R^2", "U_0", "U", "ZPVE"}
    folder = Path("scaffold_datasets") / ("qm9" if dataset in qm9_subtasks else dataset)
    fname = (subtask if subtask else dataset) + "_train.csv"
    df = pd.read_csv(folder / fname)
    col = "mol" if dataset == "bace" else "smiles"
    smiles = df[col].dropna().tolist()
    random.Random(seed).shuffle(smiles)
    return smiles[:n]


def build_structured_facts(dataset: str, subtask: str, n_samples: int = 8) -> list:
    """Retrieve + aggregate structured PubChem facts across a small dataset sample.
    Returns a list of single-line, numeric, structured fact strings."""
    smiles_sample = sample_representative_smiles(dataset, subtask, n=n_samples)
    records = [p for p in (fetch_pubchem_properties(s) for s in smiles_sample) if p]
    if not records:
        return []

    df = pd.DataFrame(records)
    facts = []
    for col in ["MolecularWeight", "XLogP", "TPSA", "HBondDonorCount",
                "HBondAcceptorCount", "RotatableBondCount", "HeavyAtomCount"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals):
                facts.append(
                    f"FACT: median {col} across {len(vals)} sampled {dataset} "
                    f"compounds (PubChem) = {vals.median():.2f} "
                    f"(range {vals.min():.2f}-{vals.max():.2f})"
                )
    return facts


def rank_facts_bm25(facts: list, query: str, top_k: int) -> list:
    """BM25-rank facts against a task-relevance query, keep the top_k."""
    if not facts:
        return []
    if BM25Okapi is None or len(facts) <= top_k:
        return facts[:top_k]
    tokenized = [f.lower().split() for f in facts]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    ranked = [f for _, f in sorted(zip(scores, facts), key=lambda x: -x[0])]
    return ranked[:top_k]


def format_structured_context(facts: list) -> str:
    return "\n".join(facts)


def build_sanity_check_block(dataset: str, subtask: str, top_k: int = 5, n_samples: int = 8) -> str:
    """
    Full guardrailed retrieval block for the synthesize prompt: structured
    facts only, explicit sanity-check framing, no prose reproduction.
    Returns "" on any failure/empty result so callers fall back cleanly
    to a plain no-RAG prompt.
    """
    try:
        hint = DATASET_CONTEXT_HINTS.get(dataset, dataset)
        facts = build_structured_facts(dataset, subtask, n_samples=n_samples)
        facts = rank_facts_bm25(facts, query=f"{dataset} {subtask} {hint}", top_k=top_k)
        facts_text = format_structured_context(facts)
    except Exception as e:
        print(f"[rag] build_sanity_check_block failed: {e}")
        return ""

    if not facts_text:
        return ""

    return (
        "\n\n---------------------\n"
        "BACKGROUND CONTEXT (retrieved, structured, PubChem-derived).\n"
        "This is for sanity-checking only. Do NOT copy these numbers into your "
        "rules verbatim, do NOT treat them as ground truth, and do NOT let them "
        "override your own chemistry knowledge. Use them only to flag if a rule "
        "you are about to propose contradicts an obvious, well-established trend.\n"
        f"{facts_text}\n"
        "---------------------\n"
    )
