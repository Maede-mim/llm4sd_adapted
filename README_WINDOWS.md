# LLM4SD — API Adaptation for Windows 11 + GapGPT / OpenAI

## What changed

| Original | Adapted |
|---|---|
| HuggingFace local models (GPU required) | Any OpenAI-compatible API |
| Bash shell scripts (Linux only) | Jupyter notebooks (Windows-safe) |
| `openai` v0 API (`ChatCompletion.create`) | `openai` v1 API (`client.chat.completions.create`) |
| `multiprocessing.Pool` (breaks on Windows) | Sequential execution with `tqdm` |
| Hard-coded `gpt-4-turbo` | Configurable via `MODEL` variable |
| No retry logic | Exponential back-off + rate-limit handling |

## New / modified files

```
llm_client.py          ← NEW: unified API client (GapGPT / OpenAI / any endpoint)
synthesize.py          ← REWRITTEN: uses LLMClient instead of HF models
inference.py           ← REWRITTEN: uses LLMClient, no local tokenizer
summarize_rules.py     ← REWRITTEN: uses LLMClient, no tiktoken dependency
code_gen_and_eval.py   ← REWRITTEN: sequential codegen, Windows path fixes
generate_notebooks.py  ← NEW: generates all run_*.ipynb notebooks
run_bbbp.ipynb         ← GENERATED
run_bace.ipynb         ← GENERATED
run_clintox.ipynb      ← GENERATED
run_hiv.ipynb          ← GENERATED
run_esol.ipynb         ← GENERATED
run_freesolv.ipynb     ← GENERATED
run_lipophilicity.ipynb← GENERATED
run_tox21.ipynb        ← GENERATED
run_sider.ipynb        ← GENERATED
run_qm9.ipynb          ← GENERATED
```

Files kept unchanged: `create_prompt.py`, `eval.py`, `llm4sd_models.json`,
`scaffold_datasets/`, `prompt_file/`

## Quick start on Windows 11

### 1. Prerequisites
```
Python 3.11 (64-bit)  — from python.org
pip install openai>=1.0 tqdm pandas scikit-learn rdkit mordred jupyter
```

### 2. Copy adapted files into your LLM4SD project root
```
xcopy /E /Y llm4sd_adapted\* C:\path\to\LLM4SD\
```

### 3. Open a notebook
```
cd C:\path\to\LLM4SD
jupyter notebook run_bbbp.ipynb
```

### 4. Run top-to-bottom
- Cell 2 will prompt for your API key (hidden input).  
- Change `BASE_URL` for OpenAI: `"https://api.openai.com/v1"`  
- Change `MODEL` to any model your endpoint supports.

## Using GapGPT
```python
BASE_URL = "https://api.gapgpt.app/v1"
MODEL    = "gpt-4o-mini"   # or whatever GapGPT exposes
```

## Using standard OpenAI
```python
BASE_URL = "https://api.openai.com/v1"
MODEL    = "gpt-4o-mini"   # or "gpt-4o", "gpt-4-turbo", "gpt-5"
```

## Advanced: config file
```python
from llm_client import LLMConfig
cfg = LLMConfig(
    api_key="sk-...",
    base_url="https://api.gapgpt.app/v1",
    model="gpt-4o-mini",
    temperature=0.1,
    max_tokens=2000,
    max_retries=5,
    retry_delay=10.0,
)
cfg.save("my_config.json")   # save for reuse
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: llm_client` | Make sure all adapted files are in the same folder as notebooks |
| `401 Unauthorized` | Wrong API key or wrong `base_url` |
| `404 Not Found` on model | Check model name against your provider's docs |
| `RateLimitError` | Reduce `LIST_NUM` or add `time.sleep()` between subtasks |
| `llm4sd_models.json not found` | Keep original file in project root |
| Notebook kernel crashes | Reduce dataset size — set `SUBTASKS = SUBTASKS[:3]` |

## Running without Jupyter (pure Python)
```cmd
set OPENAI_API_KEY=sk-your-key

python create_prompt.py --task synthesize
python create_prompt.py --task inference

python synthesize.py --dataset bbbp --model gpt-4o-mini --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1

python inference.py --dataset bbbp --list_num 30 --model gpt-4o-mini --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1

python summarize_rules.py --input_model_folder gpt-4o-mini --dataset bbbp --list_num 30 --model gpt-4o-mini --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1

python code_gen_and_eval.py --dataset bbbp --model gpt-4o-mini --knowledge_type synthesize --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1
python code_gen_and_eval.py --dataset bbbp --model gpt-4o-mini --knowledge_type inference  --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1
python code_gen_and_eval.py --dataset bbbp --model gpt-4o-mini --knowledge_type all       --api_key %OPENAI_API_KEY% --base_url https://api.gapgpt.app/v1
```
