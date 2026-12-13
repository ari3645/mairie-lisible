# Mairie Lisible

**Type the name of your town and see, in plain language, what your municipal council decided, when, and how it voted.** Every piece of information links back to the official document it comes from.

French towns must publish the list of deliberations and the minutes of every council meeting online (since July 2022), but these are long, inconsistent PDFs that almost nobody reads. Mairie Lisible ("readable town hall") collects them, extracts each decision with its vote, and makes them searchable.

- Open source, licensed under AGPL-3.0
- Runs at zero cost: a daily pipeline on GitHub Actions and a static website
- AI runs on CPU with a small open model; no paid API

## Current stage: feasibility test

Before building the website, we check that the riskiest part works: reading the council reports of Cachan (Val-de-Marne) and extracting each deliberation with its vote, using a small language model without a GPU.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `spike/01_download.py` | Downloads the PDFs listed in `spike/sources.yaml` |
| 2 | `spike/02_extract_text.py` | Extracts the text, redoes the OCR, compares quality |
| 3 | `spike/03_segment.py` | Splits the text into individual deliberations |
| 4 | `spike/04_llm_extract.py` | Extracts theme, vote and summary with Qwen3-4B (llama.cpp) |
| 5 | `spike/05_evaluate.py` | Compares the output with the hand-checked `spike/annotations.csv` |

Quality gates: at least 98 % of votes and 85 % of themes extracted correctly.

### Run the test

**Actions** tab → **Feasibility test** → **Run workflow**. The report appears in the run summary; all intermediate files can be downloaded as the `test-results` artifact.
