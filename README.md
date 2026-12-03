# Global PFAS paper scraper (v0)

Turns a paper PDF + its Supplementary Information into CSVs in the exact
**Global Data Template** format (`<Paper>_PFASDATA.csv`), following RV's
extraction protocol, with every number traceable to the table it came from.

```
paper.pdf + SI.docx ──> ingest ──> triage ──> LLM extract ──> normalize ──> CSVs
                        (text,     (keep data   (Claude, strict   (aliases,      PFASDATA.csv
                         page       tables +     JSON schema,      units, DMS->   sites.csv
                         tags)      methods)     verbatim values)  decimal, ND)   provenance.csv
                                                                                  issues.csv
                                         score vs. lab hand-extraction ──> validation.json
```

## Quick start

The lab's Drive folder isn't in this zip. Unzip the "Data + Data Sources" export into `data_src/`
(so `data_src/Data + Data Sources/Global PFAS Database.xlsx` exists), or point `root:` in `papers.yaml` at
wherever it lives.

```bash
pip install -r requirements.txt          # also needs pdftotext (poppler) + pandoc, or falls back to pdfplumber/python-docx
export ANTHROPIC_API_KEY=sk-ant-...       # Windows: setx ANTHROPIC_API_KEY sk-ant-...
python -m pfas_scraper run papers.yaml    # live extraction with Claude
python -m pfas_scraper score papers.yaml  # compare to the lab's hand-extracted xlsx files
python -m pytest -q tests
```

### Let it find papers itself (OpenAlex → Unpaywall → publisher page → Elsevier API)

```bash
set PFAS_CONTACT_EMAIL=you@umass.edu        # Unpaywall requires an email; macOS/Linux: export ...
set ELSEVIER_API_KEY=...                    # optional, from dev.elsevier.com; ~65% of the TO DO list is Elsevier

# the lab's TO DO list, gap regions only, first 10 to try it
python -m pfas_scraper fetch --todo "data_src/Data + Data Sources/Global PFAS Database.xlsx" --regions Asia Africa "South America" --limit 10

# or brand-new papers from an OpenAlex search
python -m pfas_scraper fetch --search "PFAS river surface water Vietnam" --limit 20

# then extract everything it downloaded
python -m pfas_scraper run fetched/papers_auto.yaml
```

`fetched/fetch_manifest.csv` says, per DOI: `ready` (paper + SI), `pdf_only`, `si_only`, or `blocked`,
with the reason (paywall, bot block, no key). It only downloads openly available files; it never logs in.

Long batch got interrupted? `python -m pfas_scraper run fetched/papers_auto.yaml --resume` skips papers that
already have a saved extraction, so you never pay twice.

Re-score or re-normalize without paying for the API again:
`python -m pfas_scraper run papers.yaml --backend cache` (replays `extractions/*.json`).

Inspect exactly what the model sees: `python -m pfas_scraper prompt papers.yaml --paper Meng_et_al_2021 --out p.txt`.

## Adding a paper

Add an entry to `papers.yaml`: the main PDF, its SI files (docx/pdf/xlsx), and optionally `gold:` (an xlsx
the lab already hand-extracted) so it gets scored.

## Outputs (in `output/`)

| file | what it is |
|---|---|
| `<id>_PFASDATA.csv` | rows in the exact Global Data Template column order |
| `<id>_sites.csv` | every site found, with coordinates, even if the paper gave no per-site values |
| `<id>_provenance.csv` | every value: raw text, raw unit, and which page/table it came from |
| `<id>_issues.csv` | things a human should check (missing SI, no coords, odd units, model flags) |
| `<id>_triage.json` | why each page was kept or dropped |
| `<id>_LODs.csv` | per-compound LOD / LOQ, same layout as the lab's "LODs" tab (when the paper prints them) |
| `ALL_PAPERS_PFASDATA.csv` | every paper stacked in template columns, ready to paste into the Global PFAS Database |
| `data_overview.csv` | one row per paper in the lab's "Data overview" tab format |
| `run_summary.csv`, `validation.json` | batch summary and accuracy vs. hand extraction |

## Design decisions

- **The LLM only reads, code converts.** The model copies values verbatim (`<LOQ`, `ND`, `380 pg/L`). Unit
  conversion, DMS→decimal, compound aliases (`PFUA`→`PFUnDA`, `HFPO-DA`→`GenX`) and censoring are plain
  Python in `normalize.py`, so they're deterministic and unit-tested.
- **Sites and values are extracted separately and joined in code**, mirroring the protocol's
  coords-tab + values-tab `left_join`, so a number can't silently attach to the wrong site.
- **Template and compound aliases are read from `Global PFAS Database.xlsx`**, not hardcoded. Add a compound
  or alias to the sheet and the scraper picks it up.
- **Summary stats are never used as site data.** Papers that only report min/max/mean get their sites and
  coordinates saved plus a flag to contact the authors.

## v0 demo results (5 papers)

| paper | sites (with coords) | per-site values | notes |
|---|---|---|---|
| Bai & Son 2021, Nevada (validation) | 39 (39) | 663 | **39/39 rows, 663/663 values, 100% coords vs. lab hand-extraction** |
| Meng 2021, Bohai Sea, China | 73 (73) | 0 | values only in map figures; river sites are sediment/soil, no river water |
| Lee 2020, Asan Lake, Korea | 24 (0) | 0 | summary stats only; sites only on a map |
| Nairobi River 2022, Kenya | 8 (8) | 0 | only ΣPFAS per site in text |
| Sharma 2016, Ganges, India | 14 (0) | 0 | data is in an SI file we don't have; lab's version came from the SI |

**Caveat:** the demo extractions in `extractions/` were produced in a Claude chat session using the exact
prompt and inputs this pipeline generates (`_meta.backend = "in-session"`), because no API key was
available that night. Run `--backend anthropic` to reproduce them live; Bai & Son is the easy case (clean
tables), so the next step is scoring on harder gold pairs.

## Next steps

1. Get the SI files for papers like Sharma 2016 and Camacho 2025 and score them against the lab's existing sheets.
2. Build a ~20-paper gold set (tuning / held-out split) to measure accuracy on messy tables.
3. Second-model cross-check: run two models, flag cells where they disagree for human review.
4. Auto-discover papers + open-access SI from the TO DO sheet DOIs (OpenAlex/Unpaywall).
