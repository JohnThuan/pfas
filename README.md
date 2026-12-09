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
cp .env.example .env                      # fill in ANTHROPIC_API_KEY, PFAS_CONTACT_EMAIL, ELSEVIER_API_KEY (never committed)
python -m pfas_scraper doctor             # shows which keys are set, never prints them
python -m pfas_scraper run papers.yaml    # live extraction with Claude
python -m pfas_scraper score papers.yaml  # compare to the lab's hand-extracted xlsx files
python -m pytest -q tests
```

### Fully automated: search -> download -> extract -> QC -> global dataset

```bash
python -m pfas_scraper pipeline --work pipeline --rounds 40 --max-papers 25
```

Searches OpenAlex (~3,500 PFAS water/sediment papers since 2010), screens out reviews, treatment, sensor and
human-exposure papers, downloads paper + SI legally (Unpaywall, publisher page, Europe PMC, Elsevier TDM API),
extracts, checks, and writes `pipeline/dataset/GLOBAL_PFAS_long.csv` / `_wide.csv` + `dataset_card.json`.
Safe to rerun: DOIs (and preprint/journal duplicates by title) already processed are never fetched or paid for
again. Run it from the UMass network/VPN so the Elsevier key also covers subscribed journals.

### Accuracy benchmark against the lab's hand extractions

```bash
python -m pfas_scraper run papers_gold.yaml --out output_gold --cache extractions_gold
python -m pfas_scraper score papers_gold.yaml --out output_gold --fail-under 0.98
```

`tests/test_gold.py` replays these runs (free) and fails if any paper drops below 98% value accuracy.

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
- **Every number is grounded.** Each extracted value and decimal coordinate must occur in the paper text
  (`verify.py`); values that don't (figure reading, geocoding, invention) are flagged and kept out of the dataset.
- **Deterministic QC** (`qc.py`): unit/matrix mismatches, impossible or implausible values, values far below
  the LOD, null-island coordinates, blanks and summary rows, compiled data from other studies.
- **Big spreadsheets are read by code, not transcribed.** For SI sheets the model returns a short table map
  (sample, date, coordinate and compound columns) and `tables.py` copies every cell, so a 20,000-cell sheet
  fits in one call and cannot be mis-typed. Non-detects are recorded compactly and never dropped.
- **Research readiness** (`audit`): each paper is READY, LIMITED or BLOCKED with reasons; `build` only uses
  READY/LIMITED papers and drops flagged rows.

## Accuracy vs. the lab's hand extractions

| paper | result |
|---|---|
| Petre 2022, Cape Fear NC (14 SI sheets) | 560/560 rows, 10,839/10,839 values exact; 66 extra values the hand extraction missed |
| Bai & Son 2021, Nevada (earlier API run) | 171/171 detected values exact, but 495 non-detects skipped: now blocked as INCOMPLETE, fixed in the prompt |
| Sharma 2016, Petre 2022 without SI | no values invented; flagged that the data lives in the SI |
| Bai & Son with every value shifted +7% | caught by both scoring and grounding, paper BLOCKED |

## Next steps

1. Run the 8-paper gold benchmark live (`papers_gold.yaml`) with the new prompt.
2. Get the SI files for Camacho 2024, Zhang 2016, da Silva 2022 and Ahrens 2023 to complete the gold set.
3. Look up coordinates from USGS station IDs when a paper names gauges but prints no lat/lon.
4. Import large public datasets (EPA UCMR 5, Water Quality Portal, NORMAN, EEA Waterbase).
