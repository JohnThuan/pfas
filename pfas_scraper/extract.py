"""LLM extraction: triaged chunks -> structured sites + measurements (JSON).

Design choices (and why):
- Sites and measurements are extracted SEPARATELY, then joined in code by
  sample name. That mirrors RV's protocol (coords tab + values tab +
  left_join) and stops the model from "helpfully" pairing a number with the
  wrong site.
- The model must copy values VERBATIM ("<LOQ", "ND", "0.38") and cite where
  each came from (chunk tag + table name). Normalization happens in Python,
  not in the prompt, so it's deterministic and testable.
- Output is forced through a tool schema (structured output), so we never
  parse free text.
- Backends: "anthropic" calls the API (needs ANTHROPIC_API_KEY); "cache"
  replays saved JSON from extractions/<paper_id>.json so runs are
  reproducible and free to re-score.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .ingest import Chunk

SYSTEM_PROMPT = """You extract PFAS environmental monitoring data from scientific papers for a research database.

Rules:
1. Only report numbers that are printed in the provided text. Never estimate, average, read values off a figure, or fill gaps from general knowledge. If a value is missing, leave it out.
2. Copy concentration values EXACTLY as printed, including censoring markers and trailing zeros: "0.380", "ND", "<LOQ", "<0.05", "n.d.", "<MQL", ">250". A printed 0 is copied as 0, not as ND. Do not convert units. Give the unit with its basis when printed (e.g. "ng/g dw", "ng/g ww").
3. Extract per-sample (per-site) values only. Skip summary rows (min/max/mean/median/sum/detection frequency) and skip totals like ΣPFAS. If a table already replaced non-detects with LOD/2 or similar and another table shows the raw "ND"/"<" values, extract from the raw table and say which in flags.
3b. Record every PFAS the paper measures, including ones outside the usual list (e.g. HFPO-TA, 6:2 diPAP), with the compound name as printed. Isomers: record the total when printed; if only linear and branched forms are printed, record each under its printed name (e.g. "L-PFOS", "br-PFOS"). Never record a linear value as the total.
4. Sites: give every sampling site you can identify with its sample name exactly as printed. Give coordinates exactly as printed (decimal, or degrees-minutes-seconds text); do not invent coordinates for sites that have none.
5. Sample type must be one of: Surface Water, Ground Water, Tap Water, Waste Water Effluent, Waste Water Influent, Waste Water (Unsepecified), Ocean_Marine_or_Sea, Sediment or Soil, Rain Water, Snow, Landfill Leachate, Fish Tissue, Other. Rivers, streams, canals, lakes, ponds and reservoirs are Surface Water. Sea water, estuarine, tidal or brackish water, bays and coastal water are Ocean_Marine_or_Sea; a site the paper calls a river stays Surface Water even if saline (say so in flags). Wells, boreholes and springs described as groundwater are Ground Water. Drinking water is Tap Water. WWTP or industrial effluent is Waste Water Effluent; raw sewage is Waste Water Influent; Waste Water (Unsepecified) only when the paper does not say which. All biota (fish, shellfish, birds, eggs) is Fish Tissue, with species and tissue in water_body or the sample name. Suspended particulate matter, pore water, sludge and dust are Other.
6. One entry per sample (one place, one date); never average replicates, duplicates or repeat visits. Different media: same sample_name, different sample_type. Different sampling events: append an underscore suffix in the lab's convention, e.g. "LVW2_winter", "LVW2_summer", "S3_2018". Replicates of the same sample: "S3_rep2", "S3_rep3". Put the waterbody name (river, lake) in water_body.
7. Every site and measurement must cite its source: the [chunk tag] it came from plus the table/figure label (e.g. "SI p2, Table S2").
8. Sampling date is essential (the model is daily): give the most specific date printed for each sample (a day if printed, else month and year, else the study period). If the paper prints a per-compound table of detection limits (LOD/MDL/LOQ/MQL), record it in lods.
9. Use the flags list for anything a human reviewer must check: data only in figures, units that look wrong, sites without coordinates, values you were unsure how to align to sites.
10. Set paper.data_origin: "primary" if the authors collected and analyzed these samples themselves; "compiled" if the values are taken from other published studies (reviews, meta-analyses, national compilations); "modelled" if they are model outputs. For compiled or modelled papers, still record what is printed, but say so.
10b. Also record water-quality parameters measured on the same samples (pH, TOC, DOC, suspended sediment/TSS/SPM, temperature, conductivity, salinity, dissolved oxygen, turbidity): include them as extra columns in value_tables with the unit in the column name (e.g. "TOC (mg/L)", "Temperature (°C)"), or for spreadsheets list their headers in table_maps.water_quality_columns. Copy values as printed.
11. Never geocode. If a site is only named (a city, a river, a plant) or only shown on a map, leave latitude/longitude empty and describe its location from the text in flags. Never use a river or city centroid. Record the coordinate system when printed (UTM zone, national grid, GCJ-02) in flags, and flag sites at or near military bases and drinking-water intakes.
11b. Dates: if a date could be read as MM/DD or DD/MM, say in flags which reading the text supports (e.g. "sampled in September 2016"). Fiscal years and seasons go in flags, not as dates.
12. Be complete. Every cell of a per-sample table counts, including non-detects: a dataset that keeps only detected values is biased and unusable. Never skip cells "for brevity". To keep output short, copy per-sample concentration tables printed in the text as value_tables: list the compound columns once, then one row per sample with its values in the same order, every cell verbatim ("0.380", "ND", "<0.05", "-", ""). Use measurements only for values that are not in such a table. Write value_tables before sites. Keep each source short (e.g. "Table S2").
13. Spreadsheet data ([sheet: ...] chunks, given as CSV) with more than about 10 samples: do NOT transcribe the cells. Describe the table in table_maps instead and the code will read every cell. Large sheets are shown truncated for this reason; a table map still covers all rows. Sites that a table map covers need no entry in sites unless the coordinates come from somewhere else (then give one site per sample name in the map, or one site named like the map's fixed sample_name)."""

TOOL = {
    "name": "record_pfas_data",
    "description": "Record all PFAS sampling sites and per-sample concentrations found in the paper.",
    "input_schema": {
        "type": "object",
        "properties": {
            "paper": {
                "type": "object",
                "properties": {
                    "first_author": {"type": "string"},
                    "year": {"type": "integer"},
                    "analysis_method": {"type": "string", "description": "the standard cited, as written (e.g. 'EPA 1633', 'ISO 21675', 'DIN 38407-42', 'EN 17892', 'ASTM D7979'), else the technique (e.g. 'SPE + LC-MS/MS')"},
                    "sampling_period_text": {"type": "string", "description": "sampling dates as printed, e.g. 'April 2019'"},
                    "country": {"type": "string"},
                    "state_or_region": {"type": "string", "description": "state, province or river basin, if given"},
                    "data_origin": {"type": "string", "enum": ["primary", "compiled", "modelled"]},
                },
                "required": ["first_author", "year"],
            },
            "sites": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sample_name": {"type": "string"},
                        "sample_type": {"type": "string"},
                        "latitude": {"type": "string"},
                        "longitude": {"type": "string"},
                        "sample_date": {"type": "string", "description": "as printed; per-site if given, else the study period"},
                        "sampling_depth_m": {"type": "string"},
                        "water_body": {"type": "string"},
                        "source": {"type": "string"},
                    },
                    "required": ["sample_name", "source"],
                },
            },
            "measurements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sample_name": {"type": "string"},
                        "sample_type": {"type": "string"},
                        "compound": {"type": "string", "description": "as printed, e.g. 'PFUA'"},
                        "value": {"type": "string", "description": "verbatim, e.g. '0.38', 'ND', '<LOQ'"},
                        "unit": {"type": "string", "description": "e.g. 'ng/L', 'pg/L', 'ng/g dw'"},
                        "source": {"type": "string"},
                    },
                    "required": ["sample_name", "compound", "value", "unit", "source"],
                },
            },
            "non_detects": {
                "type": "array",
                "description": "Compact form for non-detect cells: one entry per sample listing every compound printed as ND/<LOD/n.d./bdl for it.",
                "items": {
                    "type": "object",
                    "properties": {
                        "sample_name": {"type": "string"},
                        "sample_type": {"type": "string"},
                        "compounds": {"type": "array", "items": {"type": "string"}, "description": "as printed"},
                        "value": {"type": "string", "description": "the marker exactly as printed, e.g. 'ND', '<LOD', 'n.d.'"},
                        "unit": {"type": "string"},
                        "source": {"type": "string"},
                    },
                    "required": ["sample_name", "compounds", "value", "unit", "source"],
                },
            },
            "value_tables": {
                "type": "array",
                "description": "Per-sample concentration tables printed in the text, copied compactly: compounds once, one row of values per sample.",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "e.g. 'Table S2'"},
                        "unit": {"type": "string", "description": "e.g. 'ng/L', 'ng/g dw'"},
                        "sample_type": {"type": "string", "description": "for the whole table, unless a row gives its own"},
                        "compounds": {"type": "array", "items": {"type": "string"},
                                      "description": "column headers as printed, in order"},
                        "rows": {"type": "array", "items": {
                            "type": "object",
                            "properties": {
                                "sample_name": {"type": "string"},
                                "sample_type": {"type": "string"},
                                "values": {"type": "array", "items": {"type": "string"},
                                           "description": "verbatim, same order and length as compounds"},
                            },
                            "required": ["sample_name", "values"],
                        }},
                    },
                    "required": ["source", "unit", "compounds", "rows"],
                },
            },
            "table_maps": {
                "type": "array",
                "description": "Spreadsheet tables the code should read cell by cell. One entry per table.",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk": {"type": "string", "description": "chunk tag of the sheet, e.g. 'SI:data.xlsx p3'"},
                        "header_cells": {"type": "array", "items": {"type": "string"},
                                         "description": "2+ cells exactly as printed in the header row, used to find it"},
                        "layout": {"type": "string", "enum": ["wide", "long"],
                                   "description": "wide: one row per sample, one column per compound; long: one row per measurement"},
                        "sample_name_column": {"type": "string", "description": "header of the sample/site column"},
                        "sample_name": {"type": "string", "description": "fixed sample name when the whole sheet is one site"},
                        "sample_type": {"type": "string"},
                        "sample_type_column": {"type": "string"},
                        "date_column": {"type": "string"},
                        "latitude_column": {"type": "string"},
                        "longitude_column": {"type": "string"},
                        "depth_column": {"type": "string"},
                        "compound_columns": {"type": "array", "items": {"type": "string"},
                                             "description": "wide only; omit to use every header that names a PFAS"},
                        "compound_column": {"type": "string", "description": "long only"},
                        "value_column": {"type": "string", "description": "long only"},
                        "unit": {"type": "string", "description": "unit for every value, if not in the headers"},
                        "unit_column": {"type": "string"},
                        "water_quality_columns": {"type": "array", "items": {"type": "string"},
                                                  "description": "headers of pH, TOC, DOC, TSS, temperature, conductivity, salinity, DO columns, as printed"},
                        "zero_means": {"type": "string", "enum": ["zero", "non-detect", "unclear"],
                                       "description": "what a 0 in a value cell means, per the paper"},
                        "source": {"type": "string", "description": "e.g. 'SI Table S4'"},
                    },
                    "required": ["chunk", "header_cells", "layout", "source"],
                },
            },
            "lods": {
                "type": "array",
                "description": "Per-compound detection/quantification limits (LOD, MDL, LOQ, MQL, RL) if the paper prints them.",
                "items": {
                    "type": "object",
                    "properties": {
                        "compound": {"type": "string"},
                        "lod": {"type": "string", "description": "LOD or MDL, verbatim number"},
                        "loq": {"type": "string", "description": "LOQ, MQL or reporting limit, verbatim number"},
                        "unit": {"type": "string", "description": "as printed in the table, its header or its caption, e.g. 'ng/L'"},
                        "sample_type": {"type": "string"},
                        "source": {"type": "string"},
                    },
                    "required": ["compound", "unit", "source"],
                },
            },
            "flags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["paper", "sites", "measurements", "flags"],
    },
}


SHEET_PREVIEW_ROWS = 20
SHEET_TAIL_ROWS = 8   # footnotes ("ND = 0", units) usually sit under the data


def _preview(text: str) -> str:
    """Large sheets go to the model as header + first rows + last rows; table_maps read the rest."""
    if not text.startswith("[sheet: "):
        return text
    lines = text.split("\n")
    body = [l for l in lines[1:] if l.strip()]
    if len(body) <= SHEET_PREVIEW_ROWS + SHEET_TAIL_ROWS + 10:
        return text
    hidden = len(body) - SHEET_PREVIEW_ROWS - SHEET_TAIL_ROWS
    return "\n".join([lines[0]] + body[:SHEET_PREVIEW_ROWS]
                     + [f"... [{hidden} rows not shown; {len(body)} rows in total. "
                        "Use table_maps for this sheet; do not transcribe it.]"]
                     + body[-SHEET_TAIL_ROWS:])


def build_user_message(paper_id: str, chunks: list[Chunk]) -> str:
    parts = [f"Paper: {paper_id}\n"]
    for c in chunks:
        parts.append(f"\n===== [{c.tag}] =====\n{_preview(c.text)}")
    parts.append("\n\nExtract every sampling site and every per-sample PFAS concentration, "
                 "then call record_pfas_data.")
    return "".join(parts)


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int | None = None):
        import anthropic
        self.client = anthropic.Anthropic(max_retries=8)  # waits out rate limits (429) when papers run in parallel; reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("PFAS_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens or int(os.environ.get("PFAS_MAX_TOKENS", "32000"))

    def _call(self, paper_id: str, chunks: list[Chunk], max_tokens: int):
        # Streaming because big SI tables can produce long tool inputs.
        with self.client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=[TOOL],
            tool_choice={"type": "auto"},
            messages=[{"role": "user", "content": build_user_message(paper_id, chunks)}],
        ) as stream:
            return stream.get_final_message()

    def extract(self, paper_id: str, chunks: list[Chunk]) -> dict:
        msg = self._call(paper_id, chunks, self.max_tokens)
        # Large studies: if the output hit the cap, retry once with the ceiling
        # instead of giving up. Only generated tokens are billed, so a high cap
        # costs nothing on small papers; the wasted part is the first attempt.
        ceiling = int(os.environ.get("PFAS_MAX_TOKENS_CEILING", "64000"))
        if msg.stop_reason == "max_tokens" and ceiling > self.max_tokens:
            print(f"{paper_id}: hit {self.max_tokens} output tokens, retrying with {ceiling}")
            msg = self._call(paper_id, chunks, ceiling)
        for block in msg.content:
            if block.type == "tool_use":
                out = dict(block.input)
                out["_meta"] = {"backend": self.name, "model": self.model,
                                "input_tokens": msg.usage.input_tokens,
                                "output_tokens": msg.usage.output_tokens,
                                "stop_reason": msg.stop_reason}
                return out
        raise RuntimeError(f"{paper_id}: model did not call the tool (stop={msg.stop_reason})")


class CacheBackend:
    """Replays a saved extraction. Used for reproducible re-scoring and for
    runs where the extraction JSON was produced elsewhere."""
    name = "cache"

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def extract(self, paper_id: str, chunks: list[Chunk]) -> dict:
        f = self.cache_dir / f"{paper_id}.json"
        if not f.exists():
            raise FileNotFoundError(f"no cached extraction at {f}; run with --backend anthropic first")
        return json.loads(f.read_text(encoding="utf-8"))


def get_backend(name: str, cache_dir: Path, model: str | None = None):
    if name == "anthropic":
        return AnthropicBackend(model=model)
    if name == "cache":
        return CacheBackend(cache_dir)
    raise ValueError(name)
