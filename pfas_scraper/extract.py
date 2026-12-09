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
2. Copy concentration values EXACTLY as printed, including censoring markers: "0.38", "ND", "<LOQ", "<0.05", "n.d.", "<MQL". Do not convert units.
3. Extract per-sample (per-site) values only. Skip summary rows (min/max/mean/median/sum/detection frequency) and skip totals like ΣPFAS.
4. Sites: give every sampling site you can identify with its sample name exactly as printed. Give coordinates exactly as printed (decimal, or degrees-minutes-seconds text); do not invent coordinates for sites that have none.
5. Sample type must be one of: Surface Water, Ground Water, Tap Water, Waste Water (Unsepecified), Ocean_Marine_or_Sea, Sediment or Soil, Rain Water, Snow, Landfill Leachate, Fish Tissue, Other. Rivers, lakes, streams, reservoirs and estuaries are Surface Water. Seawater is Ocean_Marine_or_Sea. Drinking water is Tap Water. Any wastewater (influent or effluent) is Waste Water (Unsepecified).
6. If one site was sampled at multiple times or in multiple media, use separate sample entries. Different media: same sample_name, different sample_type. Different sampling events: append an underscore suffix in the lab's convention, e.g. "LVW2_winter", "LVW2_summer", "S3_2018".
7. Every site and measurement must cite its source: the [chunk tag] it came from plus the table/figure label (e.g. "SI p2, Table S2").
8. Sampling date is essential (the model is daily): give the most specific date printed for each sample (a day if printed, else month and year, else the study period). If the paper prints a per-compound table of detection limits (LOD/MDL/LOQ/MQL), record it in lods.
9. Use the flags list for anything a human reviewer must check: data only in figures, units that look wrong, sites without coordinates, values you were unsure how to align to sites.
10. Set paper.data_origin: "primary" if the authors collected and analyzed these samples themselves; "compiled" if the values are taken from other published studies (reviews, meta-analyses, national compilations); "modelled" if they are model outputs. For compiled or modelled papers, still record what is printed, but say so.
11. Never geocode. If a site is only named (a city, a river, a plant) or only shown on a map, leave latitude/longitude empty.
12. Be complete. Every cell of a per-sample table counts, including non-detects: a dataset that keeps only detected values is biased and unusable. Never skip cells "for brevity". To keep output short, record a sample's non-detect cells as ONE non_detects entry listing those compounds, instead of one measurement each. Cells that mean "not analyzed" (blank, "-", "NA", "n.a.") are not non-detects: leave them out.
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
                        "unit": {"type": "string"},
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


SHEET_PREVIEW_ROWS = 40
SHEET_TAIL_ROWS = 12   # footnotes ("ND = 0", units) usually sit under the data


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
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("PFAS_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens or int(os.environ.get("PFAS_MAX_TOKENS", "32000"))

    def extract(self, paper_id: str, chunks: list[Chunk]) -> dict:
        # Streaming because big SI tables can produce long tool inputs.
        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            tools=[TOOL],
            tool_choice={"type": "auto"},
            messages=[{"role": "user", "content": build_user_message(paper_id, chunks)}],
        ) as stream:
            msg = stream.get_final_message()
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
