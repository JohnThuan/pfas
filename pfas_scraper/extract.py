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
9. Use the flags list for anything a human reviewer must check: data only in figures, units that look wrong, sites without coordinates, values you were unsure how to align to sites."""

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
                    "analysis_method": {"type": "string", "description": "e.g. 'EPA 1633', 'SPE + LC-MS/MS'"},
                    "sampling_period_text": {"type": "string", "description": "sampling dates as printed, e.g. 'April 2019'"},
                    "country": {"type": "string"},
                    "state_or_region": {"type": "string", "description": "state, province or river basin, if given"},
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


def build_user_message(paper_id: str, chunks: list[Chunk]) -> str:
    parts = [f"Paper: {paper_id}\n"]
    for c in chunks:
        parts.append(f"\n===== [{c.tag}] =====\n{c.text}")
    parts.append("\n\nExtract every sampling site and every per-sample PFAS concentration, "
                 "then call record_pfas_data.")
    return "".join(parts)


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int = 32000):
        import anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("PFAS_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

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
        return json.loads(f.read_text())


def get_backend(name: str, cache_dir: Path, model: str | None = None):
    if name == "anthropic":
        return AnthropicBackend(model=model)
    if name == "cache":
        return CacheBackend(cache_dir)
    raise ValueError(name)
