"""Lab template + compound dictionary, loaded from the Global PFAS Database workbook.

Nothing here is hardcoded except a fallback path: the column order and the
compound aliases come straight from the lab's own sheet, so if RV adds a
compound or renames a column, the scraper picks it up automatically.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import openpyxl

# Columns that come before the compound columns in the Global Data Template.
META_COLS = [
    "Article (Author et al YYYY)", "Sample Name", "Sample Type", "Latitude",
    "Longitude", "Sampling Year", "Sampling Month", "Sample Date (MM/DD/YYY)",
    "Sample Time", "Analysis Method", "Streamflow (m3/s)", "Sampling Depth (m)",
    "Units",
]
TRAILING_COLS = ["pH", "TOC (mg/L)", "DOC (mg/L)", "Suspended Sediment"]

# Sample-type vocabulary seen across the lab's hand-extracted sheets.
# Spelled exactly as in the lab's hand-extracted sheets (including their
# "Unsepecified" typo) so scraped rows group with existing rows. Protocol section 5 splits
# wastewater into Effluent and Influent; "(Unsepecified)" is kept only when the paper does not say which.
SAMPLE_TYPES = [
    "Surface Water", "Ground Water", "Tap Water", "Waste Water Effluent", "Waste Water Influent",
    "Waste Water (Unsepecified)",
    "Ocean_Marine_or_Sea", "Sediment or Soil", "Rain Water", "Snow",
    "Landfill Leachate", "Fish Tissue", "Other",
]

# Analysis-method vocabulary used in the lab's sheets.
METHOD_UNNAMED = "Unnamed_SPE_LCMS_MS"
METHOD_UNKNOWN = "Undisclosed"

# The template uses "GenX" but the compound list calls it HFPO_DA; and the
# compound list's "4:2FTS" is "4:2 FTS" in the template. Map list -> template.
_LIST_TO_TEMPLATE = {"HFPO_DA": "GenX", "4:2FTS": "4:2 FTS", "6:2FTS": "6:2 FTS",
                     "8:2FTS": "8:2 FTS", "10:2FTS": "10:2 FTS"}

# Common spellings the sheet doesn't list but papers use constantly.
_EXTRA_ALIASES = {
    # Protocol section 2. Linear-only PFOS ("L-PFOS") is NOT an alias: linear alone is never the total.
    "PFOS": ["PFOS (total)", "total PFOS"],
    "PFUnDA": ["PFUA", "PFUdA", "PFUnA", "PFUdDA"],
    "PFDoA": ["PFDoDA"],
    "PFDoS": ["PFDoDS"],
    "PFTrDA": ["PFTriDA", "PFTrA"],
    "PFTeDA": ["PFTDA", "PFTeA"],
    "PFHxDA": ["PFHxDA"],
    "PFODA": ["PFOcDA"],
    "GenX": ["HFPO-DA", "HFPO_DA", "HFPODA"],
    "PFMOPrA": ["PFMPA"],
    "PFMOBA": ["PFMBA"],
    "ADONA": ["NaDONA", "DONA"],
    "9-Cl-PF3ONS": ["6:2 Cl-PFESA", "6:2 Cl-PFAES", "F-53B (major)", "F-53B major", "6:2 F53B", "6:2 F-53B", "9Cl-PF3ONS"],
    "11-Cl-PF3OUdS": ["8:2 Cl-PFESA", "8:2 Cl-PFAES", "F-53B (minor)", "F-53B minor", "8:2 F53B", "8:2 F-53B",
                      "11Cl-PF3OUdS"],
    "NMeFOSAA": ["N-MeFOSAA", "MeFOSAA"],
    "NEtFOSAA": ["N-EtFOSAA", "EtFOSAA"],
    "NMeFOSA": ["N-MeFOSA", "MeFOSA"],
    "N-EtFOSA": ["NEtFOSA", "EtFOSA"],
    "N-MeFOSE": ["NMeFOSE", "MeFOSE"],
    "N-EtFOSE": ["NEtFOSE", "EtFOSE"],
    "PFOSA": ["FOSA"],
    "PFECHS": ["PFEtCHxS"],
    "4:2 FTS": ["4:2 FTSA", "4:2FTS", "4:2FTSA"],
    "6:2 FTS": ["6:2 FTSA", "6:2FTS", "6:2FTSA"],
    "8:2 FTS": ["8:2 FTSA", "8:2FTS", "8:2FTSA"],
    "10:2 FTS": ["10:2 FTSA", "10:2FTS", "10:2FTSA"],
}


# "L-PFOS", "br-PFOA", "lin-PFHxS", "PFOS (linear)", "branched PFOS". N-MeFOSAA etc. are not isomers.
_ISOMER = re.compile(r"^\s*(?:l|lin|br)[-_ ]|\b(?:linear|branched|isomers?)\b|\(\s*(?:l|br|lin)\s*\)", re.I)
# ...but both forms together, or a sum of isomers, IS the total: "PFOS (linear + branched)", "total PFOS isomers"
_LIN = re.compile(r"\blinear\b|\b(?:l|lin)\b", re.I)
_BR = re.compile(r"\bbranched\b|\bbr\b", re.I)
_SUM_OF_ISOMERS = re.compile(r"(?=.*(?:\b(?:sum|total)\b|[\u03a3\u2211]))(?=.*\bisomers?\b)", re.I)
_ISOMER_WORDS = re.compile(r"\b(?:sum|total|of|linear|branched|and|isomers?|l|lin|br)\b[-_]?|[\u03a3\u2211()\[\]+&,/]", re.I)


def isomer_total_name(raw: str) -> str | None:
    """'PFOS (linear + branched)' -> 'PFOS'; None when the name is not a total of isomers."""
    if not ((_LIN.search(raw) and _BR.search(raw)) or _SUM_OF_ISOMERS.search(raw)):
        return None
    return " ".join(dict.fromkeys(_ISOMER_WORDS.sub(" ", raw).split()))


def _key(name: str) -> str:
    """Normalize a compound spelling for lookup: case, spaces, dashes, ':'."""
    s = name.strip().lower()
    s = s.replace("–", "-").replace("−", "-")
    s = re.sub(r"[\s_\-]+", "", s)
    s = s.replace("acid", "").replace("ate", "")  # sulfonate/sulfonic -> same
    return s


@dataclass(frozen=True)
class LabSchema:
    columns: tuple[str, ...]        # exact template header order
    compounds: tuple[str, ...]      # compound columns, template spelling
    alias_index: dict               # normalized alias -> template compound

    def canonical_compound(self, raw: str) -> str | None:
        if not raw:
            return None
        total = isomer_total_name(raw)
        if total:
            return self.alias_index.get(_key(total))
        if _ISOMER.search(raw):   # protocol section 2: an isomer is never the total; kept as its own column
            return None
        k = _key(raw)
        if k in self.alias_index:
            return self.alias_index[k]
        # strip common decorations: "PFOS (ng/L)", "Σ...", "L-"
        k2 = _key(re.sub(r"\(.*?\)", "", raw))
        if k2 in self.alias_index:
            return self.alias_index[k2]
        # "ΣPFOS" = total of one compound's isomers (protocol section 2: the reported total)
        k3 = _key(re.sub(r"^\s*[\u03a3\u2211]\s*", "", re.sub(r"\(.*?\)", "", raw)))
        return self.alias_index.get(k3)

    def is_isomer(self, raw: str) -> bool:
        """One isomer form of a template compound: 'L-PFOS', 'PFOS (branched)'."""
        if not raw or not _ISOMER.search(raw) or isomer_total_name(raw):
            return False
        return _key(" ".join(_ISOMER_WORDS.sub(" ", raw).split())) in self.alias_index


DEFAULT_DB = Path(__file__).resolve().parent.parent / "data_src" / "Data + Data Sources" / "Global PFAS Database.xlsx"


@lru_cache(maxsize=4)
def load_schema(db_path: str | Path = DEFAULT_DB) -> LabSchema:
    wb = openpyxl.load_workbook(db_path, read_only=True, data_only=True)

    header = [c for c in next(wb["Global Data Template"].iter_rows(max_row=1, values_only=True)) if c]
    compounds = [c for c in header if c not in META_COLS and c not in TRAILING_COLS]

    alias_index: dict[str, str] = {}
    for comp in compounds:
        alias_index[_key(comp)] = comp

    rows = list(wb["Compound List"].iter_rows(max_row=4, values_only=True))
    names, others, pubchem = rows[0], rows[1], rows[2]
    for j in range(1, len(names)):
        name = names[j]
        if not name or "dont use" in str(name).lower():
            continue
        target = _LIST_TO_TEMPLATE.get(name, name)
        if target not in compounds:
            continue
        alias_index.setdefault(_key(name), target)
        for blob in (others[j], pubchem[j]):
            if not blob:
                continue
            for a in re.split(r"[,;\n\r]+", str(blob)):
                a = a.strip()
                if len(a) >= 3 and not re.fullmatch(r"[\d\-]+", a) and a.upper() != 'USE "PFMOBA"':
                    alias_index.setdefault(_key(a), target)
    for target, extra in _EXTRA_ALIASES.items():
        if target in compounds:
            for a in extra:
                alias_index.setdefault(_key(a), target)

    return LabSchema(tuple(header), tuple(compounds), alias_index)
