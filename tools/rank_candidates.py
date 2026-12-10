"""Ranked list of candidate papers for the lab / PIs: what the API budget would be spent on, in order.

Free to run: OpenAlex search + the scraper's rule-based screen, no Claude API calls.
From ~/pfas_scraper (pfas_scraper env active):
    python tools/rank_candidates.py                         # default PFAS water/sediment query, 2005-
    python tools/rank_candidates.py --budget 200 --cost 0.30 --year-from 2010 --exclude-dois done_dois.txt
Writes candidates_ranked.xlsx: "Ranked" (spend order, cumulative cost), "Summary", "Screened out".

Papers you already want (--include-dois file: one "doi, optional note" per line) go to the top as
"requested", even if the search or the screen would not have picked them.

Score (higher = extract first), following the extraction protocol's screening priorities (section 11):
  screen decision  include +3, maybe +1 (excluded papers are listed separately, never costed)
  sampling era     published 2015 or later +2 (the model trains on 2015 onward first)
  can we get it    open access +2, Elsevier (TDM key) +1.5, other paywalled 0 (needs a manual download)
  where            priority regions +2 (default: Asia, Latin America, Canada, Africa, Oceania incl. Australia;
                   change with --priority "Asia,Africa,..."); other regions 0
                   US papers in states listed with --priority-states (data gaps) also +2
  near a source    fluorochemical plant, AFFF/firefighting, airport, military, sulfluramid, industrial park +1.5
  surface water    river/stream/lake/reservoir/estuary in the title +2, only in the abstract +1, nowhere -3
                   (tap/drinking water, groundwater, wastewater, landfill, sea-only studies sink below the budget
                   but stay listed; --surface-only moves them to their own sheet)
  how much data    sites (or samples) counted in the abstract: >=50 +2, 20-49 +1.5, 10-19 +1, fewer or unstated 0
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pfas_scraper.discover import DEFAULT_QUERY, Discoverer   # noqa: E402
from pfas_scraper.env import load_dotenv                       # noqa: E402

CONTINENT = {
    "Asia": "China Chinese Japan Japanese Korea Korean Taiwan India Indian-subcontinent Pakistan Bangladesh Nepal Sri-Lanka "
            "Vietnam Thailand Malaysia Singapore Indonesia Philippines Cambodia Laos Myanmar Mongolia Kazakhstan "
            "Uzbekistan Iran Iraq Israel Jordan Lebanon Saudi-Arabia Qatar Kuwait Oman UAE United-Arab-Emirates Turkey "
            "Hong-Kong Tibet",
    "Africa": "Africa African Nigeria Ghana Kenya Ethiopia Uganda Tanzania Rwanda South-Africa Egypt Morocco Algeria "
              "Tunisia Cameroon Senegal Zimbabwe Zambia Malawi Mozambique Botswana Namibia Madagascar Benin Togo "
              "Burkina-Faso Mali Niger Sudan Congo Angola Ivory-Coast Cote-d'Ivoire",
    "Latin America": "Brazil Brazilian Argentina Chile Peru Ecuador Colombia Venezuela Bolivia Uruguay "
                             "Paraguay Mexico Mexican Guatemala Honduras Nicaragua Costa-Rica Panama Cuba "
                             "Dominican-Republic Puerto-Rico Haiti Jamaica Amazon Patagonia Caribbean South-America Latin-America "
                             "Central-America",
    "Oceania": "Australia Australian New-Zealand Fiji Papua-New-Guinea Samoa Tonga Pacific-Islands",
    "Europe": "Europe European Germany German Sweden Swedish Norway Norwegian Denmark Finland Iceland Netherlands Dutch "
              "Belgium France French Spain Spanish Portugal Italy Italian Switzerland Austria Poland Czech Slovakia "
              "Hungary Romania Bulgaria Greece Serbia Croatia Slovenia Ireland UK United-Kingdom England Scotland Wales "
              "Britain British Estonia Latvia Lithuania Ukraine Belarus Russia Russian Baltic Rhine Danube Elbe",
    "Canada": "Canada Canadian Ontario Quebec Québec British-Columbia Alberta Manitoba Saskatchewan Nova-Scotia "
              "New-Brunswick Newfoundland Labrador Yukon Nunavut Northwest-Territories St.-Lawrence Montreal Toronto "
              "Vancouver",
    "United States": "USA U.S. United-States North-America Alaska Great-Lakes",
    "Polar": "Arctic Antarctic Antarctica Svalbard Greenland Tibetan-Plateau",
}
_PLACES = [(re.compile(r"(?<!\w)" + re.escape(w.replace("-", " ")) + r"(?!\w)"), w.replace("-", " "), cont)
           for cont, words in CONTINENT.items() for w in words.split()]
US_STATES = ("Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho "
             "Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota "
             "Mississippi Missouri Montana Nebraska Nevada New-Hampshire New-Jersey New-Mexico New-York "
             "North-Carolina North-Dakota Ohio Oklahoma Oregon Pennsylvania Rhode-Island South-Carolina South-Dakota "
             "Tennessee Texas Utah Vermont Virginia Washington West-Virginia Wisconsin Wyoming").split()
US_STATES = [w.replace("-", " ") for w in US_STATES]
# "Virginia" inside "West Virginia", "Kansas" inside "Arkansas" etc. are handled by matching longest names first
_STATE_RX = [(st, re.compile(r"(?<!\w)" + re.escape(st) + r"(?!\w)")) for st in sorted(US_STATES, key=len, reverse=True)]


def us_states(text: str) -> list[str]:
    found = []
    for st, rx in _STATE_RX:
        if rx.search(text):
            found.append(st)
            text = rx.sub(" ", text)   # so "West Virginia" does not also count as "Virginia"
    return found


_SOURCE = re.compile(r"\b(fluorochemical|fluoropolymer|manufactur\w+|industrial park|AFFF|firefighting|fire-fighting|"
                     r"aqueous film|airport|air base|military|sulfluramid|landfill|plant)\b", re.I)
_WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_WORDNUM.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                 "hundred": 100})
_COUNT = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{1,5}|" + "|".join(_WORDNUM) + r")\s+(?:[A-Za-z-]+\s+){0,3}?"
                    r"(sites?|stations?|locations?|sampling points?|rivers?|lakes?|wells?|samples?)\b", re.I)


def data_size(text: str) -> tuple[int, int]:
    """Largest site-like and sample counts stated in the abstract, e.g. '120 water samples from 45 sites'."""
    sites = samples = 0
    for num, noun in _COUNT.findall(text):
        n = int(num.replace(",", "")) if num[0].isdigit() else _WORDNUM[num.lower()]
        if n > 20000 or 1900 <= n <= 2100:   # years and other numbers that are not counts
            continue
        if n > 1000 and not noun.lower().startswith("sample"):   # "7000 private wells in the region": context, not sites
            continue
        if noun.lower().startswith("sample"):
            samples = max(samples, n)
        else:
            sites = max(sites, n)
    return sites, samples


_SURFACE = re.compile(r"\b(rivers?|riverine|streams?|creeks?|brooks?|lakes?|reservoirs?|surface waters?|"
                      r"tributar(?:y|ies)|watersheds?|catchments?|river basins?|estuar\w*|canals?|ponds?|wetlands?|"
                      r"freshwaters?)\b", re.I)
_OTHER_MATRIX = re.compile(r"\b(tap water|drinking water|potable|bottled water|groundwater|ground water|wells?|"
                           r"wastewater|sewage|effluents?|influents?|leachates?|landfills?|seawater|sea water|marine|"
                           r"ocean|coastal|sediments?|soils?|fish|biota|rain\w*|snow)\b", re.I)


_OTHER_IN_TITLE = re.compile(r"\b(tap water|drinking water|potable|bottled|groundwater|ground water|wells?|aquifers?|"
                             r"leachates?|landfills?|foam|fish|biota|sediments?|soils?|wastewater|effluents?|"
                             r"sludge|biosolids|serum|blood)\b", re.I)
# papers that are about a method, a compilation or guidelines rather than new field samples
_NOT_FIELD = re.compile(r"\b(analysis of|analytical|method\w*|workflow|inventory|guidelines?|global|worldwide|"
                        r"meta-|compil\w+|modell?ing|machine learning|policy|opinion|why)\b", re.I)


def matrix_focus(title: str, abstract: str) -> tuple[str, float]:
    other_title = sorted({m.lower() for m in _OTHER_IN_TITLE.findall(title)})
    if _SURFACE.search(title):
        if other_title and not re.search(r"\bwaters?\b", title, re.I):   # "PFAS in fish from urban rivers"
            return "surface water body, but samples: " + ", ".join(other_title[:3]), 0
        return "surface water (title)", 2
    if _SURFACE.search(abstract) and not other_title:
        return "surface water (abstract only)", 1
    if other_title:   # the title names another matrix: river water, if any, is a side sample
        return "other: " + ", ".join(other_title[:4]), -3
    other = sorted({m.lower() for m in _OTHER_MATRIX.findall(f"{title} {abstract}")})
    return ("other: " + ", ".join(other[:4])) if other else "unclear", -3


_OA = {"gold", "hybrid", "green", "bronze", "diamond"}
DEFAULT_PRIORITY = "Asia,Latin America,Canada,Africa,Oceania"


def where(text: str) -> tuple[str, str]:
    states = us_states(text)
    if states:
        text = text + " USA"   # a named state places the study in the United States
        text = re.sub(r"New Mexico", " ", text)
    hits = Counter()
    conts = {}
    for rx, name, cont in _PLACES:
        n = len(rx.findall(text))
        if n:
            hits[name] += n
            conts[name] = cont
    if not hits:
        return "", ""
    top = [n for n, _ in hits.most_common(3)]
    return ", ".join(top), conts[top[0]]


def access(row: dict) -> str:
    if (row.get("oa_status") or "").lower() in _OA:
        return "open access"
    if row["doi"].startswith("10.1016/"):
        return "Elsevier (TDM key)"
    return "paywalled: manual download"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default=DEFAULT_QUERY)
    ap.add_argument("--year-from", type=int, default=2005)
    ap.add_argument("--year-to", type=int, default=2100)
    ap.add_argument("--limit", type=int, help="cap OpenAlex results (default: all)")
    ap.add_argument("--budget", type=float, default=200.0, help="API budget in dollars")
    ap.add_argument("--cost", type=float, default=0.30, help="estimated cost per extracted paper (dollars)")
    ap.add_argument("--exclude-dois", help="text/CSV file of DOIs already in the database (one per line or a 'doi' column)")
    ap.add_argument("--priority", default=DEFAULT_PRIORITY,
                    help=f"comma-separated regions scored +2; choose from: {', '.join(CONTINENT)}")
    ap.add_argument("--priority-states", default="",
                    help='comma-separated US states with data gaps, scored +2 like priority regions, e.g. "Texas,Montana"')
    ap.add_argument("--surface-only", action="store_true",
                    help="list papers with no surface-water term on their own sheet instead of ranking them")
    ap.add_argument("--include-dois", help='file of DOIs to put first, one per line: "10.xxxx/yyyy, optional note"')
    ap.add_argument("--out", default="candidates_ranked.xlsx")
    args = ap.parse_args()
    load_dotenv()
    priority = {x.strip() for x in args.priority.split(",") if x.strip()}
    gap_states = {x.strip() for x in args.priority_states.split(",") if x.strip()}
    bad_states = gap_states - set(US_STATES)
    if bad_states:
        sys.exit(f"unknown state(s) {sorted(bad_states)}; spell them out, e.g. 'North Carolina'")
    unknown = priority - set(CONTINENT)
    if unknown:
        sys.exit(f"unknown region(s) {sorted(unknown)}; choose from: {', '.join(CONTINENT)}")

    done = set()
    if args.exclude_dois:
        for line in Path(args.exclude_dois).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"10\.\d{4,9}/\S+", line)
            if m:
                done.add(m.group(0).rstrip(",;\"'").lower())

    requested: dict[str, str] = {}
    if args.include_dois:
        for line in Path(args.include_dois).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"10\.\d{4,9}/[^\s,;]+", line)
            if m:
                requested[m.group(0).rstrip(".").lower()] = line[m.end():].strip(" ,;\t")

    print("searching OpenAlex (free) ...")
    disc = Discoverer()
    rows = disc.search(args.query, years=(args.year_from, args.year_to), limit=args.limit)
    missing = [d for d in requested if d not in {r["doi"].lower() for r in rows}]
    if missing:   # requested papers the search did not return: look them up directly
        from pfas_scraper.discover import abstract_text, screen
        for i in range(0, len(missing), 50):
            j = disc._get({"filter": "doi:" + "|".join(missing[i:i + 50]), "per-page": 50,
                           "select": "doi,title,publication_year,open_access,ids,abstract_inverted_index,primary_location"})
            for w in j.get("results", []):
                title, abstract = w.get("title") or "", abstract_text(w.get("abstract_inverted_index"))
                journal = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "") or ""
                decision, reason = screen(title, abstract, journal)
                rows.append({"doi": (w.get("doi") or "").replace("https://doi.org/", ""), "title": title,
                             "year": w.get("publication_year"), "abstract": abstract, "journal": journal,
                             "oa_status": (w.get("open_access") or {}).get("oa_status", ""),
                             "has_pmcid": bool((w.get("ids") or {}).get("pmcid")), "decision": decision, "reason": reason})
        found = {r["doi"].lower() for r in rows}
        for d in missing:
            if d not in found:
                print(f"note: requested DOI not found in OpenAlex: {d}")
    ranked, screened_out, not_surface, already = [], [], [], 0
    for r in rows:
        r["requested"] = requested.get(r["doi"].lower())
        if r["doi"].lower() in done and r["requested"] is None:
            already += 1
            continue
        places, cont = where(f"{r['title']} {r.get('abstract', '')}")
        states = us_states(f"{r['title']} {r.get('abstract', '')}") if cont == "United States" else []
        n_sites, n_samples = data_size(f"{r['title']} {r.get('abstract', '')}")
        r.update(n_sites=n_sites, n_samples=n_samples)
        r.update(places=places, continent=cont, access=access(r), us_states=", ".join(states),
                 gap_state=bool(gap_states & set(states)),
                 source_hint=", ".join(sorted({m.lower() for m in _SOURCE.findall(f"{r['title']} {r.get('abstract', '')}")})))
        if r["decision"] == "exclude" and r["requested"] is None:
            screened_out.append(r)
            continue
        r["matrix"], matrix_pts = matrix_focus(r["title"] or "", r.get("abstract", ""))
        if args.surface_only and matrix_pts < 0 and r["requested"] is None:
            not_surface.append(r)
            continue
        score = 3 if r["decision"] == "include" else 1
        score += matrix_pts
        r["study_type"] = "method/compilation?" if _NOT_FIELD.search(r["title"] or "") else ""
        score -= 2 if r["study_type"] else 0
        score += 2 if (r.get("year") or 0) >= 2015 else 0
        score += {"open access": 2, "Elsevier (TDM key)": 1.5}.get(r["access"], 0)
        score += 2 if (cont in priority or r["gap_state"]) else 0
        score += 1.5 if r["source_hint"] else 0
        size = max(r["n_sites"], r["n_samples"])   # sites and samples weigh the same: one site sampled 100x is time-series data
        score += 2 if size >= 50 else 1.5 if size >= 20 else 1 if size >= 10 else 0
        r["score"] = score + (100 if r["requested"] is not None else 0)   # requested papers first
        ranked.append(r)
    ranked.sort(key=lambda r: (-r["score"], -(r.get("year") or 0)))

    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ranked"
    cols = ["rank", "score", "requested", "est_observations", "sites_in_abstract", "samples_in_abstract", "est_cost_usd",
            "cumulative_usd", "within_budget", "year", "region", "us_states", "matrix", "study_type", "places_named",
            "access", "near_source", "screen", "screen_reason", "journal", "title", "doi"]
    ws.append(cols)
    total, n_budget = 0.0, 0
    for i, r in enumerate(ranked, 1):
        cost = args.cost if r["access"] != "paywalled: manual download" else 0.0   # costs only once downloaded
        total += cost
        inside = total <= args.budget
        n_budget += inside and cost > 0
        r["in_budget"] = inside and cost > 0
        obs = max(r["n_sites"], r["n_samples"])
        obs = f"{obs} (check)" if obs and obs >= 1000 else obs
        req = r.get("requested")
        ws.append([i, r["score"], ("yes" + (f": {req}" if req else "")) if req is not None else "", obs or "not stated", r["n_sites"] or "", r["n_samples"] or "", cost, round(total, 2),
                   "yes" if inside else "", r.get("year"), r["continent"], r["us_states"], r["matrix"], r["study_type"], r["places"], r["access"], r["source_hint"], r["decision"], r["reason"], r.get("journal"),
                   r["title"], f"https://doi.org/{r['doi']}"])
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    sm = wb.create_sheet("Summary")
    sm.append(["Query", args.query])
    yrs = [r.get("year") for r in ranked if r.get("year")]
    sm.append(["Search filter: publication years", f"{args.year_from} or later" if args.year_to >= 2100
               else f"{args.year_from}-{args.year_to}"])
    sm.append(["Ranked papers: publication years", f"{min(yrs)}-{max(yrs)}" if yrs else "n/a"])
    sm.append(["Found in OpenAlex", len(rows)])
    sm.append(["Already in the database (excluded)", already])
    sm.append(["Screened out (no field data: reviews, treatment, exposure, ...)", len(screened_out)])
    if args.surface_only:
        sm.append(["Not surface water (own sheet, not costed)", len(not_surface)])
    sm.append(["Requested papers (listed first)", sum(r.get("requested") is not None for r in ranked)])
    sm.append(["Candidates ranked", len(ranked)])
    sm.append(["Assumed cost per paper (USD)", args.cost])
    sm.append(["Budget (USD)", args.budget])
    sm.append(["Priority regions (+2)", ", ".join(sorted(priority))])
    sm.append(["Priority US states (+2)", ", ".join(sorted(gap_states)) or "none given"])
    sm.append(["Papers covered by the budget (fetchable automatically)", n_budget])
    sm.append(["Cost to extract every fetchable candidate (USD)", round(total, 2)])
    inb = [r for r in ranked if r.get("in_budget")]
    counted = [max(r["n_sites"], r["n_samples"]) for r in inb if max(r["n_sites"], r["n_samples"])]
    sm.append(["Within budget: papers whose abstract states a site/sample count", f"{len(counted)} of {len(inb)}"])
    sm.append(["Within budget: sites/samples stated in those abstracts (sum)", sum(counted)])
    if counted:
        med = sorted(counted)[len(counted) // 2]
        sm.append(["Within budget: median sites/samples per paper (stated)", med])
        sm.append(["Within budget: rough total incl. papers without a stated count (median x papers)",
                   sum(counted) + med * (len(inb) - len(counted))])
    sm.append([])
    sm.append(["Candidates by region", "count", "within budget"])
    in_budget = Counter(r["continent"] or "not named in title/abstract" for r in ranked if r.get("in_budget"))
    for k, v in Counter(r["continent"] or "not named in title/abstract" for r in ranked).most_common():
        sm.append([k, v, in_budget.get(k, 0)])
    sm.append([])
    sm.append(["US candidates by state", "count", "within budget"])
    st_all, st_in = Counter(), Counter()
    for r in ranked:
        for st in filter(None, r["us_states"].split(", ")):
            st_all[st] += 1
            st_in[st] += bool(r.get("in_budget"))
    for k, v in st_all.most_common():
        sm.append([k + (" (priority)" if k in gap_states else ""), v, st_in[k]])
    sm.append([])
    sm.append(["Candidates by matrix focus", "count", "within budget"])
    mx_in = Counter(r["matrix"].split(":")[0] for r in ranked if r.get("in_budget"))
    for k, v in Counter(r["matrix"].split(":")[0] for r in ranked).most_common():
        sm.append([k, v, mx_in.get(k, 0)])
    sm.append([])
    sm.append(["Candidates by access", "count"])
    for k, v in Counter(r["access"] for r in ranked).most_common():
        sm.append([k, v])
    sm.append([])
    sm.append(["Notes"])
    sm.append(["Costs are estimates from test runs (about $0.20-0.50 per paper; Message Batches halve this)."])
    sm.append(["Observations = the larger of the site and sample counts stated in the abstract; many abstracts state none."])
    sm.append(["Paywalled non-Elsevier papers cost nothing until someone downloads them through the library."])
    sm.append(["Screen decisions are rule-based on title/abstract; 'maybe' papers can be dropped by hand."])
    sm.column_dimensions["A"].width = 62

    so = wb.create_sheet("Screened out")
    so.append(["reason", "year", "journal", "title", "doi"])
    for r in screened_out:
        so.append([r["reason"], r.get("year"), r.get("journal"), r["title"], f"https://doi.org/{r['doi']}"])
    if not_surface:
        ns = wb.create_sheet("Not surface water")
        ns.append(["matrix", "year", "journal", "title", "doi"])
        for r in not_surface:
            ns.append([r["matrix"], r.get("year"), r.get("journal"), r["title"], f"https://doi.org/{r['doi']}"])
    wb.save(args.out)
    print(f"{len(rows)} found, {already} already in database, {len(screened_out)} screened out, {len(ranked)} ranked;\n"
          + (f"{len(not_surface)} not surface water (own sheet); " if args.surface_only else "") +
          f"${args.budget:g} at ${args.cost:.2f}/paper covers the top {n_budget} fetchable papers -> {args.out}")


if __name__ == "__main__":
    main()
