"""Ranked list of candidate papers for the lab / PIs: what the API budget would be spent on, in order.

Free to run: OpenAlex search + the scraper's rule-based screen, no Claude API calls.
From ~/pfas_scraper (pfas_scraper env active):
    python tools/rank_candidates.py                         # default PFAS water/sediment query, 2005-
    python tools/rank_candidates.py --budget 200 --cost 0.30 --year-from 2010 --exclude-dois done_dois.txt
Writes candidates_ranked.xlsx: "Ranked" (spend order, cumulative cost), "Summary", "Screened out".

Score (higher = extract first), following the extraction protocol's screening priorities (section 11):
  screen decision  include +3, maybe +1 (excluded papers are listed separately, never costed)
  sampling era     published 2015 or later +2 (the model trains on 2015 onward first)
  can we get it    open access +2, Elsevier (TDM key) +1.5, other paywalled 0 (needs a manual download)
  where            Asia, Africa, South/Central America, Oceania +2 (under-sampled); Europe +1
  near a source    fluorochemical plant, AFFF/firefighting, airport, military, sulfluramid, industrial park +1.5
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
    "South/Central America": "Brazil Brazilian Argentina Chile Peru Ecuador Colombia Venezuela Bolivia Uruguay "
                             "Paraguay Mexico Mexican Guatemala Honduras Nicaragua Costa-Rica Panama Cuba "
                             "Dominican-Republic Puerto-Rico Haiti Jamaica Amazon Patagonia Caribbean South-America Latin-America "
                             "Central-America",
    "Oceania": "Australia Australian New-Zealand Fiji Papua-New-Guinea Samoa Tonga Pacific-Islands",
    "Europe": "Europe European Germany German Sweden Swedish Norway Norwegian Denmark Finland Iceland Netherlands Dutch "
              "Belgium France French Spain Spanish Portugal Italy Italian Switzerland Austria Poland Czech Slovakia "
              "Hungary Romania Bulgaria Greece Serbia Croatia Slovenia Ireland UK United-Kingdom England Scotland Wales "
              "Britain British Estonia Latvia Lithuania Ukraine Belarus Russia Russian Baltic Rhine Danube Elbe",
    "North America": "USA U.S. United-States North-America Canada Canadian Great-Lakes Alaska",
    "Polar": "Arctic Antarctic Antarctica Svalbard Greenland Tibetan-Plateau",
}
_PLACES = [(re.compile(r"(?<!\w)" + re.escape(w.replace("-", " ")) + r"(?!\w)"), w.replace("-", " "), cont)
           for cont, words in CONTINENT.items() for w in words.split()]
_SOURCE = re.compile(r"\b(fluorochemical|fluoropolymer|manufactur\w+|industrial park|AFFF|firefighting|fire-fighting|"
                     r"aqueous film|airport|air base|military|sulfluramid|landfill|plant)\b", re.I)
_OA = {"gold", "hybrid", "green", "bronze", "diamond"}
_UNDERSAMPLED = {"Asia", "Africa", "South/Central America", "Oceania"}


def where(text: str) -> tuple[str, str]:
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
    ap.add_argument("--out", default="candidates_ranked.xlsx")
    args = ap.parse_args()
    load_dotenv()

    done = set()
    if args.exclude_dois:
        for line in Path(args.exclude_dois).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"10\.\d{4,9}/\S+", line)
            if m:
                done.add(m.group(0).rstrip(",;\"'").lower())

    print("searching OpenAlex (free) ...")
    rows = Discoverer().search(args.query, years=(args.year_from, args.year_to), limit=args.limit)
    ranked, screened_out, already = [], [], 0
    for r in rows:
        if r["doi"].lower() in done:
            already += 1
            continue
        places, cont = where(f"{r['title']} {r.get('abstract', '')}")
        r.update(places=places, continent=cont, access=access(r),
                 source_hint=", ".join(sorted({m.lower() for m in _SOURCE.findall(f"{r['title']} {r.get('abstract', '')}")})))
        if r["decision"] == "exclude":
            screened_out.append(r)
            continue
        score = 3 if r["decision"] == "include" else 1
        score += 2 if (r.get("year") or 0) >= 2015 else 0
        score += {"open access": 2, "Elsevier (TDM key)": 1.5}.get(r["access"], 0)
        score += 2 if cont in _UNDERSAMPLED else (1 if cont == "Europe" else 0)
        score += 1.5 if r["source_hint"] else 0
        r["score"] = score
        ranked.append(r)
    ranked.sort(key=lambda r: (-r["score"], -(r.get("year") or 0)))

    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ranked"
    cols = ["rank", "score", "est_cost_usd", "cumulative_usd", "within_budget", "year", "continent", "places_named",
            "access", "near_source", "screen", "screen_reason", "journal", "title", "doi"]
    ws.append(cols)
    total, n_budget = 0.0, 0
    for i, r in enumerate(ranked, 1):
        cost = args.cost if r["access"] != "paywalled: manual download" else 0.0   # costs only once downloaded
        total += cost
        inside = total <= args.budget
        n_budget += inside and cost > 0
        ws.append([i, r["score"], cost, round(total, 2), "yes" if inside else "", r.get("year"), r["continent"],
                   r["places"], r["access"], r["source_hint"], r["decision"], r["reason"], r.get("journal"),
                   r["title"], f"https://doi.org/{r['doi']}"])
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    sm = wb.create_sheet("Summary")
    sm.append(["Query", args.query])
    sm.append(["Years", f"{args.year_from}-{args.year_to}"])
    sm.append(["Found in OpenAlex", len(rows)])
    sm.append(["Already in the database (excluded)", already])
    sm.append(["Screened out (no field data: reviews, treatment, exposure, ...)", len(screened_out)])
    sm.append(["Candidates ranked", len(ranked)])
    sm.append(["Assumed cost per paper (USD)", args.cost])
    sm.append(["Budget (USD)", args.budget])
    sm.append(["Papers covered by the budget (fetchable automatically)", n_budget])
    sm.append(["Cost to extract every fetchable candidate (USD)", round(total, 2)])
    sm.append([])
    sm.append(["Candidates by continent", "count"])
    for k, v in Counter(r["continent"] or "not named in title/abstract" for r in ranked).most_common():
        sm.append([k, v])
    sm.append([])
    sm.append(["Candidates by access", "count"])
    for k, v in Counter(r["access"] for r in ranked).most_common():
        sm.append([k, v])
    sm.append([])
    sm.append(["Notes"])
    sm.append(["Costs are estimates from test runs (about $0.20-0.50 per paper; Message Batches halve this)."])
    sm.append(["Paywalled non-Elsevier papers cost nothing until someone downloads them through the library."])
    sm.append(["Screen decisions are rule-based on title/abstract; 'maybe' papers can be dropped by hand."])
    sm.column_dimensions["A"].width = 62

    so = wb.create_sheet("Screened out")
    so.append(["reason", "year", "journal", "title", "doi"])
    for r in screened_out:
        so.append([r["reason"], r.get("year"), r.get("journal"), r["title"], f"https://doi.org/{r['doi']}"])
    wb.save(args.out)
    print(f"{len(rows)} found, {already} already in database, {len(screened_out)} screened out, {len(ranked)} ranked;\n"
          f"${args.budget:g} at ${args.cost:.2f}/paper covers the top {n_budget} fetchable papers -> {args.out}")


if __name__ == "__main__":
    main()
