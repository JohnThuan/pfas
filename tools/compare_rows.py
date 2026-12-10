# Free: print your sheet and the scraper side by side for a few sites of one paper.
# From ~/pfas_scraper:  python compare_rows.py fetched_gold_doi/papers_auto.yaml output_gold_doi Silva 1 7 16
import csv, sys, yaml
from pfas_scraper.schema import load_schema
from pfas_scraper.validate import load_gold, _skey
cfg_path, out_dir, who, *sites = sys.argv[1:]
s = load_schema("data_src/Data + Data Sources/Global PFAS Database.xlsx")
paper = next(p for p in yaml.safe_load(open(cfg_path))["papers"] if who.lower() in p["id"].lower())
gold = load_gold(paper["gold"], s)
pred = list(csv.DictReader(open(f"{out_dir}/{paper['id']}_PFASDATA.csv")))
for site in sites:
    g = [r for r in gold if _skey(r["Sample Name"]) == _skey(site)]
    p = [r for r in pred if _skey(r["Sample Name"]) == _skey(site)]
    print(f"\n=== site {site}: {len(g)} gold row(s), {len(p)} scraper row(s)")
    for r in g[:2]:
        print("  gold   :", r.get("Sample Type"), r.get("Sample Date (MM/DD/YYY)"))
    for r in p[:3]:
        print("  scraper:", r.get("Sample Type"), r.get("Sample Date (MM/DD/YYY)"), "| source cols:", r.get("Water Body"))
    for c in s.compounds:
        gv = [r.get(c) for r in g]
        pv = [r.get(c) for r in p]
        if any(v not in (None, "") for v in gv + pv):
            print(f"  {c:12s} gold={gv}  scraper={pv}")
