# Free diagnostics for the papers_gold.yaml run. From ~/pfas_scraper:  python diagnose_gold.py
import csv, json, collections, yaml, os
import sys
CFG = sys.argv[1] if len(sys.argv) > 1 else "papers_gold.yaml"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output_gold"
CACHE = sys.argv[3] if len(sys.argv) > 3 else "extractions_gold"
cfg = yaml.safe_load(open(CFG))
root = os.path.join(os.path.dirname(CFG), cfg.get("root", "."))
for p in cfg["papers"]:
    pid = p["id"]
    f = f"{OUT}/{pid}_PFASDATA.csv"
    if not os.path.exists(f):
        continue
    print(f"\n===== {pid}")
    print("  main on disk:", os.path.exists(os.path.join(root, p["main"])), "| SI listed:", len(p.get("si", [])),
          "| SI on disk:", sum(os.path.exists(os.path.join(root, s)) for s in p.get("si", [])))
    rows = list(csv.DictReader(open(f)))
    print("  scraper names:", [r["Sample Name"] for r in rows][:8])
    print("  types:", dict(collections.Counter(r["Sample Type"] for r in rows)))
    ext = json.load(open(f"{CACHE}/{pid}.json"))
    print("  extraction:", {k: len(v) for k, v in ext.items() if isinstance(v, list)}, "| meta:", ext.get("_meta"))
    for tm in ext.get("table_maps", []) or []:
        print("   table_map:", tm.get("chunk"), "| source:", tm.get("source"), "| layout:", tm.get("layout"))
    for i in csv.DictReader(open(f"{OUT}/{pid}_issues.csv")):
        if i["level"] in ("error", "review") or "TABLE_MAP" in i["issue"]:
            print("   ", i["level"], "|", i["issue"][:160])
