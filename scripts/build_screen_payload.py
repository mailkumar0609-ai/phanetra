import json, csv, zlib, base64

CTX_KEEP = ["pos__GSM9367324_11A","pos__GSM9367330_1A","pos__GSM9367326_12A",
            "pos__GSM9367327_12B","neu__BCPAP","neu__IHH4"]
rows = [json.loads(l) for l in open('out/contexts_gpnmb.jsonl')]
ctxs = [r for r in rows if r['context'] in CTX_KEEP]
assert len(ctxs) == 6, [r['context'] for r in rows]

TRUTH = ["NVP-BHG712","MARIMASTAT","DMH-1","TESAGLITAZAR","TGX-221"]
lib = list(csv.DictReader(open('data/compounds_priority.csv')))
by = {r['compound']: r for r in lib}
for t in TRUTH:
    assert t in by, t
picked = [by[t] for t in TRUTH]
seen = set(TRUTH)
for r in lib:
    if len(picked) >= 60: break
    if r['compound'] in seen: continue
    picked.append(r); seen.add(r['compound'])
assert len(picked) == 60

compounds = [{"n": r['compound'], "c": r['concentration'], "m": r['mechanism']} for r in picked]
ctx_out = [{"id": r['context'], "arm": r['arm'], "src": r['source'], "mg": r['mean_global']} for r in ctxs]

DATA = {"ctx": ctx_out, "cmpd": compounds, "truth": TRUTH}

BODY = r'''
import os, json, time, gc, torch
W = ["GPNMB","MSLN","ERBB2","CD276","CLDN18","DLL3","TACSTD2","EGFR",
     "HLA-A","HLA-B","HLA-C","B2M","TAP1","TAP2","NLRC5","PSMB8","PSMB9",
     "IL2","IFNG","GZMB","PRF1","TNF","IL7R","TCF7","SELL","BCL2"]
PRE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
       "to the perturbation under the stated experimental conditions. "
       "You are given the dataset-wide average prediction in 'Mean Global prediction:' "
       "and you need to predict the residual from that mean to the true final expression.")
def build(pert, src, mg):
    return (PRE + "\n\n" + pert + "\n\nSource: " + src +
            "\n\nMean Global prediction: " + mg + "\nTarget: ")
def parse(txt):
    up, dn = [], []
    for tok in txt.split():
        if tok.startswith("+"):
            g = tok[1:].upper()
            if g: up.append(g)
        elif tok.startswith("-"):
            g = tok[1:].upper()
            if g: dn.append(g)
    return up, dn

OUT = "/content/phanetra_gpnmb.jsonl"
done = set()
if os.path.exists(OUT):
    for ln in open(OUT):
        try: r = json.loads(ln); done.add((r["cmpd"], r["ctx"]))
        except Exception: pass
print("resuming, already done:", len(done), flush=True)

pairs = [(c, x) for c in D["cmpd"] for x in D["ctx"]]
todo = [p for p in pairs if (p[0]["n"], p[1]["id"]) not in done]
print("total pairs", len(pairs), "todo", len(todo), flush=True)

t0 = time.time(); fh = open(OUT, "a")
for i, (c, x) in enumerate(todo):
    pert = ("Perturbation: " + c["n"] + " at " + c["c"] +
            ". Mechanism: " + c["m"] + ". Cell line: " + x["id"].split("__")[1] + ".")
    p = build(pert, x["src"], x["mg"])
    ids = tok(p, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=256, do_sample=True,
                           temperature=0.7, top_k=64, top_p=0.95,
                           pad_token_id=tok.eos_token_id)
    txt = tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    up, dn = parse(txt)
    rk = {}
    for j, g in enumerate(up):
        if g in W: rk[g] = j + 1
    for j, g in enumerate(dn):
        if g in W: rk[g] = -(j + 1)
    rec = {"cmpd": c["n"], "ctx": x["id"], "arm": x["arm"],
           "n_up": len(up), "n_dn": len(dn),
           "rk": rk, "up20": up[:20], "dn20": dn[:20]}
    fh.write(json.dumps(rec) + "\n")
    fh.flush()
    # ALSO print to stdout: the notebook output survives runtime loss,
    # /content does not. This is the durable copy.
    print("REC " + json.dumps(rec, separators=(",", ":")), flush=True)
    if (i + 1) % 10 == 0 or i == 0:
        el = time.time() - t0
        print("%d/%d  %.1f s/gen  eta %.1f h" % (i + 1, len(todo), el / (i + 1),
              (len(todo) - i - 1) * el / (i + 1) / 3600), flush=True)
    del o, ids; gc.collect(); torch.cuda.empty_cache()
fh.close()
print("SCREEN COMPLETE", flush=True)

# ---- compact summary: GPNMB conditional lift per compound ----
recs = [json.loads(l) for l in open(OUT)]
agg = {}
for r in recs:
    agg.setdefault(r["cmpd"], {"pos": [], "neu": []})[r["arm"]].append(r["rk"].get("GPNMB", 0))
def sc(v):
    # signed rank -> bounded score: +1 strongest up, -1 strongest down, 0 absent
    return 0.0 if v == 0 else (1.0 - (abs(v) - 1) / 128.0) * (1 if v > 0 else -1)
print("\n=== GPNMB CONDITIONAL LIFT ===", flush=True)
print("compound,pos,neu,lift,truth", flush=True)
out = []
for k, v in agg.items():
    p = sum(sc(z) for z in v["pos"]) / max(len(v["pos"]), 1)
    n = sum(sc(z) for z in v["neu"]) / max(len(v["neu"]), 1)
    out.append((p - n, k, p, n))
out.sort(reverse=True)
for lift, k, p, n in out:
    print("%s,%.4f,%.4f,%.4f,%s" % (k, p, n, lift, "Y" if k in D["truth"] else ""), flush=True)
'''

payload = "D=" + json.dumps(DATA, separators=(",", ":")) + "\n" + BODY
packed = base64.b64encode(zlib.compress(payload.encode(), 9)).decode()
one = 'import base64,zlib;exec(zlib.decompress(base64.b64decode("%s")).decode())' % packed
open('/tmp/screen_oneliner.txt', 'w').write(one)
print("payload chars", len(payload), "-> oneliner", len(one))
n = 2879
ch = [one[i:i+n] for i in range(0, len(one), n)]
for i, c in enumerate(ch):
    open('/tmp/schunk%d.txt' % i, 'w').write(c)
print("chunks", len(ch), [len(c) for c in ch])
