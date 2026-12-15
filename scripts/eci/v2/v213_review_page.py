"""Build results/vision/eci_review.html from the v2.13 clip galleries.

Reads results/vision/eci_v213_clips/<domain>/<behaviour>/<KEY>_n<J>/gallery.json
and <domain>/precision.json. No recomputation. Rerun when galleries change:
    python scripts/eci/v2/v213_review_page.py
"""
import html, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VIS = ROOT / "results" / "vision"
CLIPS = VIS / "eci_v213_clips"
OUT = VIS / "eci_review.html"
# (domain, behaviour folder, section title)
SECTIONS = [("ants", "grooming-to-focal", "ants grooming-to-focal"),
            ("mice", "nose-nose", "mice nose-nose"),
            ("mice", "nose-tail", "mice nose-tail")]
N_SHOW = 4
BEHKEY = {"nose-nose": "nose_nose", "nose-tail": "nt"}


def pinned(dom, beh):
    """mice: the v2.13 PRIMARY pick and v1's pick under the same rule (results/vision/eci_v213/report.json)."""
    rp = VIS / "eci_v213" / "report.json"
    if dom != "mice" or not rp.exists():
        return []
    r = json.load(open(rp))
    k0, b = r["primary"], BEHKEY[beh]
    ev = r["eval"]
    out = []
    for lab, k in ((f"v2.13 pick ({k0})", k0), ("v1, same rule", "v1_s0")):
        if ev.get(k):
            out.append((lab, k, ev[k][b]["neuron"], ev[k][b]["ho_evf1"]))
    return out


def verdict(hits, chance):
    if hits >= 6:
        return "✅"
    if hits >= 3 and hits > 4 * chance:
        return "\U0001F7E1"
    return "❌"


def load(dom, beh):
    prec = {}
    pj = CLIPS / dom / "precision.json"
    if pj.exists():
        for p in json.load(open(pj)):
            if p["behaviour_name"] == beh:
                prec[(p["key"], p["neuron"])] = p
    cands = []
    for g in sorted((CLIPS / dom / beh).glob("*/gallery.json")):
        d = json.load(open(g))
        clips = d["clips"]
        hits = sum(bool(c["overlap"]) for c in clips)
        p = prec.get((d["key"], d["neuron"]), d)
        cands.append(dict(dir=g.parent, key=d["key"], neuron=d["neuron"], K=d.get("K", len(clips)),
                          hits=hits, base=p["base_rate"], act=clips[0]["r1"] if clips else 0.0,
                          clips=clips))
    cands.sort(key=lambda c: (-c["hits"], -c["act"]))
    return cands


def main():
    body = []
    for dom, beh, title in SECTIONS:
        cands = load(dom, beh)
        if not cands:
            body.append(f"<h2>{html.escape(title)}</h2><p>no galleries found</p>")
            continue
        pins = pinned(dom, beh)
        body.append(f"<h2>{html.escape(title)}</h2>")
        show = []
        for lab, k, j, f1 in pins:
            c = next((c for c in cands if c["key"] == k and c["neuron"] == j), None)
            if c is not None:
                show.append((f"{lab}: held-out event F1 {f1:.3f}; ", c))
        if not show:
            show = [("", cands[0])]
        for pre, b in show:
            K = b["K"]
            chance = b["base"] * K
            v = verdict(b["hits"], chance)
            body.append(f"<p class=h>{html.escape(pre)}<b>{html.escape(beh)}</b>, neuron #{b['neuron']} ({html.escape(b['key'])}): "
                        f"{b['hits']} of {K} top clips show the behaviour (chance &asymp; {chance:.1f} of {K}) {v}</p>")
            body.append("<div class=row>")
            for c in b["clips"][:N_SHOW]:
                rel = os.path.relpath(b["dir"] / c["gif"], VIS)
                lab = "yes" if c["overlap"] else "no"
                cls = "fig lab" if c["overlap"] else "fig"
                body.append(f"<div class='{cls}'><img src='{html.escape(rel)}' loading=lazy>"
                            f"<small>{html.escape(str(c['obs']))}, {c['time_s']:.0f} s, labelled: {lab}</small></div>")
            body.append("</div>")
        shown = {(b["key"], b["neuron"]) for _, b in show}
        rest = [o for o in cands if (o["key"], o["neuron"]) not in shown]
        if rest:
            oth = ", ".join(f"{o['key']} #{o['neuron']} {o['hits']}/{o['K']}" for o in rest)
            body.append(f"<p class=o>other galleries: {oth}</p>")
    page = f"""<!DOCTYPE html>
<html><head><meta charset=utf-8><title>ECI v2 review</title>
<style>
body{{background:#fff;color:#222;font-family:sans-serif;max-width:1300px;margin:20px auto;padding:0 12px}}
.row{{display:flex;gap:8px}} .fig{{flex:1;border:4px solid #ccc;min-width:0}} .fig.lab{{border-color:#2a9d3f}}
.fig img{{width:100%;display:block}} small{{display:block;padding:2px 4px;font-size:11px}}
.o{{color:#666;font-size:13px}} h2{{margin-bottom:4px}} .h{{margin:4px 0 8px}}
</style></head><body>
<h1>ECI v2: do the behaviour neurons show the behaviour?</h1>
<p>Top held-out moments of each neuron (3 s clips, heat = where the neuron fires; green border = human labelled the behaviour)</p>
{chr(10).join(body)}
</body></html>
"""
    OUT.write_text(page)
    print("wrote", OUT)
    import re
    for m in re.findall(r"src='([^']+)'", page):
        print("OK " if (VIS / m).exists() else "MISSING ", m)
    for dom, beh, _ in SECTIONS:
        for i, c in enumerate(load(dom, beh)):
            if i == 0:
                print(beh, c["neuron"], c["hits"], f"chance {c['base']*c['K']:.1f}", verdict(c["hits"], c["base"] * c["K"]))


if __name__ == "__main__":
    main()
