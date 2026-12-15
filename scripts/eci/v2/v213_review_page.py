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
        b = cands[0]
        K = b["K"]
        chance = b["base"] * K
        v = verdict(b["hits"], chance)
        body.append(f"<h2>{html.escape(title)}</h2>")
        body.append(f"<p class=h><b>{html.escape(beh)}</b>, neuron #{b['neuron']} ({html.escape(b['key'])}): "
                    f"{b['hits']} of {K} top clips show the behaviour (chance &asymp; {chance:.1f} of {K}) {v}</p>")
        body.append("<div class=row>")
        for c in b["clips"][:N_SHOW]:
            rel = os.path.relpath(b["dir"] / c["gif"], VIS)
            lab = "yes" if c["overlap"] else "no"
            cls = "fig lab" if c["overlap"] else "fig"
            body.append(f"<div class='{cls}'><img src='{html.escape(rel)}' loading=lazy>"
                        f"<small>{html.escape(str(c['obs']))}, {c['time_s']:.0f} s, labelled: {lab}</small></div>")
        body.append("</div>")
        if len(cands) > 1:
            oth = ", ".join(f"#{o['neuron']} {o['hits']}/{o['K']}" for o in cands[1:])
            body.append(f"<p class=o>other candidates: {oth}</p>")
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
