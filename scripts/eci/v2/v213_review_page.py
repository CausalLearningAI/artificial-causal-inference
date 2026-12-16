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


V217 = VIS / "eci_v217" / "report.json"
FAIL = VIS / "eci_v217_failures"
NICE = {"nose_nose": "nose-nose", "nt": "nose-tail"}


def v217_block():
    """mice, ALL held-out frames (v2.17): precision at the top-K events per neuron + the 50-event contact sheets."""
    if not V217.exists():
        return []
    r = json.load(open(V217))
    fr = r["frames"]
    out = ["<h2>mice: alignment on ALL held-out frames (v2.17)</h2>",
           f"<p class=h>{fr['held_out_frames']:,} frames of {fr['held_out_videos']} non-SG videos (every annotated frame). "
           "An event = a local maximum of the neuron (no two events of one video within 2 s); precision@K = share of the "
           "top-K events with the behaviour labelled within &plusmn;1 s (95% CI: pool bootstrap).</p>",
           "<table><tr><th>neuron</th><th>behaviour</th><th>base rate</th><th>P@24</th><th>P@50</th><th>P@100</th>"
           "<th>P@200</th><th>top-50: nose-nose / nose-tail / other contact / no contact</th></tr>"]
    for nm, t in r["task1"].items():
        K = t["K"]
        c = K["50"]
        cell = lambda k: f"{K[k]['precision']:.2f} [{K[k]['ci'][0]:.2f}, {K[k]['ci'][1]:.2f}]"  # noqa: E731
        out.append(f"<tr><td>{html.escape(nm + (' ' + t['readout'] if 'readout' in t else ''))}</td><td>{NICE[t['behaviour']]}</td>"
                   f"<td>{t['base_rate']:.3f}</td><td>{K['24']['precision']:.2f}</td><td>{cell('50')}</td><td>{cell('100')}</td>"
                   f"<td>{cell('200')}</td><td>{c['share_nose_nose']:.2f} / {c['share_nt_only']:.2f} / "
                   f"{c['share_other_contact']:.2f} / {c['share_no_contact']:.2f}</td></tr>")
    out.append("</table>")
    for p in sorted(q for q in FAIL.glob("*_sheet.png") if not q.name.startswith("v218_")):
        rel = os.path.relpath(p, VIS)
        out.append(f"<p class=h>{html.escape(p.stem.replace('_sheet', ''))}: top-50 held-out events "
                   "(green = labelled within &plusmn;1 s, orange = within &plusmn;3 s, red = not labelled)</p>"
                   f"<img src='{html.escape(rel)}' style='width:100%' loading=lazy>")
    out.append("<p class=o>The clip galleries below are illustrations only (top 8); the numbers above are the alignment.</p>")
    return out


V218 = VIS / "eci_v218" / "report.json"


def v218_block():
    """mice single recipe PREDk16 (v2.18): picks vs v1 and V_s1001 on ALL held-out frames (event F1 + top-K precision)."""
    if not V218.exists():
        return []
    r = json.load(open(V218))
    p = r["primary"]
    out = [f"<h2>mice: single recipe PREDk16 (v2.18), pick {html.escape(p['key'])} &mdash; verdict: {html.escape(p['verdict'])}</h2>",
           "<p class=h>Seed and readouts chosen on annotator SG only; tested on every frame of the 72 non-SG videos. "
           "Event F1 at &plusmn;1 s; P@K = share of the top-K events labelled within &plusmn;1 s; 95% CI: pool bootstrap.</p>",
           "<table><tr><th>behaviour</th><th>readout</th><th>held-out event F1</th><th>vs v1</th><th>vs V_s1001</th>"
           "<th>P@50 / P@200 (PREDk16)</th><th>P@50 / P@200 (v1)</th><th>P@50 / P@200 (V_s1001)</th></tr>"]
    tk = r["topk"]
    pk = lambda nm: f"{tk[nm]['K']['50']['precision']:.2f} / {tk[nm]['K']['200']['precision']:.2f}"  # noqa: E731
    for b, row in p["behaviours"].items():
        out.append(f"<tr><td>{NICE[b]}</td><td>{html.escape(row['setting'])} #{row['neuron']}</td>"
                   f"<td>{row['f1']:.3f} [{row['ci'][0]:.3f}, {row['ci'][1]:.3f}]</td>"
                   f"<td>{row['vs_v1']['diff']:+.3f} [{row['vs_v1']['ci'][0]:+.3f}, {row['vs_v1']['ci'][1]:+.3f}] (v1 {row['vs_v1']['other_f1']:.3f})</td>"
                   f"<td>{row['vs_V_s1001']['diff']:+.3f} [{row['vs_V_s1001']['ci'][0]:+.3f}, {row['vs_V_s1001']['ci'][1]:+.3f}] "
                   f"(V {row['vs_V_s1001']['other_f1']:.3f})</td><td>{pk(p['key'] + '|' + b)}</td><td>{pk('v1|' + b)}</td>"
                   f"<td>{pk('V_s1001|' + b)}</td></tr>")
    out.append("</table>")
    cf = r["crossfit"]
    out.append("<p class=h>Honesty check, SG 2-fold cross-fit (seed + readouts picked on one SG half), event F1 vs v1: "
               + "; ".join(f"{NICE[b]} {cf[b]['diff']:+.3f} [{cf[b]['ci'][0]:+.3f}, {cf[b]['ci'][1]:+.3f}]" for b in ("nose_nose", "nt"))
               + " (nose-tail is not above v1 there).</p>")
    for p_ in sorted(FAIL.glob("v218_*_sheet.png")):
        out.append(f"<p class=h>{html.escape(p_.stem)}: top-50 held-out events (green = labelled within &plusmn;1 s, orange = "
                   f"&plusmn;3 s, red = not labelled)</p><img src='{html.escape(os.path.relpath(p_, VIS))}' style='width:100%' loading=lazy>")
    aj = VIS / "eci_v218" / "ants_predk16.json"
    if aj.exists():
        a = json.load(open(aj))["diff"]
        f = lambda c, m: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*a[c][m]["both"])  # noqa: E731
        out.append("<p class=h>ants, same recipe (PREDk16_s2903 #49, v2.9 rule): vs v1 #90 AUROC any "
                   f"{f('PREDk16_s2903 - v1_s0', 'auc_groom_any')}, precision@top3/video {f('PREDk16_s2903 - v1_s0', 'top3')}, "
                   f"event F1 {f('PREDk16_s2903 - v1_s0', 'f1')}; vs PREDk_s2703 #33 AUROC any "
                   f"{f('PREDk16_s2903 - PREDk_s2703', 'auc_groom_any')}, precision@top3/video "
                   f"{f('PREDk16_s2903 - PREDk_s2703', 'top3')}. Frogs: PREDk16_s3001 #122.</p>")
    tx = FAIL / "taxonomy.md"
    if tx.exists():
        out.append(f"<p class=o>Failure taxonomy of the top-50 events: {html.escape(os.path.relpath(tx, VIS))}</p>")
    return out


def main():
    body = v218_block() + v217_block()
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
.o{{color:#666;font-size:13px}} table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 6px}} h2{{margin-bottom:4px}} .h{{margin:4px 0 8px}}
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
