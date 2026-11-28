"""
absa_report.py: aspect-based review report (HTML + Word) built from a table of pairs.

Required table (pandas.DataFrame), one row = one pair from one sentence:
    sentence   the sentence (as fed to the model; spaces before punctuation are allowed)
    aspect     aspect
    opinion    opinion
    label      POS / NEG / NEU
    category   category (cluster) name
    confidence (optional) sentiment model confidence, 0..1, used to pick examples

Optional reviews table reviews_df (sentiment of the WHOLE review, e.g. from CatBoost):
    review_id, review_text, review_label (POS/NEU/NEG), review_confidence (optional),
    p_POS / p_NEU / p_NEG (optional probabilities; then overall tone = class with the highest mean probability)
If it is provided, the "Overall tone" block is built from reviews rather than from pairs.

Usage:
    from absa_report import build_report
    build_report(df, "report", title="Restaurant reviews", reviews_df=reviews_df)  # -> report.html and report.docx
"""
import os, re, io, html, base64, datetime
import numpy as np
import pandas as pd

ORDER = ["POS", "NEU", "NEG"]
PAL = {
    "POS": dict(name="Positive", fg="#1b5e20", bg="#c8e6c9", bar="#43a047"),
    "NEU": dict(name="Neutral",  fg="#424242", bg="#e0e0e0", bar="#9e9e9e"),
    "NEG": dict(name="Negative", fg="#b71c1c", bg="#ffcdd2", bar="#e53935"),
}


# ----------------------------------------------------------------- preparation
def prepare(df):
    d = df.copy()
    need = {"sentence", "aspect", "opinion", "label", "category"}
    miss = need - set(d.columns)
    if miss:
        raise ValueError(f"missing columns in the table: {sorted(miss)}")
    d = d.dropna(subset=list(need))
    d["label"] = d["label"].astype(str).str.upper().str[:3]
    d = d[d["label"].isin(ORDER)]
    d["aspect"] = d["aspect"].astype(str).str.lower().str.strip()
    d["opinion"] = d["opinion"].astype(str).str.lower().str.strip()
    d["category"] = d["category"].astype(str)
    d["sid"] = pd.factorize(d["sentence"])[0]
    return d.reset_index(drop=True)


def category_table(d):
    t = d.pivot_table(index="category", columns="label", values="sid", aggfunc="size", fill_value=0)
    for l in ORDER:
        if l not in t: t[l] = 0
    t = t[ORDER]
    t["total"] = t.sum(axis=1)
    for l in ORDER:
        t[l + "_share"] = t[l] / t["total"]
    t["net"] = t["POS_share"] - t["NEG_share"]
    return t.sort_values("total", ascending=False)


TONE_WORD = {"POS": "positive", "NEU": "neutral", "NEG": "negative"}


def prepare_reviews(rv):
    """Cleans the reviews table; returns None if absent."""
    if rv is None: return None
    r = rv.copy()
    need = {"review_text", "review_label"}
    miss = need - set(r.columns)
    if miss:
        raise ValueError(f"missing columns in reviews_df: {sorted(miss)}")
    r = r.dropna(subset=list(need))
    r["review_label"] = r["review_label"].astype(str).str.upper().str[:3]
    r = r[r["review_label"].isin(ORDER)]
    return r.reset_index(drop=True) if len(r) else None


def review_overall(r):
    """Overall tone across all reviews: counts, shares, index and the final class."""
    n = len(r)
    cnt = r["review_label"].value_counts()
    cols = {l: f"p_{l}" for l in ORDER}
    if all(c in r.columns for c in cols.values()):
        mean = {l: float(r[c].mean()) for l, c in cols.items()}      # mean model probabilities
    else:
        mean = {l: cnt.get(l, 0) / n for l in ORDER}                  # otherwise label shares
    label = max(mean, key=mean.get)
    net = (cnt.get("POS", 0) - cnt.get("NEG", 0)) / n
    return dict(n=n, cnt={l: int(cnt.get(l, 0)) for l in ORDER}, mean=mean, label=label, net=net)


def pick_reviews(rv, k):
    """Up to k reviews for the table: round-robin over tones, most confident first, so every tone is represented."""
    if len(rv) <= k: return rv
    r = rv.copy()
    if "review_confidence" in r: r = r.sort_values("review_confidence", ascending=False)
    groups = [list(r[r["review_label"] == l].index) for l in ORDER]
    groups.sort(key=len, reverse=True)           # most frequent tone first
    idx = []
    while len(idx) < k and any(groups):
        for g in groups:
            if g and len(idx) < k: idx.append(g.pop(0))
    return r.loc[idx]


def summary_text(d, t, min_mentions, ov_r=None):
    n = len(d)
    ov = d["label"].value_counts()
    net = (ov.get("POS", 0) - ov.get("NEG", 0)) / n
    tone = "mostly positive" if net > 0.2 else "mostly negative" if net < -0.2 else "mixed"
    if ov_r:
        N, c = ov_r["n"], ov_r["cnt"]
        out = [f"{N} reviews were analyzed. Overall tone of the reviews (by the whole-review sentiment model): "
               f"{TONE_WORD[ov_r['label']]} (positive {c['POS']/N:.0%}, neutral {c['NEU']/N:.0%}, "
               f"negative {c['NEG']/N:.0%}; tone index {ov_r['net']:+.2f}). "
               f"{n} aspect-opinion pairs were extracted from {d['sid'].nunique()} sentences; "
               f"by pairs the tone is {tone} (index {net:+.2f})."]
    else:
        out = [f"{n} aspect-opinion pairs from {d['sid'].nunique()} sentences were analyzed in total. "
               f"Overall tone: {tone} (positive {ov.get('POS',0)/n:.0%}, neutral {ov.get('NEU',0)/n:.0%}, "
               f"negative {ov.get('NEG',0)/n:.0%}; tone index {net:+.2f})."]
    big = t[t["total"] >= min_mentions]
    if len(big):
        top = big.index[0]
        out.append(f"The most discussed category is \"{top}\" ({int(big.loc[top,'total'])} mentions).")
    if len(big) > 1:
        best, worst = big["net"].idxmax(), big["net"].idxmin()
        out.append(f"The best-rated category is \"{best}\" (index {big.loc[best,'net']:+.2f}), "
                   f"the worst is \"{worst}\" ({big.loc[worst,'net']:+.2f}).")
    return " ".join(out)


# ----------------------------------------------------------------- highlighting
def clean_sentence(s):
    s = re.sub(r"\s+([.,!?;:%)])", r"\1", str(s))
    s = re.sub(r"([(])\s+", r"\1", s)
    s = re.sub(r"\s+('s|'ve|'re|'ll|'d|'m|n't)\b", r"\1", s)     # English contractions after ASTE tokenization
    return re.sub(r"\s+", " ", s).strip()


def segments(sentence, pairs):
    """Splits a sentence into pieces: [(text, role, label)], role: None | 'aspect' | 'opinion'."""
    s = clean_sentence(sentence)
    spans = []
    for a, o, lab in pairs:
        for txt, role in ((o, "opinion"), (a, "aspect")):
            txt = clean_sentence(txt)
            if not txt: continue
            m = re.search(r"(?<!\w)" + re.escape(txt) + r"(?!\w)", s, flags=re.I)
            if m: spans.append((m.start(), m.end(), role, lab))
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out, pos = [], 0
    for st, en, role, lab in spans:
        if st < pos: continue                      # overlap: skip
        if st > pos: out.append((s[pos:st], None, None))
        out.append((s[st:en], role, lab)); pos = en
    if pos < len(s): out.append((s[pos:], None, None))
    return out


def pick_examples(d, cat, label, k, pairs_by_sid):
    sub = d[(d["category"] == cat) & (d["label"] == label)]
    if sub.empty: return []
    g = sub.groupby("sid").agg(conf=("confidence", "max") if "confidence" in sub else ("sid", "size"),
                               sent=("sentence", "first"))
    g["len"] = g["sent"].map(lambda s: len(clean_sentence(s)))
    g = g[(g["len"] >= 25) & (g["len"] <= 220)]       # too short / too long sentences are not shown
    if "confidence" in sub: g = g.sort_values("conf", ascending=False)
    else: g = g.assign(dist=(g["len"] - 100).abs()).sort_values("dist")
    return [(clean_sentence(r.sent), pairs_by_sid[sid]) for sid, r in g.head(k).iterrows()]


def top_opinions(d, cat, label, n):
    vc = d[(d["category"] == cat) & (d["label"] == label)]["opinion"].value_counts().head(n)
    return list(vc.items())


# ----------------------------------------------------------------- chart
def chart_png(t, max_categories):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = t.head(max_categories).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(tt) + 1.2), dpi=150)
    left = np.zeros(len(tt))
    for l in ORDER:
        w = tt[l + "_share"].values
        ax.barh(tt.index, w, left=left, color=PAL[l]["bar"], label=PAL[l]["name"], height=0.65)
        for i, (x0, ww, cnt) in enumerate(zip(left, w, tt[l])):
            if ww > 0.08: ax.text(x0 + ww / 2, i, str(int(cnt)), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += w
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False, fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------- HTML
CSS = """
:root{--fg:#1f2328;--muted:#656d76;--line:#d8dee4;--bg:#fff;--card:#f6f8fa}
@media (prefers-color-scheme:dark){:root:not([data-print]){--fg:#e6edf3;--muted:#9198a1;--line:#30363d;--bg:#0d1117;--card:#161b22}}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 64px} h1{font-size:28px;margin:0 0 4px} h2{font-size:21px;margin:40px 0 12px;border-bottom:1px solid var(--line);padding-bottom:6px}
h3{font-size:16px;margin:20px 0 6px} .muted{color:var(--muted);font-size:14px} .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.bar{display:flex;height:22px;border-radius:6px;overflow:hidden;margin:10px 0 6px} .bar span{display:block;height:100%}
.legend span{display:inline-block;margin-right:14px;font-size:14px} .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto} th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left} th{color:var(--muted);font-weight:600}
img.chart{max-width:100%;height:auto;background:#fff;border-radius:8px}
.chip{display:inline-block;padding:1px 8px;border-radius:12px;margin:2px 4px 2px 0;font-size:14px}
.ex{margin:6px 0;padding:8px 12px;border-left:3px solid var(--line);background:var(--card);border-radius:0 6px 6px 0}
mark{padding:1px 3px;border-radius:3px;font-weight:600;color:#1f2328} u{text-decoration-thickness:2px;text-underline-offset:3px;font-weight:600}
.big{font-size:18px;margin:0 0 8px}.rv{font-size:13px}
@media print{body{font-size:11pt}main{max-width:none;padding:0}h2{break-after:avoid}.ex,.card{break-inside:avoid}}
"""

def _seg_html(segs):
    out = []
    for txt, role, lab in segs:
        t = html.escape(txt)
        if role == "opinion":   out.append(f'<mark style="background:{PAL[lab]["bg"]};box-shadow:inset 0 -2px 0 {PAL[lab]["bar"]}" title="opinion, {lab}">{t}</mark>')
        elif role == "aspect":  out.append(f'<u style="text-decoration-color:{PAL[lab]["bar"]}" title="aspect, {lab}">{t}</u>')
        else: out.append(t)
    return "".join(out)


def build_html(d, t, title, k_examples, top_n, max_categories, min_mentions, pairs_by_sid, note, rv=None, max_reviews=5):
    ov_r = review_overall(rv) if rv is not None else None
    if ov_r:
        ov, n = pd.Series(ov_r["cnt"]), ov_r["n"]
    else:
        ov, n = d["label"].value_counts(), len(d)
    bar = "".join(f'<span style="width:{ov.get(l,0)/n:.2%};background:{PAL[l]["bar"]}"></span>' for l in ORDER)
    leg = "".join(f'<span><i class="dot" style="background:{PAL[l]["bar"]}"></i>{PAL[l]["name"]}: <b>{ov.get(l,0)}</b> ({ov.get(l,0)/n:.0%})</span>' for l in ORDER)
    rows = "".join(
        f"<tr><td>{html.escape(c)}</td><td>{int(r.total)}</td>" +
        "".join(f'<td>{int(r[l])} <span class="muted">({r[l+"_share"]:.0%})</span></td>' for l in ORDER) +
        f'<td><b>{r.net:+.2f}</b></td></tr>' for c, r in t.head(max_categories).iterrows())
    img = base64.b64encode(chart_png(t, max_categories)).decode()
    cats = [c for c in t.index if t.loc[c, "total"] >= min_mentions][:max_categories]

    overall_head = ""
    if ov_r:
        L = ov_r["label"]
        dist = " · ".join(f'{PAL[l]["name"].lower()} {ov_r["mean"][l]:.0%}' for l in ORDER)
        overall_head = (f'<div class="big">Overall tone of the reviews: <span class="chip" style="background:{PAL[L]["bg"]};color:{PAL[L]["fg"]};font-weight:700">{TONE_WORD[L]}</span>'
                        f' <span class="muted">index {ov_r["net"]:+.2f} · mean probability: {dist}</span></div>')
        has_conf = "review_confidence" in rv.columns
        rrows = "".join(
            f'<tr><td style="white-space:normal;text-align:left">{html.escape(str(r.review_text)[:220] + ("…" if len(str(r.review_text)) > 220 else ""))}</td>'
            f'<td><span class="chip" style="background:{PAL[r.review_label]["bg"]};color:{PAL[r.review_label]["fg"]}">{PAL[r.review_label]["name"]}</span></td>'
            + (f'<td>{r.review_confidence:.0%}</td>' if has_conf else '') + '</tr>'
            for r in pick_reviews(rv, max_reviews).itertuples())
        overall_tbl = (f'<table class="rv"><thead><tr><th>Review</th><th>Tone</th>' + ('<th>Confidence</th>' if has_conf else '') +
                       f'</tr></thead><tbody>{rrows}</tbody></table>'
                       + (f'<p class="muted">Showing {max_reviews} of {len(rv)} reviews.</p>' if len(rv) > max_reviews else ''))
    else:
        overall_tbl = ""

    sections = []
    for c in cats:
        parts = [f'<h2>{html.escape(c)} <span class="muted">· {int(t.loc[c,"total"])} mentions, tone index {t.loc[c,"net"]:+.2f}</span></h2>']
        for l in ORDER:
            if t.loc[c, l] == 0: continue
            ops = top_opinions(d, c, l, top_n)
            chips = "".join(f'<span class="chip" style="background:{PAL[l]["bg"]};color:#1f2328">{html.escape(o)} <b>×{m}</b></span>' for o, m in ops)
            exs = "".join(f'<div class="ex">{_seg_html(segments(s, p))}</div>' for s, p in pick_examples(d, c, l, k_examples, pairs_by_sid))
            parts.append(f'<h3 style="color:{PAL[l]["fg"]}">{PAL[l]["name"]} ({int(t.loc[c,l])})</h3><div>{chips}</div>{exs}')
        sections.append("\n".join(parts))

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1><div class="muted">Generated on {datetime.date.today():%Y-%m-%d}</div>
<h2>Overall tone</h2><div class="card">{overall_head}<div class="bar">{bar}</div><div class="legend">{leg}</div></div>
<p>{html.escape(summary_text(d, t, min_mentions, ov_r))}</p>
{overall_tbl}
<div class="card"><b>How to read the examples.</b> The opinion is highlighted with a background color and the aspect is underlined: <mark style="background:{PAL['POS']['bg']}">positive</mark>, <mark style="background:{PAL['NEU']['bg']}">neutral</mark>, <mark style="background:{PAL['NEG']['bg']}">negative</mark>. Different aspects in the same sentence may have different colors.</div>
<h2>Categories</h2><p class="muted">Below, tone is counted by aspect-opinion pairs.</p><img class="chart" alt="Sentiment by category" src="data:image/png;base64,{img}">
<table><thead><tr><th>Category</th><th>Total</th><th>Positive</th><th>Neutral</th><th>Negative</th><th>Index</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted">Tone index = share of positive − share of negative, from −1 to +1.</p>
{"".join(sections)}
<h2>About the method</h2><p class="muted">{html.escape(note)}</p></main></body></html>"""


# ----------------------------------------------------------------- DOCX
def _hex(c): return c.lstrip("#")

def build_docx(d, t, path, title, k_examples, top_n, max_categories, min_mentions, pairs_by_sid, note, rv=None, max_reviews=5):
    from docx import Document
    from docx.shared import Pt, RGBColor, Cm
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def shade(el_pr, fill):
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), _hex(fill)); el_pr.append(shd)

    def rgb(h): h = _hex(h); return RGBColor(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))

    doc = Document()
    sec = doc.sections[0]; sec.left_margin = sec.right_margin = Cm(2); sec.top_margin = sec.bottom_margin = Cm(2)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)

    doc.add_heading(title, 0)
    p = doc.add_paragraph(f"Generated on {datetime.date.today():%Y-%m-%d}"); p.runs[0].font.color.rgb = rgb("#656d76")

    ov_r = review_overall(rv) if rv is not None else None
    if ov_r: ov, n = pd.Series(ov_r["cnt"]), ov_r["n"]
    else: ov, n = d["label"].value_counts(), len(d)
    doc.add_heading("Overall tone", 1)
    if ov_r:
        L = ov_r["label"]
        p = doc.add_paragraph(); p.add_run("Overall tone of the reviews: ").bold = True
        r = p.add_run(f" {TONE_WORD[L]} "); r.bold = True; r.font.color.rgb = rgb(PAL[L]["fg"]); shade(r._r.get_or_add_rPr(), PAL[L]["bg"])
        p.add_run(f"  index {ov_r['net']:+.2f}")
    p = doc.add_paragraph()
    for l in ORDER:
        r = p.add_run(f" {PAL[l]['name']}: {ov.get(l,0)} ({ov.get(l,0)/n:.0%}) "); r.bold = True; r.font.color.rgb = rgb(PAL[l]["fg"]); shade(r._r.get_or_add_rPr(), PAL[l]["bg"])
        p.add_run("   ")
    doc.add_paragraph(summary_text(d, t, min_mentions, ov_r))
    if ov_r:
        has_conf = "review_confidence" in rv.columns
        tb = doc.add_table(rows=1, cols=3 if has_conf else 2); tb.style = "Light Grid Accent 1"
        for i, h in enumerate(["Review", "Tone"] + (["Confidence"] if has_conf else [])):
            tb.rows[0].cells[i].text = h
        for r_ in pick_reviews(rv, max_reviews).itertuples():
            cells = tb.add_row().cells
            txt = str(r_.review_text); cells[0].text = txt[:220] + ("…" if len(txt) > 220 else "")
            cells[1].text = PAL[r_.review_label]["name"]
            if has_conf: cells[2].text = f"{r_.review_confidence:.0%}"
        if len(rv) > max_reviews:
            q = doc.add_paragraph(f"Showing {max_reviews} of {len(rv)} reviews."); q.runs[0].font.size = Pt(9); q.runs[0].font.color.rgb = rgb("#656d76")

    p = doc.add_paragraph(); p.add_run("How to read the examples. ").bold = True
    p.add_run("The opinion is highlighted with a background color; the aspect is underlined and colored by sentiment: ")
    for l in ORDER:
        r = p.add_run(PAL[l]["name"].lower()); r.bold = True; r.font.color.rgb = rgb(PAL[l]["fg"]); shade(r._r.get_or_add_rPr(), PAL[l]["bg"]); p.add_run(", " if l != "NEG" else ".")

    doc.add_heading("Categories", 1)
    p = doc.add_paragraph("Below, tone is counted by aspect-opinion pairs."); p.runs[0].font.size = Pt(9); p.runs[0].font.color.rgb = rgb("#656d76")
    doc.add_picture(io.BytesIO(chart_png(t, max_categories)), width=Cm(16))
    tb = doc.add_table(rows=1, cols=6); tb.style = "Light Grid Accent 1"
    for i, h in enumerate(["Category", "Total", "Positive", "Neutral", "Negative", "Index"]):
        tb.rows[0].cells[i].text = h
        for r in tb.rows[0].cells[i].paragraphs[0].runs: r.bold = True
    for c, r in t.head(max_categories).iterrows():
        cells = tb.add_row().cells
        vals = [c, int(r.total)] + [f"{int(r[l])} ({r[l+'_share']:.0%})" for l in ORDER] + [f"{r.net:+.2f}"]
        for cell, v in zip(cells, vals): cell.text = str(v)
    p = doc.add_paragraph("Tone index = share of positive − share of negative, from −1 to +1."); p.runs[0].font.size = Pt(9); p.runs[0].font.color.rgb = rgb("#656d76")

    cats = [c for c in t.index if t.loc[c, "total"] >= min_mentions][:max_categories]
    for c in cats:
        doc.add_heading(f"{c}: {int(t.loc[c,'total'])} mentions, index {t.loc[c,'net']:+.2f}", 1)
        for l in ORDER:
            if t.loc[c, l] == 0: continue
            h = doc.add_paragraph(); r = h.add_run(f"{PAL[l]['name']} ({int(t.loc[c,l])})"); r.bold = True; r.font.size = Pt(12); r.font.color.rgb = rgb(PAL[l]["fg"])
            h.paragraph_format.space_before = Pt(8); h.paragraph_format.keep_with_next = True
            p = doc.add_paragraph()
            for o, m in top_opinions(d, c, l, top_n):
                r = p.add_run(f" {o} ×{m} "); shade(r._r.get_or_add_rPr(), PAL[l]["bg"]); p.add_run("  ")
            for s, pr in pick_examples(d, c, l, k_examples, pairs_by_sid):
                q = doc.add_paragraph(style="List Bullet")
                for txt, role, lab in segments(s, pr):
                    r = q.add_run(txt)
                    if role == "opinion":
                        r.bold = True; shade(r._r.get_or_add_rPr(), PAL[lab]["bg"])
                    elif role == "aspect":
                        r.bold = True; r.underline = True; r.font.color.rgb = rgb(PAL[lab]["fg"])
    doc.add_heading("About the method", 1)
    p = doc.add_paragraph(note); p.runs[0].font.size = Pt(9); p.runs[0].font.color.rgb = rgb("#656d76")
    doc.save(path)


# ----------------------------------------------------------------- entry point
DEFAULT_NOTE = ("Aspect-opinion pairs are extracted by a model, the sentiment of each pair is determined by a separate model, "
                "and categories come from clustering aspect embeddings; the overall tone of the reviews (if provided) is determined by a separate classifier over the embedding of the whole review. All steps are automatic and produce errors: "
                "the figures should be read as an estimate of trends rather than an exact count, especially for rare categories. "
                "If an opinion or aspect could not be found verbatim in the example text (for instance, because of a different word form), "
                "it is not highlighted in that example.")

def build_report(df, out_prefix="report", title="Aspect-based review report", k_examples=3, top_n=5,
                 max_categories=12, min_mentions=5, note=DEFAULT_NOTE, formats=("html", "docx"), reviews_df=None, max_reviews=5):
    d = prepare(df)
    rv = prepare_reviews(reviews_df)
    if d.empty: raise ValueError("the table is empty after cleaning")
    t = category_table(d)
    pairs_by_sid = {sid: list(zip(g["aspect"], g["opinion"], g["label"])) for sid, g in d.groupby("sid")}
    out_dir = os.path.dirname(out_prefix)
    if out_dir: os.makedirs(out_dir, exist_ok=True)      # create the output folder if it does not exist
    made = []
    if "html" in formats:
        p = out_prefix + ".html"
        open(p, "w", encoding="utf-8").write(build_html(d, t, title, k_examples, top_n, max_categories, min_mentions, pairs_by_sid, note, rv, max_reviews)); made.append(p)
    if "docx" in formats:
        p = out_prefix + ".docx"
        build_docx(d, t, p, title, k_examples, top_n, max_categories, min_mentions, pairs_by_sid, note, rv, max_reviews); made.append(p)
    return made
