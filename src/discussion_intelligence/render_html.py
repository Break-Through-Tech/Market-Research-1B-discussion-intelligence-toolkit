"""Render a `Report` as a self-contained HTML page with charts.

    from discussion_intelligence import analyze, to_html
    report = analyze(thread)
    Path("report.html").write_text(to_html(report, thread))

One file: styles, inline SVG and a few lines of script for hover tooltips.
The only network request is for the fonts (Google Fonts); offline, the page
falls back to Georgia and the system sans. An editorial layout built around five figures:

1. a theme map: each comment's embedding laid out in 2D (t-SNE), coloured and outlined by theme;
2. each theme's share of the grouped comments;
then each theme's summary and claims; then
3. which comments the claims came from: each theme's comments by quality score,
   with the shortlist synthesis read filled in;
4. how the conversation branched: an icicle chart of the reply tree, coloured by theme;
5. why the health band is what it is: the score on the band scale and the
   inputs that moved it most (stored by the health stage).

Then one short section per theme: its summary and strongest claims, with how
many people made each. Quotes and links stay in report.md and report.json.

The map and the thread shape need the analysed thread (`conversation`, which
carries the embeddings); without it the page shows only what the report holds.
Hovering a comment shows the start of its text, so like report.md the page
quotes comments: keep it out of the repository. No usernames.

Light only, in the project's navy/slate/lime palette; each theme on the map
is outlined. Colours follow a validated
colour-blind-safe palette. Scatter-like figures
colour at most three themes at once: with more, the combined map (themes told
apart by their outlines and labels) is followed by one small panel per theme, and the thread shape folds themes 4+ into "other themes".
"""

from __future__ import annotations

import html
import zlib
from typing import Any

import numpy as np

from .report import Report, check_grounding
from .schema import Conversation

# Categorical slots in fixed order; never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SCATTER_CAP = 3  # hues that stay distinguishable for every pair, in both modes
SNIPPET = 220  # characters of comment text shown on hover
CLAIMS_SHOWN = 5

FONTS = ("https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;700"
         "&family=Source+Serif+4:opsz,wght@8..60,700&display=swap")

CSS = """
.di{--navy:#0C2340;--slate:#455A6D;--muted:#6E8193;--p1:#EAF0F5;--p2:#DAE3EB;--p3:#CDD7E2;--p4:#B7C5CB;--p5:#ACB9C7;
 --none:#71859A;--other:#9AABBA;--blank:#C3CEDA;%SERIES%
 --serif:"Source Serif 4",Georgia,serif;--sans:"Inter Tight",system-ui,-apple-system,"Segoe UI",sans-serif;
 color:var(--slate);background:#fff;font:19px/1.6 var(--sans);margin:0}
html,body{margin:0;background:#fff}
*{box-sizing:border-box}
.wide{max-width:1040px;margin:0 auto}
.di a{color:inherit;text-underline-offset:3px}
.band{background:var(--navy);color:#C9D3DD;padding:72px 24px 64px}
h1,h2,.ft{font-family:var(--serif);font-weight:700;color:var(--navy);letter-spacing:-.01em}
h1{font-size:52px;line-height:1.1;margin:0 0 18px;color:#fff;max-width:880px}
.band .meta{color:#C9D3DD;font-size:19px;margin:0}
.body{padding:16px 24px 120px}
figure.wide,section.claimsec{margin:88px auto}
.ft{font-size:32px;line-height:1.2;margin:0 0 6px}
.fs{font-size:19px;color:var(--muted);margin:0 0 28px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:var(--sans)}
.lbl{font-size:17px;font-weight:700;fill:var(--navy);paint-order:stroke;stroke:#fff;stroke-width:5px;stroke-linejoin:round}
.bl{font-size:18px;fill:var(--navy)}
.tick{font-size:17px;fill:var(--muted)}
.keys{font-size:17px;color:var(--muted);margin-top:18px}
.key{display:inline-flex;align-items:center;gap:8px;margin-right:22px;white-space:nowrap}
.dot{width:11px;height:11px;border-radius:50%;display:inline-block}
.dot.ring{background:transparent;border:2px solid var(--none)}
.dot.sq{border-radius:3px}
.facets{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:32px}
.facets .t{font-size:17px;line-height:1.35;margin-top:8px;color:var(--navy);font-weight:700}
.themes{display:flex;flex-direction:column;gap:20px}
.theme{background:var(--p1);border-radius:12px;padding:36px 40px}
h2{font-size:32px;line-height:1.2;margin:0 0 4px;display:flex;align-items:baseline;gap:12px}
.sw{width:14px;height:14px;border-radius:50%;flex:none;transform:translateY(-3px)}
.theme .meta{margin:0 0 16px;font-size:17px;color:var(--muted)}
.theme p{margin:0 0 16px;max-width:780px}
.cl{margin:24px 0 4px!important;font-size:15px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--navy)}
.claims{padding:0 0 0 28px;margin:0;max-width:820px}
.claims li{padding:14px 0 14px 6px;border-top:1px solid var(--p3);color:var(--navy)}
.claims li::marker{font-weight:700;color:var(--muted)}
.ct{display:block;font-weight:700;line-height:1.45}
.cm{display:block;margin-top:4px;font-size:16px;color:var(--muted)}
.n{color:var(--muted);font-size:17px;white-space:nowrap;margin-left:6px}
.foot{font-size:16px;color:var(--muted);margin-top:56px}
.foot summary{cursor:pointer;margin-top:10px}
table{border-collapse:collapse;margin-top:10px;width:100%}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--p2)}
th{color:var(--navy)}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
.pt{cursor:pointer}
.pt:hover .m,.pt:focus .m{stroke:var(--navy);stroke-width:2}
.pt:focus{outline:none}
#tip{position:fixed;pointer-events:none;max-width:380px;background:#fff;color:var(--slate);border:1px solid var(--p2);
 border-radius:8px;padding:10px 12px;font-size:16px;line-height:1.45;box-shadow:0 6px 18px rgba(12,35,64,.12);display:none;z-index:10}
#tip b{display:block;margin-bottom:4px;color:var(--navy)}
#tip .k{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:8px}
#tip .s{color:var(--muted);margin-top:6px;font-size:14px}
"""

SCRIPT = """
(function(){
  var tip=document.getElementById('tip');
  function show(e){
    var g=e.currentTarget, r=g.getBoundingClientRect();
    tip.textContent='';
    var b=document.createElement('b');
    var k=document.createElement('span');k.className='k';k.style.background=g.dataset.c;
    b.appendChild(k);b.appendChild(document.createTextNode(g.dataset.t));tip.appendChild(b);
    if(g.dataset.x){tip.appendChild(document.createTextNode(g.dataset.x));}
    if(g.dataset.m){var m=document.createElement('div');m.className='s';m.textContent=g.dataset.m;tip.appendChild(m);}
    tip.style.display='block';
    var x=(e.clientX||r.left+r.width/2)+14, y=(e.clientY||r.top)+14;
    var w=tip.offsetWidth, h=tip.offsetHeight;
    if(x+w>innerWidth-8){x=Math.max(8,x-w-28);} if(y+h>innerHeight-8){y=Math.max(8,y-h-28);}
    tip.style.left=x+'px';tip.style.top=y+'px';
  }
  function hide(){tip.style.display='none';}
  function open(e){var u=e.currentTarget.dataset.u;if(u){window.open(u,'_blank','noopener');}}
  document.querySelectorAll('.pt').forEach(function(g){
    g.addEventListener('pointermove',show);g.addEventListener('pointerleave',hide);
    g.addEventListener('focus',show);g.addEventListener('blur',hide);g.addEventListener('click',open);
    g.addEventListener('keydown',function(e){if(e.key==='Enter'){open(e);}});
  });
})();
"""


def _e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _people(n: int | None) -> str:
    return "" if n is None else f"{n} {'person' if n == 1 else 'people'}"


def _signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "\u2212")


def _var(i: int) -> str:
    return f"var(--s{i + 1})"


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= SNIPPET else text[: SNIPPET - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Data from the analysed thread
# ---------------------------------------------------------------------------


def _theme_index(report: Report) -> dict[str, int]:
    return {cid: n for n, theme in enumerate(report.themes) for cid in theme.comment_ids}


def _ordered(conversation: Conversation) -> list:
    live = [u for u in conversation.utterances if not u.is_deleted]
    if live and all(u.created_at is not None for u in live):
        return sorted(live, key=lambda u: u.created_at)
    return live


def _project(vectors: np.ndarray) -> np.ndarray:
    """2D positions for the theme map, each axis scaled to [0, 1].

    t-SNE (cosine distance) keeps comments that are close in the full embedding
    close on the page, so a theme found in the full space stays together on the
    map; distances between groups are not meaningful. Threads with fewer than 6
    embedded comments use the first two principal components instead.
    """
    n = len(vectors)
    if n >= 6:
        from sklearn.manifold import TSNE

        xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=0,
                  perplexity=float(min(30, max(2, (n - 1) / 3)))).fit_transform(vectors)
    else:
        centred = vectors - vectors.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        xy = centred @ vt[:2].T
        if xy.shape[1] < 2:
            xy = np.column_stack([xy[:, 0], np.zeros(n)])
    low, high = xy.min(axis=0), xy.max(axis=0)
    return (xy - low) / np.maximum(high - low, 1e-9)


def _url(conversation: Conversation, utterance) -> str | None:
    from report_schema import comment_url  # importable once .report has set up the path

    return comment_url(conversation, utterance)


def _comments(report: Report, conversation: Conversation) -> list[dict]:
    """Live comments in thread order, with theme, hover text, link and (if embedded) map position."""
    themes = _theme_index(report)
    rows = _ordered(conversation)
    out = [{"u": u, "theme": themes.get(u.id, -1), "text": _snippet(u.text_clean or u.text),
            "url": _url(conversation, u), "xy": None} for u in rows]
    embedded = [c for c in out if c["u"].embedding]
    if len(embedded) >= 3:
        for c, xy in zip(embedded, _project(np.asarray([c["u"].embedding for c in embedded], dtype=float))):
            c["xy"] = (float(xy[0]), float(xy[1]))
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _mark(x: float, y: float, colour: str, title: str, c: dict, meta: str, r: float, hollow: bool) -> str:
    fill, stroke = ("none", colour) if hollow else (colour, "#fff")
    return (f'<g class="pt" tabindex="0" data-c="{_e(colour)}" data-t="{_e(title)}" data-x="{_e(c["text"])}"'
            f' data-m="{_e(meta)}" data-u="{_e(c["url"] or "")}">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="transparent"/>'
            f'<circle class="m" cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}"'
            f' stroke-width="{1.5 if hollow else 1.5}"/></g>')


def _meta(c: dict) -> str:
    return " · ".join(filter(None, [c["u"].discourse_act, "click to open" if c["url"] else ""]))


def _keys(report: Report, n_colours: int, other: bool, square: bool = False) -> str:
    shape = "dot sq" if square else "dot"
    keys = [f'<span class="key"><i class="{shape}" style="background:{_var(n)}"></i>{_e(t.label)}</span>'
            for n, t in enumerate(report.themes[:n_colours])]
    if other:
        keys.append(f'<span class="key"><i class="{shape}" style="background:var(--other)"></i>Other themes</span>')
    none = '<i class="dot sq" style="background:var(--blank)"></i>' if square else '<i class="dot ring"></i>'
    keys.append(f'<span class="key">{none}No theme</span>')
    return "".join(keys)


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Convex hull (monotone chain), counter-clockwise."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _outline(points: list[tuple[float, float]], pad: float) -> list[tuple[float, float]]:
    """A padded, rounded outline around a theme's core.

    The core drops the farthest tenth of the theme's comments from its centre
    (when it has 5+), so a few stray comments don't stretch the shape across
    the map. Padding comes from the hull of small circles around each point.
    """
    arr = np.asarray(points)
    if len(arr) >= 5:
        dist = np.linalg.norm(arr - np.median(arr, axis=0), axis=1)
        arr = arr[dist <= np.percentile(dist, 90)]
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)]) * pad
    return _hull([(float(x + dx), float(y + dy)) for x, y in arr for dx, dy in ring])


def _path(points: list[tuple[float, float]]) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + " Z"


def _centre_labels(groups: dict[int, list[tuple[float, float]]], report: Report, width: int) -> list[str]:
    """Labels at the centre of each theme's dots, for maps with many overlapping outlines.

    Each label sits inside its own group, so it can't be read as belonging to
    another; a label that would cover an earlier one moves up or down in steps.
    """
    placed, out = [], []
    for t, pts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        label = report.themes[t].label
        w = len(label) * 9.6
        cx = min(max(float(np.median([x for x, _ in pts])), w / 2 + 4), width - w / 2 - 4)
        cy0 = float(np.median([y for _, y in pts]))
        for shift in (0, 24, -24, 48, -48, 72, -72, 96, -96):
            box = (cx - w / 2, cy0 + shift - 16, cx + w / 2, cy0 + shift + 6)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        placed.append(box)
        out.append(f'<text class="lbl" x="{cx:.1f}" y="{box[3] - 6:.1f}" text-anchor="middle">{_e(label)}</text>')
    return out


def _labels(outlines: dict[int, list[tuple[float, float]]], report: Report, width: int, height: int) -> list[str]:
    """Direct labels beside each theme's outline: above, below, right or left, whichever is clear.

    "Clear" means the label's box doesn't overlap another theme's outline box,
    an earlier label, or the edge of the chart. When outlines overlap so much
    that no side is clear, a label may cross another outline but not a label.
    """
    boxes = {t: (min(x for x, _ in o), min(y for _, y in o), max(x for x, _ in o), max(y for _, y in o))
             for t, o in outlines.items()}
    placed, out = [], []

    def hits(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    for t, (x0, y0, x1, y1) in sorted(boxes.items(), key=lambda kv: kv[1][1]):
        label = report.themes[t].label
        w, mid = len(label) * 9.6, (x0 + x1) / 2
        options = [  # (text x, baseline y, anchor, label box)
            (mid, y0 - 8, "middle", (mid - w / 2, y0 - 26, mid + w / 2, y0 - 4)),
            (mid, y1 + 22, "middle", (mid - w / 2, y1 + 4, mid + w / 2, y1 + 26)),
            (x1 + 10, (y0 + y1) / 2 + 6, "start", (x1 + 8, (y0 + y1) / 2 - 12, x1 + 12 + w, (y0 + y1) / 2 + 10)),
            (x0 - 10, (y0 + y1) / 2 + 6, "end", (x0 - 12 - w, (y0 + y1) / 2 - 12, x0 - 8, (y0 + y1) / 2 + 10)),
        ]

        def inside(box):
            return box[0] >= 0 and box[2] <= width and box[1] >= 0 and box[3] <= height

        def free(box):  # clear of earlier labels
            return not any(hits(box, b) for b in placed)

        def clear(box):  # clear of other outlines too
            return inside(box) and free(box) and not any(hits(box, b) for k, b in boxes.items() if k != t)

        x, y, anchor, box = next((o for o in options if clear(o[3])),
                                 next((o for o in options if inside(o[3]) and free(o[3])), options[0]))
        if anchor == "middle":  # keep a centred label inside the chart
            x = min(max(x, w / 2 + 4), width - w / 2 - 4)
        placed.append(box)
        out.append(f'<text class="lbl" x="{x:.1f}" y="{max(y, 16):.1f}" text-anchor="{anchor}">{_e(label)}</text>')
    return out


def _scatter(comments: list[dict], report: Report, focus: int | None, width: int, height: int,
             labels: bool) -> str:
    """Theme map. focus=None colours every theme; else only that theme, the rest grey."""
    pad = 22 if labels else 10
    back, front, groups = [], [], {}
    for c in comments:
        if c["xy"] is None:
            continue
        x = pad + c["xy"][0] * (width - 2 * pad)
        y = pad + 14 + (1 - c["xy"][1]) * (height - 2 * pad - 14)
        t = c["theme"]
        title = report.themes[t].label if t >= 0 else "No theme"
        if t >= 0 and (focus is None or t == focus):
            front.append(_mark(x, y, _var(t), title, c, _meta(c), 6.5 if focus is None else 4.5, False))
            groups.setdefault(t, []).append((x, y))
        else:
            colour = "var(--none)" if t < 0 else "var(--other)"
            back.append(_mark(x, y, colour, title, c, _meta(c), 4.5 if focus is None else 3, t < 0))
    shapes, outlines = [], {}
    for t, pts in groups.items():
        outlines[t] = _outline(pts, 18 if labels else 10)
        shapes.append(f'<path d="{_path(outlines[t])}" fill="{_var(t)}" fill-opacity=".10" stroke="{_var(t)}"'
                      f' stroke-opacity=".55" stroke-width="1.25" stroke-linejoin="round"/>')
    if not labels:
        text = []
    elif len(groups) > SCATTER_CAP:
        text = _centre_labels(groups, report, width)
    else:
        text = _labels(outlines, report, width, height)
    return (f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Comments placed by meaning, grouped by theme">'
            f'{"".join(shapes)}{"".join(back)}{"".join(front)}{"".join(text)}</svg>')


def _fig_map(report: Report, comments: list[dict]) -> str:
    if not any(c["xy"] for c in comments) or not report.themes:
        return ""
    head = ('<p class="ft">What people talked about</p>'
            '<p class="fs">Each dot is a comment; comments that say similar things sit together (distances between '
            'groups don\'t carry meaning). Hover to read, click to open.</p>')
    if len(report.themes) <= SCATTER_CAP:
        body = _scatter(comments, report, None, 1040, 520, labels=True)
        caption = _keys(report, len(report.themes), False)
    else:  # all themes together (told apart by their outlines and labels), then one panel per theme
        overview = _scatter(comments, report, None, 1040, 600, labels=True)
        panels = '<div class="facets">' + "".join(
            f'<div>{_scatter(comments, report, n, 320, 240, labels=False)}'
            f'<div class="t"><i class="dot" style="background:{_var(n)};margin-right:6px"></i>{_e(t.label)}</div></div>'
            for n, t in enumerate(report.themes)) + "</div>"
        body = (f'{overview}<p class="fs" style="margin:40px 0 20px">With {len(report.themes)} themes some colours '
                f'look alike, so here is each theme on its own; grey dots are the other comments.</p>{panels}')
        caption = ""
    keys = f'<div class="keys">{caption}</div>' if caption else ""
    return f'<figure class="wide">{head}{body}{keys}</figure>'


def _fig_shares(report: Report) -> str:
    if not report.themes:
        return ""
    width, row = 1040, 62
    total = max(report.n_clustered_comments, 1)
    top = max(len(t.comment_ids) for t in report.themes) / total
    bar_w = width - 190
    rows = []
    for n, t in enumerate(report.themes):
        share = len(t.comment_ids) / total
        y = n * row
        w = max(share / top * bar_w, 6)
        rows.append(
            f'<text class="bl" x="0" y="{y + 18}">{_e(t.label)}</text>'
            f'<path d="M0,{y + 28} h{w - 5:.1f} a5,5 0 0 1 5,5 v8 a5,5 0 0 1 -5,5 h-{w - 5:.1f} z" fill="{_var(n)}"/>'
            f'<text class="tick" x="{w + 12:.1f}" y="{y + 44}">{share:.0%} · {_people(t.n_speakers)}</text>')
    height = len(report.themes) * row
    return (f'<figure class="wide"><p class="ft">How big each theme is</p>'
            f'<p class="fs">Share of the {report.n_clustered_comments} grouped comments, and how many people wrote them.</p>'
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Share of comments by theme">{"".join(rows)}</svg>'
            f'</figure>')


def _branches(comments: list[dict]) -> tuple[int, dict[int, list[int]], list[int]]:
    """Reply tree over the live comments: root index, children (in thread order), branch sizes.

    A comment whose parent is missing (deleted, or outside the thread) hangs
    from the opening post, so every comment appears once.
    """
    index = {c["u"].id: i for i, c in enumerate(comments)}
    root = next((i for i, c in enumerate(comments) if not c["u"].parent_id), 0)
    children: dict[int, list[int]] = {i: [] for i in range(len(comments))}
    for i, c in enumerate(comments):
        if i != root:
            children[index.get(c["u"].parent_id or "", root)].append(i)
    size = [1] * len(comments)

    def total(i: int) -> int:
        size[i] = 1 + sum(total(k) for k in children[i])
        return size[i]

    total(root)
    return root, children, size


def _fig_shape(report: Report, comments: list[dict]) -> str:
    """Icicle chart of the reply tree: one row per reply level, width = comments in the branch."""
    if len(comments) < 2:
        return ""
    root, children, size = _branches(comments)
    width, row_h = 1040, 40
    unit = width / size[root]
    folded = len(report.themes) > SCATTER_CAP
    cells, depth_max = [], 0
    stack = [(root, 0.0, 0)]
    while stack:
        i, x, d = stack.pop()
        depth_max = max(depth_max, d)
        c, w = comments[i], size[i] * unit
        t = c["theme"]
        if t < 0:
            fill, title = "var(--blank)", "No theme"
        elif folded and t >= SCATTER_CAP:
            fill, title = "var(--other)", report.themes[t].label
        else:
            fill, title = _var(t), report.themes[t].label
        gap = min(2.0, w * 0.25)
        branch = f"{_plural(size[i], 'comment')} in this branch" if size[i] > 1 else "no replies"
        meta = " · ".join(filter(None, ["opening post" if i == root else f"reply level {d}", branch, _meta(c)]))
        cells.append(
            f'<g class="pt" tabindex="0" data-c="{_e(fill)}" data-t="{_e(title)}" data-x="{_e(c["text"])}"'
            f' data-m="{_e(meta)}" data-u="{_e(c["url"] or "")}"><rect class="m" x="{x + gap / 2:.2f}"'
            f' y="{d * row_h + 1:.1f}" width="{max(w - gap, 0.6):.2f}" height="{row_h - 2}" rx="{min(3, w / 4):.1f}"'
            f' fill="{fill}"/></g>')
        offset = x
        for k in children[i]:
            stack.append((k, offset, d + 1))
            offset += size[k] * unit
    height = (depth_max + 1) * row_h
    keys = _keys(report, min(len(report.themes), SCATTER_CAP), folded, square=True)
    return (f'<figure class="wide"><p class="ft">How the conversation branched</p>'
            f'<p class="fs">The top bar is the opening post; each row below is one level of replies. A comment\'s width '
            f'is the number of comments in its branch, so wide blocks are the biggest sub-conversations.</p>'
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Reply tree, one row per reply level">'
            f'{"".join(cells)}</svg><div class="keys">{keys}</div></figure>')


def _fig_quality(report: Report, conversation: Conversation | None, comments: list[dict]) -> str:
    """Per theme, every comment by quality score; filled = the shortlist synthesis read."""
    if conversation is None or not report.themes:
        return ""
    by_id = {c["u"].id: c for c in comments}
    if not any(c["u"].quality_score is not None for c in comments):
        return ""
    from synthesis import SHORTLIST  # importable once .report has set up the path

    size = int(report.components.get("synthesis", {}).get("shortlist_size") or SHORTLIST)
    width, label_h, strip_h, gap, pad = 1040, 26, 34, 22, 8
    rows, y = [], 0
    for n, t in enumerate(report.themes):
        members = [by_id[i] for i in t.comment_ids if i in by_id and by_id[i]["u"].quality_score is not None]
        ranked = sorted(members, key=lambda c: -c["u"].quality_score)
        read = {c["u"].id for c in ranked[:size]}
        rows.append(f'<text class="bl" x="0" y="{y + 18}">{_e(t.label)}</text>'
                    f'<text class="tick" x="{width}" y="{y + 18}" text-anchor="end">Claude read {len(read)} of '
                    f'{len(members)}</text>')
        mid = y + label_h + strip_h / 2
        rows.append(f'<line x1="{pad}" x2="{width - pad}" y1="{mid}" y2="{mid}" stroke="var(--p2)"/>')
        dots = []
        for k, c in enumerate(sorted(members, key=lambda c: c["u"].id in read)):  # shortlisted drawn on top
            q = c["u"].metadata.get("quality", {})
            x = pad + c["u"].quality_score * (width - 2 * pad)
            jitter = ((zlib.crc32(c["u"].id.encode()) % 7) - 3) * 3.5
            picked = c["u"].id in read
            meta = " · ".join(filter(None, [f"quality {c['u'].quality_score:.2f}"] + [
                f"{d} {q[d]:.1f}" for d in ("civility", "relevance", "reasoning", "constructiveness") if d in q] +
                ["read by Claude" if picked else "not read by Claude", "click to open" if c["url"] else ""]))
            dots.append(_mark(x, mid + jitter, _var(n), t.label, c, meta, 6 if len(members) < 60 else 4.5,
                              hollow=not picked))
        rows.append("".join(dots))
        y += label_h + strip_h + gap
    axis = (f'<text class="tick" x="{pad}" y="{y + 4}">lower quality</text>'
            f'<text class="tick" x="{width - pad}" y="{y + 4}" text-anchor="end">higher quality</text>')
    return (f'<figure class="wide"><p class="ft">Which comments the claims came from</p>'
            f'<p class="fs">Each dot is a comment, placed by its quality score from the comment-quality model '
            f'(how well it reasons and how constructive it is). Filled dots are each theme\'s {size} highest-scoring '
            f'comments: the only ones Claude read to write that theme\'s claims.</p>'
            f'<svg viewBox="0 0 {width} {y + 10}" role="img" aria-label="Comment quality by theme">'
            f'{"".join(rows)}{axis}</svg></figure>')


def _fig_health(report: Report, conversation: Conversation | None) -> str:
    """Where the health band came from: the risk on the band scale, and the inputs that moved it."""
    info = (conversation.metadata.get("derailment_risk") if conversation is not None else None) or {}
    drivers = info.get("drivers")
    if report.health is None or not drivers:
        return ""
    width, risk = 1040, report.health.risk
    low, high = info.get("band_edges", (1 / 3, 2 / 3))
    segs = [(0.0, low, "Low", "var(--p1)"), (low, high, "Medium", "var(--p2)"), (high, 1.0, "High", "var(--p3)")]
    scale = "".join(
        f'<rect x="{a * width + 1:.1f}" y="0" width="{(b - a) * width - 2:.1f}" height="40" rx="4" fill="{f}"/>'
        f'<text class="tick" x="{(a + b) / 2 * width:.1f}" y="26" text-anchor="middle" style="fill:var(--navy)">{lbl}</text>'
        for a, b, lbl, f in segs)
    mx = risk * width
    scale += (f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="-6" y2="46" stroke="var(--navy)" stroke-width="3"/>'
              f'<text class="lbl" x="{min(max(mx, 40), width - 40):.1f}" y="66" text-anchor="middle">score {risk:.2f}</text>')
    label_w, zero, half, row = 420, 730, 230, 52
    top = max(abs(d["effect"]) for d in drivers) or 1
    bars = [f'<text class="tick" x="{zero - 8}" y="14" text-anchor="end">← lowered the risk</text>'
            f'<text class="tick" x="{zero + 8}" y="14">raised the risk →</text>']
    y0 = 28
    for k, d in enumerate(drivers):
        y = y0 + k * row
        w = abs(d["effect"]) / top * half
        x = zero if d["effect"] >= 0 else zero - w
        far = abs(d["z"]) >= 3
        note = (f'{abs(d["z"]):.0f} SD {"above" if d["z"] > 0 else "below"} the training average'
                if far else "within the training range")
        bars.append(f'<text class="bl" x="0" y="{y + 18}">{_e(d["label"])}</text>'
                    f'<text class="tick" x="0" y="{y + 38}" style="font-size:14px">{_e(note)}</text>'
                    f'<rect x="{x:.1f}" y="{y + 6}" width="{max(w, 2):.1f}" height="20" rx="4" fill="var(--slate)"/>'
                    f'<text class="tick" x="{width}" y="{y + 22}" text-anchor="end">{_signed(d["effect"])}</text>')
    h = y0 + len(drivers) * row
    bars.append(f'<line x1="{zero}" x2="{zero}" y1="{y0 - 4}" y2="{h - 18}" stroke="var(--p4)"/>')
    other = info.get("other_effect")
    if other is not None:
        bars.append(f'<text class="tick" x="0" y="{h + 22}">All other inputs together: {_signed(other)}</text>')
        h += 32
    return (f'<figure class="wide"><p class="ft">Why the health band is {report.health.band}</p>'
            f'<p class="fs">The health model scores the thread from its structure and how civil its replies read. '
            f'Below: where the score falls between the bands, and the inputs that moved it most (effect on the '
            f'model\'s log-odds). Inputs far outside the training data mean the model is extrapolating.</p>'
            f'<svg viewBox="0 -8 {width} 84" role="img" aria-label="Health score on the band scale">{scale}</svg>'
            f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="Inputs that moved the health score"'
            f' style="margin-top:28px">{"".join(bars)}</svg></figure>')


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def _theme_sections(report: Report) -> str:
    out = []
    for n, t in enumerate(report.themes):
        claims = "".join(
            f'<li><span class="ct">{_e(c.text)}</span><span class="cm">'
            f'{" · ".join(filter(None, [_people(c.n_speakers) if c.n_speakers else "", _plural(len(c.citations), "quote")]))}'
            f'</span></li>'
            for c in t.claims[:CLAIMS_SHOWN])
        out.append(
            f'<section class="theme" id="{_e(t.id)}"><h2><i class="sw" style="background:{_var(n)}"></i>{_e(t.label)}</h2>'
            f'<p class="meta">{_plural(len(t.comment_ids), "comment")} · {_people(t.n_speakers)}</p>'
            f'<p>{_e(t.summary)}</p>'
            f'{f"<p class=cl>Claims ({len(t.claims)})</p><ol class=claims>{claims}</ol>" if claims else ""}</section>')
    return (f'<div><p class="ft">What each theme says</p>'
            f'<p class="fs">For each theme, Claude wrote a summary and the strongest specific points people made '
            f'(claims). Every claim cites exact quotes, checked word for word against the comments; "people" counts '
            f'everyone who made the point. The quotes are in report.md.</p></div>'
            f'<div class="themes">{"".join(out)}</div>')


def _meta_line(report: Report, conversation: Conversation | None) -> str:
    ref = report.conversation
    source = {"reddit": "Reddit", "hackernews": "Hacker News"}.get(ref.source, ref.source)
    parts = [f'<a href="{_e(ref.url)}" target="_blank" rel="noopener">{_e(source)}</a>' if ref.url else _e(source),
             f"{ref.n_comments} comments", _people(ref.n_speakers)]
    if report.themes:
        parts.append(_plural(len(report.themes), "theme"))
    if report.health is not None:
        parts.append(f"{report.health.band} risk of hostility")
    if conversation is not None and report.themes and not check_grounding(report, conversation):
        parts.append("all quotes verified")
    return f'<p class="meta">{" · ".join(p for p in parts if p)}</p>'


def _foot(report: Report) -> str:
    table = "".join(
        f'<tr><td>{_e(t.label)}</td><td class="r">{len(t.comment_ids)}</td><td class="r">{t.n_speakers}</td>'
        f'<td class="r">{len(t.claims)}</td><td class="r">{t.share_of_comments:.0%}</td></tr>'
        for t in report.themes)
    notes = [f"Generated {report.generated_at:%Y-%m-%d}. Every claim and its quotes are in report.md."]
    if report.health is not None:
        notes.append(_e(report.health.note))
    data = (f'<details><summary>Data table</summary><table><tr><th>Theme</th><th class="r">Comments</th>'
            f'<th class="r">People</th><th class="r">Claims</th><th class="r">Share</th></tr>{table}</table></details>'
            if table else "")
    return f'<div class="foot">{" ".join(notes)}{data}</div>'


def to_html(report: Report, conversation: Conversation | None = None) -> str:
    """The report as one self-contained HTML page. Pass the analysed thread for the map and thread shape."""
    css = CSS.replace("%SERIES%", "".join(f"--s{i + 1}:{c};" for i, c in enumerate(SERIES)))
    comments = _comments(report, conversation) if conversation is not None else []
    # themes first, then their claims, then where the claims and the health band came from
    before = _fig_map(report, comments) + _fig_shares(report)
    after = _fig_quality(report, conversation, comments) + _fig_shape(report, comments) + _fig_health(report, conversation)
    themes = _theme_sections(report) if report.themes else '<p class="meta">No themes.</p>'
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(report.title)}</title>
<link rel="stylesheet" href="{FONTS}"><style>{css}</style></head>
<body><main class="di">
<header class="band"><div class="wide"><h1>{_e(report.title)}</h1>{_meta_line(report, conversation)}</div></header>
<div class="body">{before}
<section class="wide claimsec">{themes}</section>{after}
<div class="wide">{_foot(report)}</div></div>
<div id="tip" role="tooltip"></div>
</main><script>{SCRIPT}</script></body></html>
"""


__all__ = ["to_html"]
