"""Render a `Report` as Markdown for people to read.

    from discussion_intelligence import analyze, to_markdown
    Path("report.md").write_text(to_markdown(analyze(thread)))

The Markdown holds only what the report holds: labels, summaries, claims and
short quotes, each quote linked to its comment when the source gives a link.
No usernames; a citation by the thread's original poster is marked as such.
"""

from __future__ import annotations

from .report import Citation, Report

ROLE_NOTE = {"original_poster": "original poster", "maintainer": "maintainer", "contributor": "contributor"}


def _quote(citation: Citation) -> str:
    quote = " ".join(citation.quote.split()).replace("*", r"\*")
    source = f"[comment]({citation.url})" if citation.url else "comment"
    role = ROLE_NOTE.get(citation.speaker_role or "")
    return f'"{quote}" ({source}{", " + role if role else ""})'


def _people(n: int | None) -> str:
    return "" if n is None else f"{n} {'person' if n == 1 else 'people'}"


def to_markdown(report: Report) -> str:
    """The report as a Markdown document."""
    ref = report.conversation
    lines = [f"# {report.title}", ""]
    facts = [ref.source, f"{ref.n_comments} comments", _people(ref.n_speakers),
             f"generated {report.generated_at:%Y-%m-%d}"]
    if ref.url:
        facts.append(f"[thread]({ref.url})")
    lines += [" · ".join(f for f in facts if f), ""]

    if report.health is not None:
        h = report.health
        lines += ["## Conversation health", "",
                  f"**{h.band.capitalize()} risk** of the discussion turning hostile.", ""]
        if h.note:
            lines += [f"_{h.note}_", ""]

    lines += ["## Themes", ""]
    if not report.themes:
        lines += ["No themes: see Limitations.", ""]
    for n, theme in enumerate(report.themes, start=1):
        share = f"{theme.share_of_comments:.0%} of clustered comments"
        lines += [f"### {n}. {theme.label}", "",
                  f"{share} · {len(theme.comment_ids)} comments · {_people(theme.n_speakers)}", "",
                  theme.summary, ""]
        lines += [f"- {_quote(c)}" for c in theme.summary_citations] + [""]
        if theme.claims:
            lines += ["**Strongest claims**", ""]
            for k, claim in enumerate(theme.claims, start=1):
                made_by = f" _({_people(claim.n_speakers)})_" if claim.n_speakers else ""
                lines.append(f"{k}. {claim.text}{made_by}")
                lines += [f"    - {_quote(c)}" for c in claim.citations]
            lines.append("")
        if theme.discourse_acts:
            acts = ", ".join(f"{act} {count}" for act, count in
                             sorted(theme.discourse_acts.items(), key=lambda item: -item[1]))
            lines += [f"Comment types: {acts}", ""]

    if report.limitations:
        lines += ["## Limitations", ""] + [f"- {item}" for item in report.limitations] + [""]

    lines += ["## How this report was made", ""]
    lines.append(f"Stages run: {', '.join(report.run.stages_run) or 'none'}.")
    for name, reason in report.run.stages_skipped.items():
        lines.append(f"Skipped {name}: {reason}")
    lines += ["", f"Report schema {report.schema_version}.", ""]
    return "\n".join(lines)


__all__ = ["to_markdown"]
