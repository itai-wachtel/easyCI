"""The look of the page: CSS and small pieces of HTML. No maths and no logic.

The colours and fonts of the built-in widgets come from .streamlit/config.toml.
This file adds what the theme cannot do: the masthead, section titles, the
verdict card, monospace numbers and the footer.

Style rules (.claude/skills/scientific-ui/SKILL.md): one accent colour, depth
from 1px hairline borders instead of shadows, corners of at most 4px, and every
statistic in a monospace font with digits of equal width.
"""

from html import escape

import streamlit as st

# The same names in both modes, so the CSS below is written only once.
PALETTES = {
    "light": {
        "bg": "#FAFAF8",
        "surface": "#FFFFFF",
        "ink": "#141413",
        "muted": "#5C5C57",
        "line": "#E2E2DC",
        "accent": "#0F4C5C",
        "accent_tint": "rgba(15, 76, 92, 0.06)",
        # Verdict colours carry a meaning (real / borderline / none), so they
        # are kept apart from the accent and always come with an icon and words.
        "real": "#2E6B47",
        "borderline": "#9A6512",
        "none": "#5C5C57",
    },
    "dark": {
        "bg": "#141413",
        "surface": "#1C1C1A",
        "ink": "#EDEDE8",
        "muted": "#A3A39C",
        "line": "#2E2E2B",
        "accent": "#5FA3B3",
        "accent_tint": "rgba(95, 163, 179, 0.08)",
        "real": "#6FBF8E",
        "borderline": "#D9A347",
        "none": "#A3A39C",
    },
}

CSS = """
<style>
:root {
  --eci-bg: %(bg)s; --eci-surface: %(surface)s; --eci-ink: %(ink)s; --eci-muted: %(muted)s;
  --eci-line: %(line)s; --eci-accent: %(accent)s; --eci-accent-tint: %(accent_tint)s;
  --eci-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Depth comes from hairlines, never from shadows. */
.stApp *, .stApp *::before, .stApp *::after { box-shadow: none !important; }

/* Page width and the empty band Streamlit leaves at the top. */
[data-testid="stMainBlockContainer"] { max-width: 980px; padding-top: 2.2rem; }
[data-testid="stHeader"] { background: transparent; }

/* --- Left rail: compact parameter controls --------------------------------- */
[data-testid="stSidebarContent"] { padding-top: 0.25rem; }
[data-testid="stSidebarUserContent"] { padding: 0.5rem 1.1rem 2rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }
[data-testid="stSidebar"] label p { font-size: 0.85rem; }
.eci-rail-brand {
  font-weight: 650; font-size: 1.05rem; letter-spacing: -0.01em; color: var(--eci-ink);
  padding-bottom: 0.7rem; border-bottom: 1px solid var(--eci-line); margin-bottom: 0.2rem;
}
.eci-rail-brand span { color: var(--eci-accent); }
.eci-rail-heading {
  font-size: 0.7rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--eci-muted); margin: 1rem 0 0.1rem;
  padding-top: 0.8rem; border-top: 1px solid var(--eci-line);
}

/* --- Masthead -------------------------------------------------------------- */
.eci-hero { padding: 0 0 1.3rem; margin-bottom: 1.4rem; border-bottom: 1px solid var(--eci-line); }
.eci-eyebrow {
  font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--eci-accent); margin-bottom: 0.5rem;
}
.eci-title { font-size: 2.1rem; font-weight: 650; line-height: 1.15; letter-spacing: -0.02em; color: var(--eci-ink); }
.eci-lead { font-size: 1rem; color: var(--eci-muted); margin: 0.45rem 0 0.9rem; max-width: 42rem; }
.eci-badges { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.eci-badges span {
  font-size: 0.75rem; font-weight: 500; color: var(--eci-muted);
  padding: 0.15rem 0.5rem; border: 1px solid var(--eci-line); border-radius: 2px;
}

/* --- Section titles in the main area ---------------------------------------- */
.eci-section {
  display: flex; align-items: baseline; gap: 0.65rem;
  margin: 2rem 0 0.6rem; padding-bottom: 0.45rem; border-bottom: 1px solid var(--eci-line);
}
.eci-step { font-family: var(--eci-mono); font-size: 0.8rem; font-weight: 500; color: var(--eci-accent); }
.eci-section-title { font-size: 1.25rem; font-weight: 650; letter-spacing: -0.01em; color: var(--eci-ink); }
.eci-section-note { font-size: 0.9rem; color: var(--eci-muted); margin: 0 0 0.8rem; }

/* --- Verdict card ------------------------------------------------------------ */
.eci-verdict {
  display: flex; gap: 0.9rem; align-items: flex-start;
  padding: 1rem 1.2rem; margin: 0.3rem 0 1.1rem; border-radius: 4px;
  background: var(--eci-surface); border: 1px solid var(--eci-line);
  border-left: 3px solid var(--eci-state);
}
.eci-real { --eci-state: %(real)s; }
.eci-borderline { --eci-state: %(borderline)s; }
.eci-none { --eci-state: %(none)s; }
.eci-icon {
  flex: none; width: 1.7rem; height: 1.7rem; border-radius: 2px;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.95rem; font-weight: 700; color: var(--eci-state); border: 1px solid var(--eci-state);
}
.eci-verdict-title { font-size: 1.1rem; font-weight: 650; color: var(--eci-ink); margin-bottom: 0.2rem; }
.eci-verdict-reason { color: var(--eci-muted); line-height: 1.55; }
.eci-cautions { margin-top: 0.8rem; padding-top: 0.7rem; border-top: 1px solid var(--eci-line); }
.eci-cautions b { font-size: 0.85rem; font-weight: 600; }
.eci-cautions ul { margin: 0.3rem 0 0; padding-left: 1.1rem; }
.eci-cautions li { font-size: 0.9rem; color: var(--eci-muted); margin: 0.15rem 0; }

/* --- Bordered boxes (number cards, charts) sit on the white surface ----------- */
[data-testid="stMain"] [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
[data-testid="stMain"] [data-testid="stColumn"] {
  background: var(--eci-surface);
}

/* --- Numbers: monospace, equal-width digits ------------------------------------ */
[data-testid="stMetricLabel"] p { font-size: 0.8rem; font-weight: 500; color: var(--eci-muted); }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  font-family: var(--eci-mono); font-variant-numeric: tabular-nums;
  font-weight: 500; font-size: 1.55rem; letter-spacing: -0.01em;
}
/* Numbers inside captions are written as `code`; show them as plain mono text. */
[data-testid="stCaptionContainer"] code {
  font-family: var(--eci-mono); font-variant-numeric: tabular-nums;
  background: transparent; color: var(--eci-ink); padding: 0; font-size: 0.95em;
}
/* Tables: hairline rules, numbers in mono and right-aligned. */
[data-testid="stTable"] table { border-collapse: collapse; width: 100%%; background: var(--eci-surface); }
[data-testid="stTable"] th, [data-testid="stTable"] td {
  border: none; border-bottom: 1px solid var(--eci-line); padding: 0.45rem 0.75rem;
}
[data-testid="stTable"] th { font-weight: 600; font-size: 0.8rem; color: var(--eci-muted); text-align: left !important; }
[data-testid="stTable"] thead th:not(:first-child) { text-align: right !important; }
[data-testid="stTable"] tbody th { color: var(--eci-ink); font-weight: 500; }
[data-testid="stTable"] td {
  font-family: var(--eci-mono); font-variant-numeric: tabular-nums; text-align: right !important;
}
.stCode code, .stCode pre { font-variant-numeric: tabular-nums; }

/* --- Sub-headings of the results ---------------------------------------------- */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 {
  font-size: 1.05rem; font-weight: 600; letter-spacing: -0.005em; padding-top: 0.8rem;
}

/* --- Footer ------------------------------------------------------------------- */
.eci-footer {
  margin-top: 3rem; padding-top: 1rem; font-size: 0.8rem; color: var(--eci-muted);
  border-top: 1px solid var(--eci-line);
}
</style>
"""

ICONS = {"real": "✓", "borderline": "!", "none": "–"}


def _html(text):
    """Show raw HTML. The pieces are joined without line breaks, because
    Markdown would turn indented lines into code blocks."""
    st.markdown(text, unsafe_allow_html=True)


def inject_css(dark=False):
    st.markdown(CSS % PALETTES["dark" if dark else "light"], unsafe_allow_html=True)


def hero():
    _html(
        '<div class="eci-hero">'
        '<div class="eci-eyebrow">easyCI · Statistics for ML experiments</div>'
        '<div class="eci-title">Is your model\'s improvement real, or just luck?</div>'
        '<p class="eci-lead">Give easyCI the results of two models in the panel on the '
        "left, and it tells you how much of the difference between them you can trust.</p>"
        '<div class="eci-badges">'
        "<span>Permutation tests</span><span>Exact McNemar</span>"
        "<span>Confidence intervals</span><span>Validated by simulation</span>"
        "</div></div>"
    )


def rail_brand():
    """The app name at the top of the left rail."""
    _html('<div class="eci-rail-brand">easy<span>CI</span></div>')


def rail_heading(title):
    """A small heading that separates groups of controls in the left rail."""
    _html(f'<div class="eci-rail-heading">{escape(title)}</div>')


def section(number, title, note=None):
    """A numbered section title in the main area, like "01 Results"."""
    _html(
        f'<div class="eci-section"><span class="eci-step">{number:02d}</span>'
        f'<span class="eci-section-title">{escape(title)}</span></div>'
        + (f'<p class="eci-section-note">{escape(note)}</p>' if note else "")
    )


def verdict_card(verdict, cautions):
    """The verdict as a card with an icon, and any cautions inside it."""
    caution_html = ""
    if cautions:
        items = "".join(f"<li>{escape(caution)}</li>" for caution in cautions)
        caution_html = f'<div class="eci-cautions"><b>Before you rely on this:</b><ul>{items}</ul></div>'
    _html(
        f'<div class="eci-verdict eci-{verdict.kind}">'
        f'<div class="eci-icon">{ICONS[verdict.kind]}</div>'
        f'<div><div class="eci-verdict-title">{escape(verdict.title)}</div>'
        f'<div class="eci-verdict-reason">{escape(verdict.reason)}</div>'
        f"{caution_html}</div></div>"
    )


def footer():
    _html(
        '<div class="eci-footer">easyCI · built by Itai Wachtel · '
        "every method checked on thousands of simulated experiments</div>"
    )
