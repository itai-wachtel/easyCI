---
name: scientific-ui
description: Use when building, styling, or refactoring UI components, tables, forms, or statistical inference views to apply a crisp editorial scientific aesthetic
---

# Scientific UI

A crisp, editorial, scientific look: quiet surfaces, one accent, hairline structure,
and numbers that line up. Apply these rules to every component, table, form, and
statistical inference view.

## Colour

- **Light mode is the default.**
  - Background: `#FAFAF8`
  - Surface (cards, panels, tables): `#FFFFFF`
  - Primary ink (body text, headings, values): `#141413`
  - Muted ink (labels, captions, axis text, notes): `#5C5C57`
- **One accent colour only: `#0F4C5C`.** Use it for primary actions, focus rings,
  active states, links, and the single highlighted mark in a plot.
- **No indigo, violet, or neon. No gradients.**

## Depth and shape

- Show depth with **1px solid `#E2E2DC` hairline borders**, not drop shadows.
- **No `box-shadow` and no `shadow-*` classes.**
- **Border radius is at most 4px** (`rounded-sm`). Never use pill shapes or large rounding.

## Numbers

- Set every number a reader compares in **monospace with
  `font-variant-numeric: tabular-nums`**. This covers:
  - p-values
  - confidence intervals
  - test statistics
  - standard errors
  - every numeric table column
- Right-align numeric table columns so the decimal places line up.

## Layout

- **Parameter controls go in a compact left rail.** This includes inputs, sliders,
  test options, the confidence level, and data upload.
- **The main area holds the results:** plots, hypotheses, and summary tables, in
  reading order.

## Hard constraint

- **Never alter statistical calculations, state, or backend logic when restyling.**
- A restyle changes only presentation: CSS, theme config, layout containers, and markup.
- If a visual change seems to need a logic change, stop and ask first.
- After restyling, run the test suite. Every test that passed before must still pass.
