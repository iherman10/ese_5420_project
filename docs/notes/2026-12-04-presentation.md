# Presentation figures
Created: 2026-12-04
Scope: How the 5-minute talk's charts and new numbers are made.

- The slide outline is `analysis/paper/third_draft/presentation_outline.md`.
- Charts come from `analysis/paper/third_draft/make_slide_figures.py`, a plain script. It writes PNGs to `analysis/paper/third_draft/slide_figures/`.
- The charts are slide-size versions of the paper's figures. They use plain matplotlib, larger fonts and fewer panels.
- Model results are read from the saved results in `results/`. Nothing is refit or re-scored.
- The cohort is rebuilt with `common` for these:
  - the length-of-stay histogram;
  - the long-stay rate by group;
  - the bed-days share;
  - the test labels the calibration chart needs.
- One new number is printed for the talk: the long stays' share of all bed-days. It is not in the paper. Stays recorded as "120+" count as 120 days, so the share is a slight underestimate.
