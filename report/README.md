# Final report (NAR-styled)

The CAP 6545 final report, laid out to Nucleic Acids Research (NAR) conventions:
two-column, 10pt, numbered Vancouver-style references, target ≤ 7 pages and
≤ 5000 words excluding references. It has the six required sections:
Introduction/background, Data description, Methods, Results, Comparison with
alternative approaches, Conclusion and discussion.

## Layout

The manuscript is modular — edit the section files, not `main.tex`:

```
main.tex              preamble, title/author, abstract wrapper, \input wiring
sections/abstract.tex
sections/introduction.tex
sections/data.tex
sections/methods.tex
sections/results.tex
sections/comparison.tex
sections/discussion.tex
sections/availability.tex
sections/references.tex   the \bibitem list
figures/                  figures referenced by results.tex
```

`main.tex` only wires the pieces together; add a section by creating
`sections/<name>.tex` and `\input`-ing it in the body of `main.tex`.

## Build

```
module load texlive/2023   # HiPerGator
make                       # -> main.pdf (runs pdflatex twice)
make words                 # body word count across all sections (excludes refs)
make clean                 # remove aux/log artifacts
```

## Official NAR / OUP template

NAR is typeset with Oxford University Press's `oup-authoring-template.cls`
("contemporary" option), distributed as a zip by OUP and available on Overleaf.
That class is **not** installable in this offline environment, so this file
reproduces NAR's format with the standard `article` class (compiles here). For a
camera-ready submission, paste the body and `\bibitem` list into the official OUP
template — the section structure maps one-to-one. Author guidelines:
<https://academic.oup.com/nar/pages/author-guidelines>.

## Status

Section bodies are stubbed with `% TODO` outlines. Results/figures are filled
from `../docs/results_summary.md` once the GBT, seed-variance, classifier-refit,
and BDB exact-binomial runs complete.
