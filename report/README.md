# Final report (NAR-styled)

`report.tex` is the CAP 6545 final report, laid out to Nucleic Acids Research
(NAR) conventions: two-column, 10pt, numbered Vancouver-style references, target
≤ 7 pages and ≤ 5000 words excluding references. It has the six required
sections: Introduction/background, Data description, Methods, Results, Comparison
with alternative approaches, Conclusion and discussion.

## Build

```
module load texlive/2023   # HiPerGator
make                       # -> report.pdf (runs pdflatex twice)
make words                 # approximate body word count (excludes references)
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
