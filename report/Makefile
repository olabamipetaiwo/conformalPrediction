# Build the NAR-styled report. Requires texlive (HiPerGator: module load texlive/2023).
# The manuscript is split across sections/*.tex, wired together by main.tex.
TEX = main

.PHONY: all words clean
all: $(TEX).pdf

$(TEX).pdf: $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex

# Approximate body word count across all \input-ed section files (excludes refs).
# texcount ships with texlive; -inc follows \input, -sum totals the sections.
words:
	@texcount -inc -sum -q $(TEX).tex 2>/dev/null || \
	  echo "texcount not found (module load texlive/2023)"

clean:
	rm -f $(TEX).aux $(TEX).log $(TEX).out $(TEX).bbl $(TEX).blg
