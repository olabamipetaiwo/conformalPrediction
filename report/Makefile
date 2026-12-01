# Build the NAR-styled report. Requires texlive (HiPerGator: module load texlive/2023).
TEX = report

.PHONY: all words clean
all: $(TEX).pdf

$(TEX).pdf: $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex

# Approximate body word count (excludes the bibliography and LaTeX commands).
words:
	@detex $(TEX).tex 2>/dev/null | sed '/thebibliography/,$$d' | wc -w || \
	  echo "install detex, or use: texcount $(TEX).tex"

clean:
	rm -f $(TEX).aux $(TEX).log $(TEX).out $(TEX).bbl $(TEX).blg
