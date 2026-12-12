TEX = /Library/TeX/texbin/pdflatex
BIB = /Library/TeX/texbin/bibtex

.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib
	$(TEX) -interaction=nonstopmode main.tex
	$(BIB) main
	$(TEX) -interaction=nonstopmode main.tex
	$(TEX) -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.lof main.lot main.fls main.fdb_latexmk main.synctex.gz
