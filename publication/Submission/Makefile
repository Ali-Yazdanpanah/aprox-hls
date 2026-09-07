# Build the DATE/IEEE manuscript and resolve its BibTeX references.
# Override tools when needed, e.g. `make PDFLATEX=xelatex`.

PDFLATEX ?= pdflatex
BIBTEX ?= bibtex
MAIN := main

.PHONY: all pdf check-deps clean

all: pdf

pdf: $(MAIN).pdf

check-deps:
	@command -v $(PDFLATEX) >/dev/null || { \
		echo "error: $(PDFLATEX) is required. Install: apt install texlive-latex-base"; \
		exit 1; \
	}
	@command -v $(BIBTEX) >/dev/null || { \
		echo "error: $(BIBTEX) is required. Install: apt install texlive-latex-base"; \
		exit 1; \
	}
	@command -v kpsewhich >/dev/null || { \
		echo "error: kpsewhich is required. Install: apt install texlive-base"; \
		exit 1; \
	}
	@kpsewhich ptmr7t.tfm >/dev/null || { \
		echo "error: IEEEtran requires the Times font metric ptmr7t.tfm."; \
		echo "       Install: apt install texlive-fonts-recommended"; \
		exit 1; \
	}
	@kpsewhich algorithmic.sty >/dev/null || { \
		echo "error: main.tex requires algorithmic.sty."; \
		echo "       Install: apt install texlive-science"; \
		exit 1; \
	}
	@kpsewhich IEEEtran.bst >/dev/null || { \
		echo "error: BibTeX requires IEEEtran.bst."; \
		echo "       Install: apt install texlive-publishers"; \
		exit 1; \
	}

$(MAIN).pdf: check-deps $(MAIN).tex $(MAIN).bib IEEEtran.cls
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
		$(MAIN).pdf
