# Track 1 midterm report

The editable LaTeX source is [report.tex](report.tex). The compiled draft is [report.pdf](../output/pdf/report.pdf). The team-member line is blank for the team to fill in.

The source uses the official 2026 NeurIPS style in preprint mode. The NeurIPS 2026 Program Chairs distribute the template under CC BY 4.0. The copy of [neurips_2026.sty](neurips_2026.sty) is unmodified. [Author kit](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) · [Template and license](https://www.overleaf.com/latex/templates/formatting-instructions-for-neurips-2026/bjdwqfdkyftc)

Compile from this directory with TeX Live or another LaTeX distribution.

~~~powershell
pdflatex '-interaction=nonstopmode' '-halt-on-error' report.tex
~~~

The figures are cropped from the RGB Lift (seed 100), Stack (seed 105), and Sort (seed 100) simulation runs. Run commands and source evidence are linked from the project [README](../README.md).
