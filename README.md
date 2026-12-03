# Street morphology, digital foodscapes, and pedestrian access to transit in Jakarta

Reproduction materials for the manuscript by Francisco Benita and Rafael Martínez.

## Repository contents

| Path | Contents |
| --- | --- |
| main.tex, references_quant.bib, oega.bst | Revised manuscript, references, and bibliography style |
| Results/Figures and Results/Tables | Figure and table files used by the revised manuscript |
| Results/log.tex | Statistical audit for the archived analysis run, including SHA-256 hashes for its inputs |
| Code/08_corridor_econometrics_and_assets.py | Main analysis and figure/table exporter |
| data/processed | The three grid GeoParquets and transit-node GeoParquet consumed by the exporter |
| scripts/04–06 | Upstream extraction, food reclassification, and grid aggregation source for interpreting the processed inputs |
| CITATION.cff | Author and citation metadata for the repository |

## Reproduce the analysis

Use Python 3.12 and run from the repository root. In PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Code/08_corridor_econometrics_and_assets.py --processed-dir data/processed --results-dir reproduced
~~~

The script writes its statistical log, figures, and LaTeX tables to the output directory. This run starts from the four archived GeoParquet inputs. Upstream scripts are included for provenance. Starting upstream would require the original source snapshots, additional dependencies, and the respective data access credentials. The manuscript assets in Results are the files selected and formatted for the revised paper.

## Compile the manuscript

Run pdfLaTeX and BibTeX from the repository root, or select main.tex as the main document in Overleaf and use pdfLaTeX.

~~~shell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
~~~

## Data and image sources

The manuscript documents the use of OpenStreetMap, Mapillary, Overture Maps Places, 2019 BPS population totals, and WorldPop 2025 weights. The archived grids contain derived cell-level indicators. The Dukuh Atas example photo is by Fikri RA (2022), reproduced unmodified under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:North_pedestrian_crossings_at_Dukuh_Atas_transit_park,_2022.jpg). The photo is illustrative.

## Archival release

The citation file identifies this repository and its authors. Use the DOI assigned to the archived release when a Zenodo record is available.
