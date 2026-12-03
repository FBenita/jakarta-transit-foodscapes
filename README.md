# Street morphology, digital foodscapes, and pedestrian access to transit in Jakarta

Reproduction materials for the manuscript **Street morphology, digital foodscapes, and pedestrian access to transit in Jakarta**

## Repository contents

| Path | Contents |
| --- | --- |
| Results/Figures and Results/Tables | Figure and table files |
| Code/08_corridor_econometrics_and_assets.py | Main analysis and figure/table exporter |
| data/processed | The three grid GeoParquets and transit-node GeoParquet consumed by the exporter |
| scripts/04–06 | Upstream extraction, food reclassification, and grid aggregation source for interpreting the processed inputs |

## Reproduce the analysis

Use Python 3.12 and run from the repository root. In PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Code/08_corridor_econometrics_and_assets.py --processed-dir data/processed --results-dir reproduced
~~~


## Data and image sources

The manuscript documents the use of OpenStreetMap, Mapillary, Overture Maps Places, 2019 BPS population totals, and WorldPop 2025 weights. The archived grids contain derived cell-level indicators.
