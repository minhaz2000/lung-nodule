# Protocol ladder results (notebooks 06)

One CSV per split, extracted with [`tools/extract_notebook_results.py`](../../tools/extract_notebook_results.py)
from the table printed at the end of each executed notebook in
[`notebooks/06_protocol_ladder/`](../../notebooks/06_protocol_ladder/). The notebooks' own output files
(`ladder_*.csv`, `summary_ladder_*.json`) were written to `/kaggle/working` and not exported.

Only level L0 of the `patient` split is a valid performance estimate. All other rows are tagged LEAKY, SUBSET,
METRIC or COMBINED and show how much each reporting choice inflates the score of the same model.

Note: `results/lidc/agg_protocol_ladder.csv` is a different file: notebook 05's aggregate of its five models on
the patient split, not the output of notebooks 06.
