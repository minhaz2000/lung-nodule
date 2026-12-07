"""pytest entry point for the CPU end-to-end test scripts in this folder.

Each test_0*.py file is a standalone script (``python tests/test_07_external_lndb.py``) that runs a
notebook's code cells on synthetic data and exits non-zero on any failed check. pytest does not collect
those scripts as tests (they define no ``test_`` functions), so this module runs each of them in a
subprocess and asserts that it succeeds. Runtime on a 4-core CPU: tens of minutes in total (notebook 05 suite is the longest).
"""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = ["test_05_unified_experiments.py", "test_05_multimodel_pub.py", "test_06_protocol_ladder.py",
           "test_07_external_lndb.py", "test_08_smr.py", "test_09_final_on_smr.py"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_notebook_script(script):
    r = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE.parent, capture_output=True, text=True)
    assert r.returncode == 0, f"{script} failed (exit {r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}"
