"""nixel_data — recordings, schema, storage and analyses for NYX1-512 characterization.

Independent of the bench: everything here runs on saved files, including recordings made with Science's own
tools (synapsectl read / DiskWriter).

    from nixel_data import Recording, load, query, analysis
    rec = Recording.read("raw/noise-01_001.h5")
    rows = analysis.noise.noise_rows(rec, codes_per_v=1 / (rec.lsb_uv * 1e-6))
    df = load("results", "noise_channel")
"""
__version__ = "0.2.0"

from . import analysis  # noqa: E402,F401
from .recording import Recording  # noqa: E402,F401
from .schema import SCHEMA_VERSION, TABLES, validate  # noqa: E402,F401
from .store import Run, Session, load, query, sessions  # noqa: E402,F401
