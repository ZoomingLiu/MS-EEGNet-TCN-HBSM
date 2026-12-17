"""Local study outputs for the four-channel CHB-MIT experiments."""
from .paths import project_root

STUDY = project_root() / "reports" / "chbmit"
COVERAGE = STUDY / "01_coverage"
FOUR_CHANNEL = STUDY / "02_four_channel"
EDF_HISTORY = STUDY / "03_edf_history"
CLASS_BALANCE = STUDY / "04_class_balance"
ERROR_ANALYSIS = STUDY / "05_error_analysis"
RECORD_CONTROLS = STUDY / "06_record_controls"
EEG_SIGNALS = STUDY / "07_eeg_signals"
TEMPORAL_ORDER = STUDY / "08_temporal_order"
RESOLUTION = STUDY / "09_resolution"
