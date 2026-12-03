"""MBMF 10.0.4, based on the archived 10.0.3 research release."""
import warnings as _warnings

__version__ = "10.0.4"

# Applied in the main process and in every isolated job worker: these warnings
# repeat thousands of times and carry no information about the experiment.
for _pattern in (".*DataFrame is highly fragmented.*", ".*use_deterministic_algorithms.*",
                 ".*Sparse invariant checks are implicitly disabled.*", ".*NumPy array is not writable.*",
                 ".*inplace keyword in DataFrame.rename is deprecated.*",
                 ".*is not supported as a fill value.*"):
    _warnings.filterwarnings("ignore", message=_pattern)
