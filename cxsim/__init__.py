"""cxsim: synthetic cervical-cancer cohorts with a known ground-truth causal structure."""
from .config import SimConfig
from .cohort import Cohort, generate, generate_external, small_cohort_config, temporal_split
from .suite import SuiteSpec, make_benchmark_suite

__all__ = ["SimConfig", "Cohort", "generate", "generate_external", "temporal_split", "small_cohort_config",
           "make_benchmark_suite", "SuiteSpec"]
__version__ = "1.0.0"
