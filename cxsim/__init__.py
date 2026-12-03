"""cxsim: synthetic cervical-cancer cohorts with a known ground-truth causal structure."""
from .config import SimConfig, SimConfigV2, config_for_version, v2_config
from .cohort import Cohort, generate, generate_external, small_cohort_config, temporal_split
from .suite import SuiteSpec, make_benchmark_suite

__all__ = ["SimConfig", "SimConfigV2", "v2_config", "config_for_version", "Cohort", "generate", "generate_external",
           "temporal_split", "small_cohort_config", "make_benchmark_suite", "SuiteSpec"]
__version__ = "2.0.0"  # package; benchmark v1 = tag benchmark-v1, v2 = SimConfigV2
