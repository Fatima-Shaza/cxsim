import warnings

import pytest

from cxsim import SimConfig, generate


@pytest.fixture(scope="session")
def cohort():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(SimConfig(n=4000, seed=11))


@pytest.fixture(scope="session")
def cohort_surv():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(SimConfig(n=2000, seed=12, simulate_survival=True))
