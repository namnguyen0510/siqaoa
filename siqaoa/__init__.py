"""
siQAOA -- sampling-interpolation QAOA for MaxCut.

Two protocols are benchmarked on the same instances, the same depths and the
same metrics.

    Optimised   COBYLA on the 2p angles, warm started along an INTERP ladder.
                The cost of a depth is every circuit the optimiser evaluated.

    Sampling    S parameter sets are drawn from a prior at p = 1, 2, 3 and an
                interpolation rule expands each draw to depth q.  No cost
                function is ever optimised.  The cost of a depth is the S
                circuits used to score the S expanded schedules.

Package layout
--------------
    instances.py   random 3-regular / weighted-3-regular / Erdos-Renyi graphs
                   with the brute-force optimum
    engine.py      Qiskit Aer statevector evaluator (batched), metrics, angle
                   canonicalisation; an optional exact numpy backend
    anchors.py     the endpoint conventions gamma(1) = gamma_end, beta(0) = beta_end
    gp.py          compact Gaussian process (Matern 5/2, marginal likelihood)
    rules/         one expansion rule per parameterisation
    priors.py      the sampling-track priors over the p = 1, 2, 3 base sets
    optimise.py    the Optimised track
    sampling.py    the Sampling track
    study.py       study configuration, cells, metadata
    runner.py      resumable process-pool runner (up to 64 workers)
    progress.py    progress events
    report.py      the Cell / Method / Protocol / Score table

Angle convention (Farhi et al. 2014; Zhou et al., PRX 10, 021067 (2020))

    |psi> = e^{-i beta_p H_B} e^{-i gamma_p H_C} ... e^{-i beta_1 H_B} e^{-i gamma_1 H_C} |+>^n
    H_C  = sum_{(i,j)} w_ij (1 - Z_i Z_j) / 2        (the cut value, maximised)
    H_B  = sum_j X_j

On the circuit that is RZZ(-w_ij gamma) per edge and RX(2 beta) per qubit.
Every rule converts its own paper's convention into this one exactly; the
mapping is stated in the rule's docstring and checked in tests/.
"""

__version__ = "0.1.0"

from .anchors import AnchorSpec, anchors_for
from .engine import QAOAEngine, canonical_angles, repetitions_to_solution
from .instances import MaxCutInstance, GRAPH_TYPES, make_instance, cut_values

__all__ = [
    "__version__",
    "AnchorSpec",
    "anchors_for",
    "QAOAEngine",
    "canonical_angles",
    "repetitions_to_solution",
    "MaxCutInstance",
    "GRAPH_TYPES",
    "make_instance",
    "cut_values",
]
