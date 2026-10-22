"""
siqaoa_qoblib -- the siQAOA benchmark on QOBLIB: MIP -> QUBO/HUBO -> QAOA.

Every QOBLIB model file is a MIP.  pylotus5 (codebase_v5) maps it to a QUBO;
for models whose integer variables are each defined by one equality (LABS) the
variables are substituted out instead, which leaves the native higher-order
cost on the binaries.  Instances small enough for an exact 2^n statevector are
then run through both protocols of ``run_study.py`` -- the COBYLA INTERP ladder
and the Sampling track with its 16 one-shot rules and the adaptive ``siQAOA``
sampler -- with exact ground truth from enumeration.

    paths.py        where siqaoa, pylotus5 (codebase_v5) and QOBLIB-main live
    polynomial.py   pseudo-Boolean polynomials, bit and spin (Walsh) basis
    hubo.py         substitution of defined variables: MIP -> polynomial cost
    mapping.py      one LP file -> energies, feasibility, ground truth, checks
    bkv.py          QOBLIB's best-known values, for the independent check
    problem.py      the engine-facing instance, exact symmetry folds, MIP metrics
    catalog.py      which files fit, and the coverage table for the rest
    calibration.py  the calibration phase, leave-one-out within a class
    study.py        configuration, tasks, metadata
    runner.py       the resumable process pool
    report.py       siqaoa's tables plus the MIP-level ones

The driver is ``run_qoblib.py`` next to ``run_study.py``.
"""
__version__ = "0.1.0"
