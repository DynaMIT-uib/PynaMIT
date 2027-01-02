"""Native inductive-gap experiments (step 6) on the production modules.

The standalone reference in ``experiments/gap`` stays independent; these
scripts repeat its principal comparisons with ``pynamit.simulation.
electrodynamics.gap_*`` and adequate quadrature.

PynaMIT and kompe are not installed packages here. Run the scripts from
the repository root with the paths that ``pytest.ini`` gives the tests::

    export PYTHONPATH=src:../kompe/src
    python -m experiments.gap_native.<name>
"""
