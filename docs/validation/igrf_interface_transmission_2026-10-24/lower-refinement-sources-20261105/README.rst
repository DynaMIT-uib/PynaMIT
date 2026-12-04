Sources for the completed lower-space controls
==============================================

These are immutable source snapshots, not active numerical modules.
Do not reformat them. Each file matches the SHA256 recorded by
``regional-upper24-m20-closed-mapping-spectrum-20261105.json``; the
first two also match the completed lower-longitude control report.

The active Fourier extension reuses one canonical row-selection
function, instead of duplicating its gauge/index handling. The mapping
spectrum now checks the potential cutoff as well as the current cutoff
when validating its coarse observation rule. Those changes do not
alter the completed experiments, whose actual sources are retained here.

* ``potential_refinement.py``:
  ``c72edc2fa6271336da251858ecfe04f0e4bf0f865d505898c0e5ecc22269d927``.
* ``potential_space_check.py``:
  ``08ac80aa032decbf2acf1a6c508d15d4eefba8faeac132dcf388ae9aa85a3fc4``.
* ``steady_mapping_spectrum.py``:
  ``2812f28426b1e1ebfaea361c8227ae0d00043ec66e0dc0bfac6901aa2ec16338``.

The full continuation uses the current parent-directory sources and
its own ``.parts/inputs.json`` manifest. No snapshot replaces the
source code of a running process or relaxes its provenance checks.
