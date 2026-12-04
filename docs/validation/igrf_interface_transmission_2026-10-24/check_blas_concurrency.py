"""Reproduce concurrent matrix-product corruption without model code.

Set BLAS/OpenMP threads before importing NumPy in a fresh process.
The reference uses a literal, unoptimized contraction rather than BLAS.
This is a numerical-environment check, not a physical validation test.
"""

import argparse
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np


def verify_worker_environment(workers):
    """Avoid the measured nested native-thread corruption in audits."""
    keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    config = {key: os.environ.get(key) for key in keys}
    if workers > 1 and any(value != "1" for value in config.values()):
        raise ValueError(
            "Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 before launching Python workers."
        )
    return config


def main():
    """Compare immutable products to a literal contraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 1:
        parser.error("Use positive repeats and a fresh evidence path.")
    rng = np.random.default_rng(45)
    # Sizes of the geometry and independent field contractions.
    a = np.asfortranarray(rng.normal(size=(2477, 27)))
    b = rng.normal(size=(27, 392)) + 1j * rng.normal(size=(27, 392))
    c = rng.normal(size=(2048, 195))
    d = rng.normal(size=(195, 2))
    for array in (a, b, c, d):
        array.flags.writeable = False
    reference = np.einsum("ij,jk->ik", a, b, optimize=False)
    scale = np.max(np.abs(reference))
    serial_error = np.max(np.abs(a @ b - reference)) / scale
    start, stop = Event(), Event()

    def complex_products():
        start.wait()
        errors = []
        for _ in range(args.repeats):
            errors.append(float(np.max(np.abs(a @ b - reference)) / scale))
            if errors[-1] > 1e-12:
                break
        stop.set()
        return errors

    def real_products():
        start.wait()
        count = 0
        while not stop.is_set():
            c @ d
            count += 1
        return count

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        complex_job = pool.submit(complex_products)
        real_job = pool.submit(real_products)
        start.set()
        errors, real_count = complex_job.result(), real_job.result()
    result = dict(
        scope=__doc__,
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        thread_environment={
            key: os.environ.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        shapes=[list(array.shape) for array in (a, b, c, d)],
        serial_relative_error=float(serial_error),
        concurrent_relative_errors=errors,
        real_products=real_count,
        passed=bool(serial_error < 1e-12 and max(errors) < 1e-12),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "PASS" if result["passed"] else "FAIL",
        "serial",
        serial_error,
        "concurrent",
        max(errors),
        "complex products",
        len(errors),
        "real products",
        real_count,
        flush=True,
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
