DeltaCode
=========

DeltaCode is an empirical study of information retention, predictive utility,
and representational limits in static program edits.  This repository contains
the executable analysis code, pinned configuration, checksums, licenses, test
suite, and machine-readable experiment records.  The manuscript and the
top-level ``paper/`` directory are intentionally not distributed here.

Reproducibility
---------------

The repository is designed for two complementary workflows:

* **Audit the published results.**  Download the release assets, verify their
  SHA-256 manifest, unpack the native result files, and run the result checker.
  Native JSON, CSV, Parquet, JSONL, and NPZ files are authoritative; the Excel
  workbooks are convenient tabular exports of those same records.
* **Re-run the analysis.**  Create the pinned Python environment from
  ``requirements-lock.txt`` (or ``environment.yml``), acquire the explicitly
  pinned external datasets, and run the scripts in ``scripts/`` and
  ``final_revision/`` using the supplied configurations.

Release assets are split into files below GitHub's per-asset size limit.  The
release manifest records the archive member paths, original file hashes, and
the exact command needed to restore them.  Large embedding and sparse matrices
are preserved in their native NPZ representation; Excel contains an array
catalog for these matrices rather than lossy spreadsheet conversion.  Long
program text is chunked in the corresponding workbook's ``LongCells`` sheet.

The release also contains source-data acquisition instructions and the license
texts that apply to redistributed inputs.  Please read those notices before
redistributing any dataset.  Results derived from external data are not
substitutes for the original dataset licenses.

Repository layout
-----------------

``src/`` and ``tests/`` contain the core implementation and regression tests.
``scripts/`` contains acquisition, verification, and export utilities.
``configs/`` and ``final_revision/`` contain frozen experiment definitions and
analysis drivers.  ``reports/`` contains environment and model registries.
``reproducibility/`` contains inventories, checksums, and release metadata.
No manuscript source, PDF, paper folder, or internal work-log is included.

Testing
-------

After installing ``requirements-lock.txt``:

.. code-block:: console

   PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q

The continuous-integration workflow runs the same test command on every push.
Use the release verification command documented with the release assets to
check native result hashes and Excel coverage before analysing a result.

Citation
--------

See ``CITATION.cff`` for the project citation and ``LICENSE`` for the software
license.  Dataset and benchmark licenses are listed under ``licenses/`` and in
the release manifest.
