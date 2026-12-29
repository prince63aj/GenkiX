"""Keep mixed-cohort integration tests out of ordinary discovery runs."""
import os
import unittest


# Set only for a separately authorized run. Missing inputs must then fail.
requires_cohort = unittest.skipUnless(
    os.environ.get("GENKIX_APPROVED_COHORT_TESTS") == "1",
    "Requires separate approval for mixed-cohort inputs",
)
