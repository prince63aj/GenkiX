# Phase 16 defect register

| ID | Evidence and impact | Disposition |
|---|---|---|
| V16-1 | Nine file errors and one class setup error exposed missing test isolation. | Test isolation fixed. Both runs passed 158 tests with 28 explicit restrictions. Source and split certification remain pending separate approval. [Full accounting](phase16_validation.md#phase-161-discovery-audit). |
| V16-2 | Windows asyncio reported connection reset 10054 after Edge closed. | No service failure reproduced. Normal disconnect and two forced transport losses recovered, including replay and abstention. Original warning remains possible. |
| V16-3 | Process-tree termination denied during initial harness teardown. | Resolved in validation harness. Graceful shutdown verified after guarded stop, sustained run and forced disconnects. |
| V16-4 | Vite warned about the 975.40 kB minified Human chunk. | Performance concern on slower clients. No redesign in this phase. |
| V16-5 | System memory guard stopped the initial desktop soak at 100.2 s. | Smaller viewport passed ten minutes. Full desktop endurance and concurrent load remain unverified. |
| V16-6 | Phase 16.3 cleared all 28 restricted checks from V16-1 but exact feature reconstruction failed. | [Original stop](phase16_3_holdout.md) preserved. [Phase 16.3.2](phase16_3_1_diagnostics.md#phase-1632-correction) resolved the precision mismatch. Closed after full reconstruction and 197 checks passed during the [renewed evaluation](phase16_3_3_holdout.md). |

The renewed evaluation did not meet the statistical acceptance rule.
Abstention is mandatory. The cohort is permanently consumed. The evaluation
command was retired after its exact source was archived with the private audit.

Through Phase 16.1 no material product failure was reproduced. Only tests and
documentation changed. No holdout access or study model retraining.
