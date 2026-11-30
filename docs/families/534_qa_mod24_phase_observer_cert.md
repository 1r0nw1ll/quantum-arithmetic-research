# [534] QA mod-24 phase observer certificate

Purpose: register the exact 576-state observer with explicit generator clocks and finite phase transport.

## Schema
`QA_MOD24_PHASE_OBSERVER_CERT.v1`: definitions, generators, unit chart, 50 observation rows, base cycles, exact verification totals. F=ab and E=e*e are fixed.

## Validator checks
The self-test accepts the positive certificate and rejects every one of 14 malformed fixtures. It checks all state charts and generator transitions, 240-step paths under T and T2, unit actions, and finite transport composition. Gate 0 uses the dedicated inline mapping protocol.

## Fixtures
Positive: `certificates/mod24_phase_observer.json`. Negative: all 14 files listed by `negative_fixtures/expected_rejections.json`, including wrong clocks, missing E, insufficient phase capacity, bad permutations, frozen phase, and unsupported measurement claims.

## Relationships
Extends the standalone mod-9 observer to mod-24. This family supplies no Lean dependency to cert [31] and does not modify its unavailable-toolchain policy. Python replay is PASS_EXACT; Lean proof status is recorded independently. The Lean core proofs do not formalize the full Python checker.

## Scope
Local targeted registry and documentation-gate replay. Full legacy repository CI and remote publication are not asserted.

## Lean core replay
The accompanying `formal/PhaseObserver24.lean` checks the exported production codec and transition tables against independently defined finite tuple dynamics. Sixteen theorems include quadratic closure, both generator clocks, half/full periods, distinct conjugation, phase masks, and reconstruction for every integer rollout length by induction. Finite table proofs use `native_decide` with the explicitly audited `Lean.ofReduceBool` dependency; arithmetic closure/clock checks use kernel `decide`. No `sorry` is accepted. This formalizes the finite core, not the Python checker.

Run `python formal/replay.py --lean /path/to/lean`. Missing or mismatched Lean produces NOT_RUN or FAIL, never PASS. The pinned version is Lean 4.19.0.
