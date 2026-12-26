# Changelog

## 0.2.0

- Fixed: the sign in triple Massey products, the mapping cone differential,
  quasi-isomorphism (a zero map no longer passes), Ext dimensions, free algebra
  dimensions, Leibniz with an absent differential, homotopy checks that skipped
  degrees, cohomology representatives that were coboundaries.
- A-infinity relations are now computed; they used to return true.
- The Čech complex has its differential.
- Input that cannot be decided gives `None` or `false` instead of a panic or a pass.
- Removed: `MinimalModel` (it did not build minimal models),
  `QuasiIsomorphism::inverse` and `induced_cohomology_map` (not implemented).
- Many functions now return `Option`.
