# lau-dg-algebra

**Small finite-dimensional graded algebras as matrices: cohomology by matrix rank, with axiom checks. No minimal models, and only a little of what the advanced names suggest.**

A differential graded algebra here is a table of dimensions, one matrix per differential and one per product. Everything is linear algebra over floating point numbers.

## What This Does

| Module | What it computes |
|---|---|
| `graded` | Dimensions of graded vector spaces: sums, tensor products, shifts |
| `chain_complex` | Betti numbers, chain maps, mapping cones, quasi-isomorphism by an acyclic cone |
| `dga` | `d^2 = 0`, Leibniz, associativity, graded commutativity, a basis-vector unit |
| `cohomology` | Betti numbers and one cocycle per class |
| `massey` | Triple Massey products with their indeterminacy |
| `a_infinity` | The Stasheff relations on basis vectors; restriction of `m1`, `m2` (not full homotopy transfer) |
| `quasi_iso` | Algebra maps that are isomorphisms on cohomology; homotopy check |
| `derived` | Over a field: Ext dimensions and isomorphism from Betti numbers |
| `minimal_model` | Dimensions of free graded-commutative algebras |
| `applications` | Constant forms on a torus; the Čech complex of a cover whose intersections are all non-empty |

Answers that cannot be decided are `None`: input that is not a chain complex, a relation too large to check, or whether two algebras with equal Betti numbers are quasi-isomorphic. An absent differential or product table means zero.

## Install

```bash
cargo add lau-dg-algebra
```

## Quick Start

```rust
use lau_dg_algebra::*;
use std::collections::HashMap;

// Exterior algebra on one generator x of degree 1
let gvs = GradedVectorSpace::new(HashMap::from([(0, 1), (1, 1)]));
let one = LinearMap::from_rows(vec![vec![1.0]]);
let tables = HashMap::from([((0, 0), one.clone()), ((0, 1), one.clone()), ((1, 0), one)]);
let dga = DGA::new(gvs, HashMap::new(), MultiplicationTable::new(tables));

assert!(dga.check_d_squared_zero(1e-10));
assert!(dga.check_associativity(0, 0, 0, 1e-10));
assert!(dga.check_unit(1e-10));

let h = Cohomology::from_dga(&dga).unwrap();
assert_eq!(h.betti_number(0), 1);
assert_eq!(h.betti_number(1), 1);
```

## Tests

`cargo test`. Ranks, Ext dimensions, quasi-isomorphisms and free algebra dimensions are compared with brute force on small random inputs.

## Version history

See CHANGELOG.md and crates.io.

## Installation

```toml
[dependencies]
lau-dg-algebra = "0.2"
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/lau-dg-algebra
- crates.io: https://crates.io/crates/lau-dg-algebra
- Sibling crate: [lau-hodge-theory](https://crates.io/crates/lau-hodge-theory)
- Sibling crate: [lau-algebraic-geometry](https://crates.io/crates/lau-algebraic-geometry)
- Sibling crate: [lau-category-theory](https://crates.io/crates/lau-category-theory)
- Sibling crate: [lau-game-theory-agents](https://crates.io/crates/lau-game-theory-agents)

## License

MIT
