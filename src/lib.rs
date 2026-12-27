//! # lau-dg-algebra
//!
//! Small finite-dimensional graded algebras as matrices: cohomology by matrix
//! rank, with axiom checks. No minimal models, and only a little of what the
//! advanced names suggest. See the README.
//!
//! # Example
//!
//! ```
//! //! Basic example for `lau-dg-algebra`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use lau_dg_algebra::*;
//! use std::collections::HashMap;
//!
//! fn main() {
//!     // Exterior algebra on one generator x of degree 1
//!     let gvs = GradedVectorSpace::new(HashMap::from([(0, 1), (1, 1)]));
//!     let one = LinearMap::from_rows(vec![vec![1.0]]);
//!     let tables = HashMap::from([((0, 0), one.clone()), ((0, 1), one.clone()), ((1, 0), one)]);
//!     let dga = DGA::new(gvs, HashMap::new(), MultiplicationTable::new(tables));
//!
//!     assert!(dga.check_d_squared_zero(1e-10));
//!     assert!(dga.check_associativity(0, 0, 0, 1e-10));
//!     assert!(dga.check_unit(1e-10));
//!
//!     let h = Cohomology::from_dga(&dga).unwrap();
//!     assert_eq!(h.betti_number(0), 1);
//!     assert_eq!(h.betti_number(1), 1);
//!     println!("lau-dg-algebra basic example ok");
//! }
//! ```
//!

#![allow(clippy::needless_range_loop)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// JSON object keys must be strings, so tables keyed by degrees are saved as
/// lists of pairs.
mod pairs {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::{BTreeMap, HashMap};
    use std::hash::Hash;

    pub fn serialize<K: Ord + Serialize, V: Serialize, S: Serializer>(
        map: &HashMap<K, V>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        map.iter()
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .collect::<Vec<_>>()
            .serialize(s)
    }

    pub fn deserialize<'de, K, V, D>(d: D) -> Result<HashMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        let list = Vec::<(K, V)>::deserialize(d)?;
        let count = list.len();
        let map: HashMap<K, V> = list.into_iter().collect();
        if map.len() != count {
            return Err(serde::de::Error::custom("a key is listed twice"));
        }
        Ok(map)
    }
}

pub mod a_infinity;
pub mod applications;
pub mod chain_complex;
pub mod cohomology;
pub mod derived;
pub mod dga;
pub mod graded;
pub mod massey;
pub mod minimal_model;
pub mod quasi_iso;

pub use a_infinity::*;
pub use applications::*;
pub use chain_complex::*;
pub use cohomology::*;
pub use derived::*;
pub use dga::*;
pub use graded::*;
pub use massey::*;
pub use minimal_model::*;
pub use quasi_iso::*;
