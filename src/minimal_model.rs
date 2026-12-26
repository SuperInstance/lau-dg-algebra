//! Free graded-commutative algebras. No minimal models are computed.

/// A free graded commutative algebra on generators.
/// Generators are specified by their degrees.
use crate::graded::GradedVectorSpace;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeGradedAlgebra {
    /// Generator degrees.
    pub generator_degrees: Vec<i32>,
    /// Whether each generator is even (commutative) or odd (anti-commutative).
    pub generator_parity: Vec<bool>, // true = odd (exterior), false = even (polynomial)
}

impl FreeGradedAlgebra {
    pub fn new(generator_degrees: Vec<i32>, generator_parity: Vec<bool>) -> Self {
        Self {
            generator_degrees,
            generator_parity,
        }
    }

    /// Exterior algebra on n generators of given degree.
    pub fn exterior(degrees: Vec<i32>) -> Self {
        let parity = vec![true; degrees.len()];
        Self::new(degrees, parity)
    }

    /// Polynomial algebra on generators of given degrees.
    pub fn polynomial(degrees: Vec<i32>) -> Self {
        let parity = vec![false; degrees.len()];
        Self::new(degrees, parity)
    }

    /// Dimension of each degree up to `max_degree`: odd generators square to
    /// zero, the others may repeat. `None` if a generator has degree below 1
    /// (some degree would be infinite or negative), the two lists differ in
    /// length, there are over 1000 generators, `max_degree` is over 10000, or
    /// a dimension does not fit a `usize`.
    pub fn dimensions(&self, max_degree: i32) -> Option<HashMap<i32, usize>> {
        let generators = &self.generator_degrees;
        if generators.len() != self.generator_parity.len()
            || generators.len() > 1000
            || generators.iter().any(|&d| d < 1)
            || max_degree > 10_000
        {
            return None;
        }
        let Ok(max) = usize::try_from(max_degree) else {
            return Some(HashMap::new());
        };
        let mut count = vec![0usize; max + 1];
        count[0] = 1;
        for (&degree, &odd) in generators.iter().zip(&self.generator_parity) {
            let d = degree as usize;
            if odd {
                for n in (d..=max).rev() {
                    count[n] = count[n].checked_add(count[n - d])?;
                }
            } else {
                for n in d..=max {
                    count[n] = count[n].checked_add(count[n - d])?;
                }
            }
        }
        Some(
            count
                .into_iter()
                .enumerate()
                .filter(|&(_, c)| c > 0)
                .map(|(n, c)| (n as i32, c))
                .collect(),
        )
    }

    pub fn graded_vector_space(&self, max_degree: i32) -> Option<GradedVectorSpace> {
        self.dimensions(max_degree).map(GradedVectorSpace::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_free_exterior_dimensions() {
        let ext = FreeGradedAlgebra::exterior(vec![1, 1]);
        let dims = ext.dimensions(10).unwrap();
        assert_eq!(dims[&0], 1); // empty monomial
        assert_eq!(dims[&1], 2); // x, y
        assert_eq!(dims[&2], 1); // x∧y
    }

    #[test]
    fn test_free_exterior_single() {
        let ext = FreeGradedAlgebra::exterior(vec![1]);
        let dims = ext.dimensions(10).unwrap();
        assert_eq!(dims[&0], 1);
        assert_eq!(dims[&1], 1);
    }

    #[test]
    fn test_free_exterior_three() {
        let ext = FreeGradedAlgebra::exterior(vec![1, 1, 1]);
        let dims = ext.dimensions(10).unwrap();
        assert_eq!(dims[&0], 1);
        assert_eq!(dims[&1], 3);
        assert_eq!(dims[&2], 3);
        assert_eq!(dims[&3], 1);
    }

    #[test]
    fn test_free_polynomial_dimensions() {
        let poly = FreeGradedAlgebra::polynomial(vec![2]);
        let dims = poly.dimensions(10).unwrap();
        // With even generators, monomials can repeat (simplified as subsets here)
        assert_eq!(dims[&0], 1); // 1
        assert_eq!(dims.get(&2).copied().unwrap_or(0), 1); // x
    }

    #[test]
    fn test_graded_vector_space_from_free() {
        let ext = FreeGradedAlgebra::exterior(vec![1]);
        let gvs = ext.graded_vector_space(10).unwrap();
        assert_eq!(gvs.dim(0), 1);
        assert_eq!(gvs.dim(1), 1);
    }
}
