//! Cohomology: H(d) = ker(d)/im(d) as a graded algebra.

use crate::chain_complex::{rank_of, ChainComplex, LinearMap};
use crate::dga::DGA;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Computed cohomology of a DGA or chain complex.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cohomology {
    /// Betti numbers: degree → dimension of Hᵏ.
    pub betti: HashMap<i32, usize>,
    /// Representative cocycles: for each degree k, a list of basis vectors for ker(dₖ).
    /// Each vector is a Vec<f64> of length dim(Vᵏ).
    pub representatives: HashMap<i32, Vec<Vec<f64>>>,
    /// The underlying graded vector space dimensions.
    pub graded_dims: HashMap<i32, usize>,
}

impl Cohomology {
    /// `None` if this is not a chain complex; see
    /// [`ChainComplex::betti_numbers`].
    pub fn from_chain_complex(cc: &ChainComplex) -> Option<Self> {
        let betti = cc.betti_numbers()?;
        let mut representatives = HashMap::new();
        for &k in &cc.degrees() {
            let dim = cc.dim(k);
            let kernel = match cc.differentials.get(&k) {
                Some(d) => find_kernel_basis(d, dim),
                None => LinearMap::identity(dim).entries,
            };
            // Keep cocycles that are independent modulo coboundaries.
            let mut span = k
                .checked_sub(1)
                .and_then(|p| cc.differentials.get(&p))
                .map_or_else(Vec::new, |d| d.transpose().entries);
            let mut rank = rank_of(span.clone());
            let mut classes = Vec::new();
            for z in kernel {
                span.push(z.clone());
                if rank_of(span.clone()) > rank {
                    rank += 1;
                    classes.push(z);
                } else {
                    span.pop();
                }
            }
            representatives.insert(k, classes);
        }

        Some(Cohomology {
            betti,
            representatives,
            graded_dims: cc.dimensions.clone(),
        })
    }

    pub fn from_dga(dga: &DGA) -> Option<Self> {
        Self::from_chain_complex(&dga.as_chain_complex())
    }

    /// Betti number at degree k.
    pub fn betti_number(&self, k: i32) -> usize {
        *self.betti.get(&k).unwrap_or(&0)
    }

    /// Total Betti number.
    pub fn total_betti(&self) -> usize {
        self.betti.values().sum()
    }

    /// Euler characteristic from cohomology: Σ (-1)ᵏ βₖ.
    pub fn euler_characteristic(&self) -> i64 {
        self.betti
            .iter()
            .map(|(&k, &b)| ((-1i64).pow(k as u32)) * b as i64)
            .sum()
    }

    /// Poincaré polynomial: Σ βₖ tᵏ (returned as map k → βₖ).
    pub fn poincare_polynomial(&self) -> &HashMap<i32, usize> {
        &self.betti
    }

    /// Check if cohomology is trivial (all Betti numbers zero).
    pub fn is_trivial(&self) -> bool {
        self.betti.values().all(|&b| b == 0)
    }

    /// Check if this is a Poincaré duality algebra.
    /// For a manifold of dimension n: βₖ = β_{n-k} for all k, and βₙ = 1.
    pub fn check_poincare_duality(&self, dim: i32) -> bool {
        for (&k, &b) in &self.betti {
            let b_complement = self
                .betti
                .get(&(dim.saturating_sub(k)))
                .copied()
                .unwrap_or(0);
            if b != b_complement {
                return false;
            }
        }
        *self.betti.get(&dim).unwrap_or(&0) == 1
    }

    /// Degrees where cohomology is nonzero.
    pub fn nonzero_degrees(&self) -> Vec<i32> {
        let mut ds: Vec<i32> = self
            .betti
            .iter()
            .filter(|(_, &b)| b > 0)
            .map(|(&k, _)| k)
            .collect();
        ds.sort();
        ds
    }

    /// Cohomology ring product (induced product on cohomology).
    /// Given two cohomology classes [a], [b], compute [a] ∪ [b].
    pub fn cup_product(
        &self,
        dga: &DGA,
        deg_a: i32,
        class_a: &[f64],
        deg_b: i32,
        class_b: &[f64],
    ) -> Option<Vec<f64>> {
        dga.multiplication.multiply(deg_a, class_a, deg_b, class_b)
    }
}

/// Find a basis for the kernel of a linear map using row reduction.
pub(crate) fn find_kernel_basis(map: &LinearMap, cols: usize) -> Vec<Vec<f64>> {
    let mut mat = map.entries.clone();
    let tol = mat.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs())) * 1e-10;
    let mut pivots = Vec::new();
    for col in 0..cols {
        let row = pivots.len();
        let best =
            (row..mat.len()).max_by(|&a, &b| mat[a][col].abs().total_cmp(&mat[b][col].abs()));
        let Some(best) = best.filter(|&r| mat[r][col].abs() > tol) else {
            continue;
        };
        mat.swap(row, best);
        let scale = mat[row][col];
        mat[row].iter_mut().for_each(|x| *x /= scale);
        let pivot = mat[row].clone();
        for (r, other) in mat.iter_mut().enumerate() {
            if r != row {
                let factor = other[col];
                other
                    .iter_mut()
                    .zip(&pivot)
                    .for_each(|(x, p)| *x -= factor * p);
            }
        }
        pivots.push(col);
    }
    (0..cols)
        .filter(|c| !pivots.contains(c))
        .map(|free| {
            let mut v = vec![0.0; cols];
            v[free] = 1.0;
            for (row, &p) in pivots.iter().enumerate() {
                v[p] = -mat[row][free];
            }
            v
        })
        .collect()
}

/// Compute the long exact sequence in cohomology for a short exact sequence.
/// 0 → A → B → C → 0 induces ... → Hᵏ(A) → Hᵏ(B) → Hᵏ(C) → Hᵏ⁺¹(A) → ...
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongExactSequence {
    /// Maps: Hᵏ(A) → Hᵏ(B), Hᵏ(B) → Hᵏ(C), Hᵏ(C) → Hᵏ⁺¹(A)
    pub i_star: HashMap<i32, LinearMap>, // inclusion induced
    pub p_star: HashMap<i32, LinearMap>, // projection induced
    pub delta: HashMap<i32, LinearMap>,  // connecting homomorphism
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cohomology_trivial_complex() {
        // 0 → Z → 0 (single Z in degree 0)
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert_eq!(h.betti_number(0), 1);
        assert_eq!(h.total_betti(), 1);
    }

    #[test]
    fn test_cohomology_exact_sequence() {
        // 0 → V⁰ --d₀--> V¹ → 0 with d₀ = identity (dim 1)
        // H⁰ = ker/im = 0, H¹ = ker/im = 0
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let mut diffs = HashMap::new();
        diffs.insert(0, LinearMap::from_rows(vec![vec![1.0]]));
        let cc = ChainComplex::new(dims, diffs);
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert_eq!(h.betti_number(0), 0);
        assert_eq!(h.betti_number(1), 0);
    }

    #[test]
    fn test_cohomology_circle() {
        // De Rham complex of S¹ (simplified):
        // V⁰ (dim 2) --d--> V¹ (dim 2), d = [[0,0],[0,0]]
        // H⁰ = 2, H¹ = 2 (but real S¹ has H⁰=1, H¹=1)
        // Here just testing zero differential
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert_eq!(h.betti_number(0), 1);
        assert_eq!(h.betti_number(1), 1);
    }

    #[test]
    fn test_euler_characteristic() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert_eq!(h.euler_characteristic(), 0); // 1 - 1 = 0
    }

    #[test]
    fn test_poincare_duality() {
        // S²: H⁰ = 1, H¹ = 0, H² = 1 (Poincaré duality in dim 2)
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 0);
        dims.insert(2, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert!(h.check_poincare_duality(2));
    }

    #[test]
    fn test_is_trivial() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let mut diffs = HashMap::new();
        diffs.insert(0, LinearMap::from_rows(vec![vec![1.0]]));
        let cc = ChainComplex::new(dims, diffs);
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert!(h.is_trivial());
    }

    #[test]
    fn test_nonzero_degrees() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 0);
        dims.insert(2, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        assert_eq!(h.nonzero_degrees(), vec![0, 2]);
    }

    #[test]
    fn test_cohomology_from_dga() {
        use crate::dga::*;
        use crate::graded::GradedVectorSpace;

        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let gvs = GradedVectorSpace::new(dims);

        let mut tables = HashMap::new();
        tables.insert((0, 0), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((0, 1), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((1, 0), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((1, 1), LinearMap::from_rows(vec![vec![0.0]]));

        let dga = DGA::new(gvs, HashMap::new(), MultiplicationTable::new(tables));
        let h = Cohomology::from_dga(&dga).unwrap();
        assert_eq!(h.betti_number(0), 1);
        assert_eq!(h.betti_number(1), 1);
    }

    #[test]
    fn test_poincare_polynomial() {
        let mut dims = HashMap::new();
        dims.insert(0, 2);
        dims.insert(1, 3);
        dims.insert(2, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let h = Cohomology::from_chain_complex(&cc).unwrap();
        let pp = h.poincare_polynomial();
        assert_eq!(pp[&0], 2);
        assert_eq!(pp[&1], 3);
        assert_eq!(pp[&2], 1);
    }

    #[test]
    fn test_kernel_basis_all_zero() {
        let m = LinearMap::zero(2, 2);
        let basis = find_kernel_basis(&m, 2);
        assert_eq!(basis.len(), 2);
    }

    #[test]
    fn test_kernel_basis_rank_1() {
        let m = LinearMap::from_rows(vec![vec![1.0, 0.0]]);
        let basis = find_kernel_basis(&m, 2);
        assert_eq!(basis.len(), 1);
        assert!((basis[0][0]).abs() < 1e-10);
        assert!((basis[0][1] - 1.0).abs() < 1e-10);
    }
}
