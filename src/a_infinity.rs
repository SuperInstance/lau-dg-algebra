//! A∞-algebras: generalization of DGAs where associativity holds "up to homotopy".
//!
//! An A∞-algebra has operations mₙ: V^⊗ⁿ → V for n ≥ 1 satisfying:
//! Σ (-1)^{r+st} m_{u+1+t}(1^⊗r ⊗ m_s ⊗ 1^⊗t) = 0
//! for each n, where u + s + t = n + 1, r = s·(t-1) + (s-1).

use crate::chain_complex::LinearMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// An A∞-algebra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AInfinityAlgebra {
    /// The graded vector space dimensions.
    pub dimensions: HashMap<i32, usize>,
    /// Operations mₙ for n ≥ 1.
    /// Each operation mₙ maps from n inputs to one output.
    /// Stored as a list indexed by arity n-1 (so index 0 = m₁, index 1 = m₂, etc.)
    /// For mₙ, we store maps from (degree₁, ..., degreeₙ) → degree_sum.
    pub operations: Vec<AInfinityOperation>,
}

/// A single A∞ operation mₙ.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AInfinityOperation {
    /// Arity n (so this is mₙ).
    pub arity: usize,
    /// Maps indexed by the input degree tuple.
    /// key = (input degrees as sorted vec) → (output degree, matrix)
    #[serde(with = "crate::pairs")]
    pub maps: HashMap<Vec<i32>, (i32, LinearMap)>,
}

impl AInfinityOperation {
    pub fn new(arity: usize) -> Self {
        Self {
            arity,
            maps: HashMap::new(),
        }
    }

    /// Apply this operation to inputs.
    pub fn apply(&self, input_degrees: &[i32], inputs: &[Vec<f64>]) -> Option<Vec<f64>> {
        let key = input_degrees.to_vec();
        let (_, map) = self.maps.get(&key)?;
        // Tensor the inputs
        let mut tensor = inputs.first()?.clone();
        for input in &inputs[1..] {
            if tensor.len().checked_mul(input.len())? != map.domain_dim && inputs.len() == 2 {
                return None;
            }
            let mut new_tensor = vec![0.0; tensor.len() * input.len()];
            for i in 0..tensor.len() {
                for j in 0..input.len() {
                    new_tensor[i * input.len() + j] = tensor[i] * input[j];
                }
            }
            tensor = new_tensor;
        }
        map.apply(&tensor)
    }
}

impl AInfinityAlgebra {
    pub fn new(dimensions: HashMap<i32, usize>, operations: Vec<AInfinityOperation>) -> Self {
        Self {
            dimensions,
            operations,
        }
    }

    /// Get operation mₙ (1-indexed).
    pub fn m(&self, n: usize) -> Option<&AInfinityOperation> {
        self.operations.get(n.checked_sub(1)?)
    }

    /// The Stasheff relation on `n` inputs,
    /// `sum (-1)^(r+st) m_(r+1+t)(1^r, m_s, 1^t) = 0`, on every tuple of basis
    /// vectors. `m_n` has degree `2 - n`; absent operations and entries are
    /// zero. `None` if it cannot be checked here: `n` is 0 or above 6, there
    /// are too many tuples, or a map has the wrong degree or shape.
    pub fn check_relation(&self, n: usize, tol: f64) -> Option<bool> {
        let basis: Vec<(i32, usize)> = {
            let mut degrees: Vec<i32> = self.dimensions.keys().copied().collect();
            degrees.sort_unstable();
            let total = degrees
                .iter()
                .try_fold(0usize, |s, k| s.checked_add(self.dimensions[k]))?;
            if total > 256 {
                return None;
            }
            degrees
                .into_iter()
                .flat_map(|k| (0..self.dimensions[&k]).map(move |i| (k, i)))
                .collect()
        };
        if n == 0 || n > 6 {
            return None;
        }
        let count = basis
            .len()
            .checked_pow(n as u32)
            .filter(|&c| c <= 100_000)?;
        for mut code in 0..count {
            let mut inputs = Vec::with_capacity(n);
            for _ in 0..n {
                inputs.push(basis[code % basis.len()]);
                code /= basis.len();
            }
            let mut sum: Vec<f64> = Vec::new();
            for s in 1..=n {
                for r in 0..=n - s {
                    let t = n - s - r;
                    let (degree, inner) = self.on_basis(&inputs[r..r + s])?;
                    let passed: i64 = inputs[..r].iter().map(|x| i64::from(x.0)).sum();
                    let odd = (r + s * t) as i64 + s as i64 * passed;
                    let sign = if odd % 2 == 0 { 1.0 } else { -1.0 };
                    for (i, &coeff) in inner.iter().enumerate() {
                        if coeff == 0.0 {
                            continue;
                        }
                        let mut outer = inputs[..r].to_vec();
                        outer.push((degree, i));
                        outer.extend_from_slice(&inputs[r + s..]);
                        let (_, value) = self.on_basis(&outer)?;
                        sum.resize(sum.len().max(value.len()), 0.0);
                        for (total, v) in sum.iter_mut().zip(&value) {
                            *total += sign * coeff * v;
                        }
                    }
                }
            }
            if sum.iter().any(|x| x.is_nan() || x.abs() > tol) {
                return Some(false);
            }
        }
        Some(true)
    }

    /// `m_k` on basis vectors: the output degree and coordinates.
    fn on_basis(&self, inputs: &[(i32, usize)]) -> Option<(i32, Vec<f64>)> {
        let arity = i32::try_from(inputs.len()).ok()?;
        let degrees: Vec<i32> = inputs.iter().map(|x| x.0).collect();
        let degree = degrees
            .iter()
            .try_fold(2i32.checked_sub(arity)?, |s, &k| s.checked_add(k))?;
        let dim = self.dimensions.get(&degree).copied().unwrap_or(0);
        let Some((out, map)) = self.m(inputs.len()).and_then(|op| op.maps.get(&degrees)) else {
            return Some((degree, vec![0.0; dim]));
        };
        let (mut column, mut width) = (0usize, 1usize);
        for &(k, i) in inputs {
            let d = self.dimensions.get(&k).copied()?;
            column = column.checked_mul(d)?.checked_add(i)?;
            width = width.checked_mul(d)?;
        }
        let rows = map.codomain_dim == dim || (dim == 0 && map.is_zero(f64::MIN_POSITIVE));
        let fits = *out == degree && map.well_formed() && map.domain_dim == width && rows;
        fits.then(|| {
            (
                degree,
                map.entries
                    .iter()
                    .take(dim)
                    .map(|row| row[column])
                    .collect(),
            )
        })
    }

    /// Convert a DGA to an A∞-algebra (where m₁ = d, m₂ = multiplication, mₙ = 0 for n ≥ 3).
    pub fn from_dga(
        dimensions: HashMap<i32, usize>,
        differential: &HashMap<i32, LinearMap>,
        multiplication_deg_pairs: &[(i32, i32, i32, LinearMap)],
    ) -> Self {
        // m₁ = differential
        let mut m1 = AInfinityOperation::new(1);
        for (&k, d_k) in differential {
            m1.maps.insert(vec![k], (k + 1, d_k.clone()));
        }

        // m₂ = multiplication
        let mut m2 = AInfinityOperation::new(2);
        for (deg_a, deg_b, deg_out, map) in multiplication_deg_pairs {
            m2.maps
                .insert(vec![*deg_a, *deg_b], (*deg_out, map.clone()));
        }

        Self::new(dimensions, vec![m1, m2])
    }

    /// No non-zero operation of arity 3 or more.
    pub fn is_strict_dga(&self) -> bool {
        self.operations
            .iter()
            .skip(2)
            .all(|op| op.maps.values().all(|(_, m)| m.is_zero(1e-10)))
    }

    /// The minimal model: if m₁ = 0, this is a minimal A∞-algebra.
    pub fn is_minimal(&self) -> bool {
        match self.m(1) {
            Some(m1) => m1.maps.values().all(|(_, map)| map.is_zero(1e-10)),
            None => true,
        }
    }

    /// Restricts `m1` and `m2` along `inclusion` and `projection`. This is not
    /// the full homotopy transfer: `homotopy` is not used and no higher
    /// operations are produced.
    /// Transfer A∞ structure from one algebra to another via homotopy equivalence.
    /// This is the Homological Perturbation Lemma (simplified).
    pub fn transfer(
        &self,
        projection: &HashMap<i32, LinearMap>,
        inclusion: &HashMap<i32, LinearMap>,
        _homotopy: &HashMap<i32, LinearMap>,
        target_dims: &HashMap<i32, usize>,
    ) -> Self {
        // The transferred structure has:
        // m₁' = p ∘ m₁ ∘ i
        // m₂' = p ∘ m₂ ∘ (i ⊗ i)
        // m₃' = p ∘ m₃ ∘ (i ⊗ i ⊗ i) + higher corrections with homotopy
        // ... (tree sum formula)

        let mut new_ops = Vec::new();

        // m₁' = p ∘ d ∘ i (or 0 if d = 0)
        let mut m1_new = AInfinityOperation::new(1);
        for &k in target_dims.keys() {
            if let (Some(i_k), Some(p_k)) = (inclusion.get(&k), projection.get(&(k + 1))) {
                if let Some(m1) = self.m(1) {
                    if let Some((_, d_k)) = m1.maps.get(&vec![k]) {
                        if let Some(m) = d_k.compose(i_k).and_then(|x| p_k.compose(&x)) {
                            m1_new.maps.insert(vec![k], (k + 1, m));
                        }
                    }
                }
            }
        }
        new_ops.push(m1_new);

        // m₂' = p ∘ m₂ ∘ (i ⊗ i) (simplified, no homotopy correction)
        if let Some(m2) = self.m(2) {
            let mut m2_new = AInfinityOperation::new(2);
            for &k1 in target_dims.keys() {
                for &k2 in target_dims.keys() {
                    if let Some((deg_out, mult)) = m2.maps.get(&vec![k1, k2]) {
                        if let (Some(i1), Some(i2), Some(p_out)) = (
                            inclusion.get(&k1),
                            inclusion.get(&k2),
                            projection.get(deg_out),
                        ) {
                            // i ⊗ i
                            let i1_rows = i1.codomain_dim;
                            let i2_rows = i2.codomain_dim;
                            let i1_cols = i1.domain_dim;
                            let i2_cols = i2.domain_dim;
                            let mut i_tensor =
                                LinearMap::zero(i1_cols * i2_cols, i1_rows * i2_rows);
                            for r1 in 0..i1_rows {
                                for r2 in 0..i2_rows {
                                    for c1 in 0..i1_cols {
                                        for c2 in 0..i2_cols {
                                            i_tensor.entries[r1 * i2_rows + r2]
                                                [c1 * i2_cols + c2] =
                                                i1.entries[r1][c1] * i2.entries[r2][c2];
                                        }
                                    }
                                }
                            }
                            if let Some(m) = mult.compose(&i_tensor).and_then(|x| p_out.compose(&x))
                            {
                                m2_new.maps.insert(vec![k1, k2], (*deg_out, m));
                            }
                        }
                    }
                }
            }
            new_ops.push(m2_new);
        }

        Self::new(target_dims.clone(), new_ops)
    }
}

/// An A∞-morphism between two A∞-algebras.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AInfinityMorphism {
    /// Component maps fₙ: A^⊗ⁿ → B for n ≥ 1.
    pub components: Vec<AInfinityOperation>,
}

impl AInfinityMorphism {
    pub fn new(components: Vec<AInfinityOperation>) -> Self {
        Self { components }
    }

    /// Strict morphism (only f₁ nonzero).
    pub fn strict(maps: HashMap<Vec<i32>, (i32, LinearMap)>) -> Self {
        let mut op = AInfinityOperation::new(1);
        op.maps = maps;
        Self {
            components: vec![op],
        }
    }

    /// Not supported: the morphism relations are not implemented, so the answer
    /// is always `None`.
    pub fn check_relations(
        &self,
        _source: &AInfinityAlgebra,
        _target: &AInfinityAlgebra,
        _tol: f64,
    ) -> Option<bool> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_simple_a_inf() -> AInfinityAlgebra {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);

        let mut m1 = AInfinityOperation::new(1);
        // d = 0
        m1.maps.insert(vec![0], (1, LinearMap::zero(1, 1)));
        m1.maps.insert(vec![1], (2, LinearMap::zero(1, 0)));

        let mut m2 = AInfinityOperation::new(2);
        // 1·1 = 1
        m2.maps
            .insert(vec![0, 0], (0, LinearMap::from_rows(vec![vec![1.0]])));
        // 1·x = x
        m2.maps
            .insert(vec![0, 1], (1, LinearMap::from_rows(vec![vec![1.0]])));
        // x·1 = x
        m2.maps
            .insert(vec![1, 0], (1, LinearMap::from_rows(vec![vec![1.0]])));
        // x·x = 0
        m2.maps.insert(vec![1, 1], (2, LinearMap::zero(1, 1)));

        AInfinityAlgebra::new(dims, vec![m1, m2])
    }

    #[test]
    fn test_a_inf_creation() {
        let ainf = make_simple_a_inf();
        assert_eq!(ainf.dimensions[&0], 1);
        assert_eq!(ainf.dimensions[&1], 1);
    }

    #[test]
    fn test_a_inf_m1_squared_zero() {
        let ainf = make_simple_a_inf();
        assert!(ainf.check_relation(1, 1e-10) == Some(true));
    }

    #[test]
    fn test_a_inf_is_strict_dga() {
        let ainf = make_simple_a_inf();
        assert!(ainf.is_strict_dga());
    }

    #[test]
    fn test_a_inf_is_minimal() {
        let ainf = make_simple_a_inf();
        assert!(ainf.is_minimal());
    }

    #[test]
    fn test_a_inf_check_relations() {
        let ainf = make_simple_a_inf();
        assert_eq!(ainf.check_relation(1, 1e-10), Some(true));
        assert_eq!(ainf.check_relation(2, 1e-10), Some(true));
        assert_eq!(ainf.check_relation(3, 1e-10), Some(true));
    }

    #[test]
    fn test_a_inf_operation_apply() {
        let ainf = make_simple_a_inf();
        let result = ainf.m(2).unwrap().apply(&[0, 0], &[vec![1.0], vec![1.0]]);
        assert!(result.is_some());
        assert!((result.unwrap()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_a_inf_operation_apply_xx() {
        let ainf = make_simple_a_inf();
        let result = ainf.m(2).unwrap().apply(&[1, 1], &[vec![1.0], vec![1.0]]);
        assert!(result.is_some());
        // x·x = 0
        assert!(result.unwrap().iter().all(|x| x.abs() < 1e-10));
    }

    #[test]
    fn test_a_inf_from_dga() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);

        let mut diffs = HashMap::new();
        diffs.insert(0, LinearMap::zero(1, 1));

        let mult_pairs = vec![(0, 0, 0, LinearMap::from_rows(vec![vec![1.0]]))];

        let ainf = AInfinityAlgebra::from_dga(dims, &diffs, &mult_pairs);
        assert!(ainf.is_strict_dga());
    }

    #[test]
    fn test_a_inf_transfer() {
        let ainf = make_simple_a_inf();

        let proj: HashMap<i32, LinearMap> = ainf
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        let incl = proj.clone();
        let homotopy = HashMap::new();

        let transferred = ainf.transfer(&proj, &incl, &homotopy, &ainf.dimensions);
        assert_eq!(transferred.dimensions[&0], 1);
    }

    #[test]
    fn test_a_inf_morphism_strict() {
        let mut maps = HashMap::new();
        maps.insert(vec![0], (0, LinearMap::identity(1)));
        let morphism = AInfinityMorphism::strict(maps);
        assert_eq!(morphism.components.len(), 1);
    }

    #[test]
    fn test_a_inf_morphism_relations() {
        let ainf = make_simple_a_inf();
        let mut maps = HashMap::new();
        maps.insert(vec![0], (0, LinearMap::identity(1)));
        let morphism = AInfinityMorphism::strict(maps);
        assert_eq!(morphism.check_relations(&ainf, &ainf, 1e-10), None);
    }

    #[test]
    fn test_non_strict_a_inf() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        dims.insert(2, 1);

        let m1 = AInfinityOperation::new(1);
        let m2 = AInfinityOperation::new(2);
        let mut m3 = AInfinityOperation::new(3);
        // A nonzero m₃ makes it non-strict
        m3.maps
            .insert(vec![0, 0, 0], (1, LinearMap::from_rows(vec![vec![1.0]])));

        let ainf = AInfinityAlgebra::new(dims, vec![m1, m2, m3]);
        assert!(!ainf.is_strict_dga());
    }
}
