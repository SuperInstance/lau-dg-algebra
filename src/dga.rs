//! Differential Graded Algebra (DGA): graded algebra + differential d with d²=0 and Leibniz rule.

use crate::chain_complex::{ChainComplex, ChainMap, LinearMap};
use crate::graded::{koszul_sign, GradedVectorSpace};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Multiplication table for a graded algebra.
/// For each degree (p, q) → r with p + q = r, stores the structure constants.
/// mult[p][q] = matrix of size (dim Vʳ × (dim Vᵖ * dim Vᵠ))
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiplicationTable {
    /// Map from (degree_p, degree_q) to the multiplication matrix.
    /// Matrix is (dim V^{p+q} × (dim Vᵖ * dim Vᵠ)).
    #[serde(with = "crate::pairs")]
    pub tables: HashMap<(i32, i32), LinearMap>,
}

impl MultiplicationTable {
    pub fn new(tables: HashMap<(i32, i32), LinearMap>) -> Self {
        Self { tables }
    }

    pub fn empty() -> Self {
        Self {
            tables: HashMap::new(),
        }
    }

    /// Multiply two homogeneous vectors.
    pub fn multiply(&self, a_deg: i32, a: &[f64], b_deg: i32, b: &[f64]) -> Option<Vec<f64>> {
        let key = (a_deg, b_deg);
        let table = self.tables.get(&key)?;
        // Form tensor product a ⊗ b
        let mut tensor = vec![0.0; a.len() * b.len()];
        for i in 0..a.len() {
            for j in 0..b.len() {
                tensor[i * b.len() + j] = a[i] * b[j];
            }
        }
        table.apply(&tensor)
    }
}

/// A differential graded algebra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DGA {
    /// Underlying graded vector space.
    pub graded_vs: GradedVectorSpace,
    /// The differential d: Vᵏ → Vᵏ⁺¹.
    pub differential: HashMap<i32, LinearMap>,
    /// The multiplication table.
    pub multiplication: MultiplicationTable,
}

impl DGA {
    pub fn new(
        graded_vs: GradedVectorSpace,
        differential: HashMap<i32, LinearMap>,
        multiplication: MultiplicationTable,
    ) -> Self {
        Self {
            graded_vs,
            differential,
            multiplication,
        }
    }

    /// Every differential and product table has the shape the graded space
    /// asks for, with finite entries. A table that is absent means zero. A table
    /// into a degree of dimension 0 may have any number of rows if all are zero.
    pub fn well_formed(&self) -> bool {
        let dim = |k: Option<i32>| k.map(|k| self.graded_vs.dim(k));
        self.as_chain_complex().well_formed()
            && self.multiplication.tables.iter().all(|(&(p, q), m)| {
                m.well_formed()
                    && self.graded_vs.dim(p).checked_mul(self.graded_vs.dim(q))
                        == Some(m.domain_dim)
                    && dim(p.checked_add(q)).is_some_and(|d| {
                        m.codomain_dim == d || (d == 0 && m.is_zero(f64::MIN_POSITIVE))
                    })
            })
    }

    pub fn check_d_squared_zero(&self, tol: f64) -> bool {
        self.as_chain_complex().check_d_squared_zero(tol)
    }

    /// `d v` for `v` of degree `k`. An absent differential is zero. `None` if
    /// `v` or the differential has the wrong shape.
    pub fn d(&self, k: i32, v: &[f64]) -> Option<Vec<f64>> {
        if v.len() != self.graded_vs.dim(k) {
            return None;
        }
        let dim = self.graded_vs.dim(k.checked_add(1)?);
        match self.differential.get(&k) {
            Some(d) => d.apply(v).filter(|r| r.len() == dim),
            None => Some(vec![0.0; dim]),
        }
    }

    /// `a b`. An absent table is zero. `None` if the shapes do not fit.
    pub fn product(&self, p: i32, a: &[f64], q: i32, b: &[f64]) -> Option<Vec<f64>> {
        if a.len() != self.graded_vs.dim(p) || b.len() != self.graded_vs.dim(q) {
            return None;
        }
        let dim = self.graded_vs.dim(p.checked_add(q)?);
        if let Some(table) = self.multiplication.tables.get(&(p, q)) {
            let into_nothing = dim == 0 && table.is_zero(f64::MIN_POSITIVE);
            self.multiplication
                .multiply(p, a, q, b)
                .filter(|r| r.len() == dim || into_nothing)
                .map(|mut r| {
                    r.truncate(dim);
                    r
                })
        } else {
            Some(vec![0.0; dim])
        }
    }

    /// Whether `test` holds, within `tol`, for every choice of one basis
    /// vector in each degree. A side that cannot be computed fails.
    fn on_basis(
        &self,
        degrees: &[i32],
        tol: f64,
        test: impl Fn(&[Vec<f64>]) -> Option<(Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let dims: Vec<usize> = degrees.iter().map(|&k| self.graded_vs.dim(k)).collect();
        let count = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let Some(count) = count.filter(|&n| n <= 1_000_000) else {
            return false;
        };
        self.well_formed()
            && (0..count).all(|mut code| {
                let vectors: Vec<Vec<f64>> = dims
                    .iter()
                    .map(|&d| {
                        let mut v = vec![0.0; d];
                        v[code % d] = 1.0;
                        code /= d;
                        v
                    })
                    .collect();
                test(&vectors).is_some_and(|(l, r)| {
                    l.len() == r.len() && l.iter().zip(&r).all(|(l, r)| (l - r).abs() <= tol)
                })
            })
    }

    /// `d(ab) = (da) b + (-1)^|a| a (db)` in the given degrees.
    pub fn check_leibniz(&self, deg_a: i32, deg_b: i32, tol: f64) -> bool {
        self.on_basis(&[deg_a, deg_b], tol, |v| {
            let (a, b) = (&v[0], &v[1]);
            let ab = self.product(deg_a, a, deg_b, b)?;
            let left = self.d(deg_a.checked_add(deg_b)?, &ab)?;
            let da_b = self.product(deg_a.checked_add(1)?, &self.d(deg_a, a)?, deg_b, b)?;
            let a_db = self.product(deg_a, a, deg_b.checked_add(1)?, &self.d(deg_b, b)?)?;
            let sign = koszul_sign(deg_a, 1);
            Some((
                left,
                da_b.iter().zip(&a_db).map(|(x, y)| x + sign * y).collect(),
            ))
        })
    }

    pub fn check_associativity(&self, deg_a: i32, deg_b: i32, deg_c: i32, tol: f64) -> bool {
        self.on_basis(&[deg_a, deg_b, deg_c], tol, |v| {
            let ab = self.product(deg_a, &v[0], deg_b, &v[1])?;
            let bc = self.product(deg_b, &v[1], deg_c, &v[2])?;
            Some((
                self.product(deg_a.checked_add(deg_b)?, &ab, deg_c, &v[2])?,
                self.product(deg_a, &v[0], deg_b.checked_add(deg_c)?, &bc)?,
            ))
        })
    }

    /// Extract the underlying chain complex.
    pub fn as_chain_complex(&self) -> ChainComplex {
        ChainComplex::new(self.graded_vs.dimensions.clone(), self.differential.clone())
    }

    pub fn check_graded_commutativity(&self, deg_a: i32, deg_b: i32, tol: f64) -> bool {
        let sign = koszul_sign(deg_a, deg_b);
        self.on_basis(&[deg_a, deg_b], tol, |v| {
            let ab = self.product(deg_a, &v[0], deg_b, &v[1])?;
            let ba = self.product(deg_b, &v[1], deg_a, &v[0])?;
            Some((ab, ba.iter().map(|x| sign * x).collect()))
        })
    }

    /// Whether one of the basis vectors of degree 0 is a two sided unit. A
    /// unit that is a sum of basis vectors is not found.
    pub fn check_unit(&self, tol: f64) -> bool {
        let dim0 = self.graded_vs.dim(0);
        self.well_formed()
            && (0..dim0).any(|i| {
                let mut e = vec![0.0; dim0];
                e[i] = 1.0;
                self.graded_vs.degrees().iter().all(|&k| {
                    self.on_basis(&[k], tol, |v| {
                        Some((self.product(0, &e, k, &v[0])?, v[0].clone()))
                    }) && self.on_basis(&[k], tol, |v| {
                        Some((self.product(k, &v[0], 0, &e)?, v[0].clone()))
                    })
                })
            })
    }
}

/// A morphism of DGAs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DGAMorphism {
    /// Maps fᵏ: Vᵏ → Wᵏ for each degree.
    pub maps: HashMap<i32, LinearMap>,
}

impl DGAMorphism {
    pub fn new(maps: HashMap<i32, LinearMap>) -> Self {
        Self { maps }
    }

    /// `d f = f d` in every degree; absent components are zero.
    pub fn check_chain_map(&self, source: &DGA, target: &DGA, tol: f64) -> bool {
        ChainMap::new(self.maps.clone()).check_chain_map(
            &source.as_chain_complex(),
            &target.as_chain_complex(),
            tol,
        )
    }

    /// `f(ab) = f(a) f(b)` in the given degrees; absent components are zero.
    pub fn check_algebra_map(
        &self,
        source: &DGA,
        target: &DGA,
        deg_a: i32,
        deg_b: i32,
        tol: f64,
    ) -> bool {
        let f = |k: i32, v: &[f64]| match self.maps.get(&k) {
            Some(m) => m.apply(v).filter(|r| r.len() == target.graded_vs.dim(k)),
            None => Some(vec![0.0; target.graded_vs.dim(k)]),
        };
        target.well_formed()
            && source.on_basis(&[deg_a, deg_b], tol, |v| {
                let ab = source.product(deg_a, &v[0], deg_b, &v[1])?;
                Some((
                    f(deg_a.checked_add(deg_b)?, &ab)?,
                    target.product(deg_a, &f(deg_a, &v[0])?, deg_b, &f(deg_b, &v[1])?)?,
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trivial_dga() -> DGA {
        // Exterior algebra on one generator x of degree 1
        // Basis: {1 (degree 0), x (degree 1)}
        // d = 0
        // 1·1 = 1, 1·x = x, x·1 = x, x·x = 0
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let gvs = GradedVectorSpace::new(dims);

        let mult_0_0 = LinearMap::from_rows(vec![vec![1.0]]); // 1·1 = 1
        let mult_0_1 = LinearMap::from_rows(vec![vec![1.0]]); // 1·x = x
        let mult_1_0 = LinearMap::from_rows(vec![vec![1.0]]); // x·1 = x
        let mult_1_1 = LinearMap::from_rows(vec![vec![0.0]]); // x·x = 0

        let mut tables = HashMap::new();
        tables.insert((0, 0), mult_0_0);
        tables.insert((0, 1), mult_0_1);
        tables.insert((1, 0), mult_1_0);
        tables.insert((1, 1), mult_1_1);

        DGA::new(gvs, HashMap::new(), MultiplicationTable::new(tables))
    }

    #[test]
    fn test_trivial_dga_d_squared() {
        let dga = make_trivial_dga();
        assert!(dga.check_d_squared_zero(1e-10));
    }

    #[test]
    fn test_trivial_dga_associativity() {
        let dga = make_trivial_dga();
        assert!(dga.check_associativity(0, 0, 0, 1e-10));
        assert!(dga.check_associativity(0, 0, 1, 1e-10));
        assert!(dga.check_associativity(0, 1, 0, 1e-10));
        assert!(dga.check_associativity(1, 0, 0, 1e-10));
        assert!(dga.check_associativity(1, 1, 0, 1e-10));
        assert!(dga.check_associativity(1, 0, 1, 1e-10));
        assert!(dga.check_associativity(0, 1, 1, 1e-10));
    }

    #[test]
    fn test_trivial_dga_graded_commutativity() {
        let dga = make_trivial_dga();
        assert!(dga.check_graded_commutativity(0, 0, 1e-10));
        assert!(dga.check_graded_commutativity(0, 1, 1e-10));
        assert!(dga.check_graded_commutativity(1, 1, 1e-10));
    }

    #[test]
    fn test_trivial_dga_unit() {
        let dga = make_trivial_dga();
        assert!(dga.check_unit(1e-10));
    }

    #[test]
    fn test_trivial_dga_leibniz() {
        let dga = make_trivial_dga();
        // d = 0, so Leibniz is trivially satisfied
        assert!(dga.check_leibniz(0, 0, 1e-10));
        assert!(dga.check_leibniz(0, 1, 1e-10));
        assert!(dga.check_leibniz(1, 0, 1e-10));
        assert!(dga.check_leibniz(1, 1, 1e-10));
    }

    #[test]
    fn test_trivial_dga_multiply() {
        let dga = make_trivial_dga();
        let one = vec![1.0];
        let x = vec![1.0];

        let ox = dga.multiplication.multiply(0, &one, 1, &x).unwrap();
        assert!((ox[0] - 1.0).abs() < 1e-10);

        let xx = dga.multiplication.multiply(1, &x, 1, &x).unwrap();
        assert!((xx[0]).abs() < 1e-10);
    }

    #[test]
    fn test_dga_as_chain_complex() {
        let dga = make_trivial_dga();
        let cc = dga.as_chain_complex();
        assert_eq!(cc.dim(0), 1);
        assert_eq!(cc.dim(1), 1);
    }

    #[test]
    fn test_dga_morphism_chain_map() {
        let dga = make_trivial_dga();
        let id_map = crate::ChainMap::identity(&dga.as_chain_complex());
        let morphism = DGAMorphism::new(id_map.maps);
        assert!(morphism.check_chain_map(&dga, &dga, 1e-10));
    }

    #[test]
    fn test_dga_morphism_identity_preserves_mult() {
        let dga = make_trivial_dga();
        let id_map = crate::ChainMap::identity(&dga.as_chain_complex());
        let morphism = DGAMorphism::new(id_map.maps);
        assert!(morphism.check_algebra_map(&dga, &dga, 0, 0, 1e-10));
        assert!(morphism.check_algebra_map(&dga, &dga, 0, 1, 1e-10));
        assert!(morphism.check_algebra_map(&dga, &dga, 1, 1, 1e-10));
    }

    #[test]
    fn test_dga_with_nonzero_differential() {
        // V⁰ (dim 1) --d--> V¹ (dim 1), d = [[1]], d² = 0 (no further differential)
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let gvs = GradedVectorSpace::new(dims);

        let mut diffs = HashMap::new();
        diffs.insert(0, LinearMap::from_rows(vec![vec![1.0]]));

        // Trivial multiplication for testing d²=0
        let dga = DGA::new(gvs, diffs, MultiplicationTable::empty());
        assert!(dga.check_d_squared_zero(1e-10));
    }
}
