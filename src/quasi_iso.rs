//! Quasi-isomorphisms: DGA maps inducing isomorphism on cohomology.

use crate::chain_complex::{ChainMap, LinearMap};
use crate::cohomology::Cohomology;
use crate::dga::{DGAMorphism, DGA};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Whether `morphism` is a map of differential graded algebras (in every pair
/// of degrees) that induces isomorphisms on cohomology.
pub fn is_quasi_isomorphism(source: &DGA, target: &DGA, morphism: &DGAMorphism, tol: f64) -> bool {
    let degrees = source.graded_vs.degrees();
    morphism.check_chain_map(source, target, tol)
        && degrees.iter().all(|&p| {
            degrees
                .iter()
                .all(|&q| morphism.check_algebra_map(source, target, p, q, tol))
        })
        && source.as_chain_complex().is_quasi_isomorphism(
            &target.as_chain_complex(),
            &ChainMap::new(morphism.maps.clone()),
        )
}

/// `Some(false)` when the Betti numbers differ. Equal Betti numbers do not show
/// that two algebras are quasi-isomorphic, so that case is `None`, as is input
/// that is not a chain complex.
pub fn are_quasi_isomorphic(dga_a: &DGA, dga_b: &DGA) -> Option<bool> {
    let betti = |dga: &DGA| {
        let mut b = dga.as_chain_complex().betti_numbers()?;
        b.retain(|_, v| *v > 0);
        Some(b)
    };
    (betti(dga_a)? != betti(dga_b)?).then_some(false)
}

/// A quasi-isomorphism with its induced map on cohomology.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuasiIsomorphism {
    pub morphism: DGAMorphism,
    pub source_cohomology: Cohomology,
    pub target_cohomology: Cohomology,
}

impl QuasiIsomorphism {
    /// Construct and verify a quasi-isomorphism.
    pub fn new(source: &DGA, target: &DGA, morphism: DGAMorphism, tol: f64) -> Option<Self> {
        if !is_quasi_isomorphism(source, target, &morphism, tol) {
            return None;
        }

        let source_cohomology = Cohomology::from_dga(source)?;
        let target_cohomology = Cohomology::from_dga(target)?;

        Some(Self {
            morphism,
            source_cohomology,
            target_cohomology,
        })
    }

    /// Verify this is indeed a quasi-isomorphism.
    pub fn verify(&self, source: &DGA, target: &DGA, tol: f64) -> bool {
        is_quasi_isomorphism(source, target, &self.morphism, tol)
    }
}

/// Cylinder object for a DGA (used for homotopy).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CylinderObject {
    pub dga: DGA,
    pub i0: DGAMorphism,
    pub i1: DGAMorphism,
    pub projection: DGAMorphism,
}

/// Homotopy between two DGA morphisms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DGAHomotopy {
    /// Homotopy maps hᵏ: Wᵏ → Vᵏ⁻¹ such that f - g = dh + hd.
    pub maps: HashMap<i32, LinearMap>,
}

impl DGAHomotopy {
    pub fn new(maps: HashMap<i32, LinearMap>) -> Self {
        Self { maps }
    }

    /// `f - g = d h + h d` in every degree of the source, with `h_k` going from
    /// degree `k` of the source to degree `k - 1` of the target. Absent maps
    /// are zero.
    pub fn verify(
        &self,
        source: &DGA,
        target: &DGA,
        f: &DGAMorphism,
        g: &DGAMorphism,
        tol: f64,
    ) -> bool {
        let shaped = self.maps.iter().all(|(&k, h)| {
            h.well_formed()
                && h.domain_dim == source.graded_vs.dim(k)
                && k.checked_sub(1)
                    .is_some_and(|p| h.codomain_dim == target.graded_vs.dim(p))
        });
        shaped
            && source.well_formed()
            && target.well_formed()
            && source.graded_vs.degrees().into_iter().all(|k| {
                let (Some(prev), Some(next)) = (k.checked_sub(1), k.checked_add(1)) else {
                    return false;
                };
                let (cols, rows) = (source.graded_vs.dim(k), target.graded_vs.dim(k));
                let zero = || Some(LinearMap::zero(cols, rows));
                let component = |m: &DGAMorphism| m.maps.get(&k).cloned().or_else(zero);
                let product = |a: Option<&LinearMap>, b: Option<&LinearMap>| match (a, b) {
                    (Some(a), Some(b)) => a.compose(b),
                    _ => zero(),
                };
                let dh = product(target.differential.get(&prev), self.maps.get(&k));
                let hd = product(self.maps.get(&next), source.differential.get(&k));
                let (Some(dh), Some(hd), Some(f), Some(g)) = (dh, hd, component(f), component(g))
                else {
                    return false;
                };
                f.add(&g.scale(-1.0))
                    .and_then(|diff| dh.add(&hd)?.add(&diff.scale(-1.0)))
                    .is_some_and(|rest| rest.is_zero(tol))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graded::GradedVectorSpace;

    fn make_ext_dga() -> DGA {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 1);
        let gvs = GradedVectorSpace::new(dims);

        let mut tables = HashMap::new();
        tables.insert((0, 0), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((0, 1), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((1, 0), LinearMap::from_rows(vec![vec![1.0]]));
        tables.insert((1, 1), LinearMap::from_rows(vec![vec![0.0]]));

        DGA::new(
            gvs,
            HashMap::new(),
            crate::dga::MultiplicationTable::new(tables),
        )
    }

    #[test]
    fn test_identity_is_quasi_iso() {
        let dga = make_ext_dga();
        let id_maps: HashMap<i32, LinearMap> = dga
            .graded_vs
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        let morphism = DGAMorphism::new(id_maps);
        assert!(is_quasi_isomorphism(&dga, &dga, &morphism, 1e-10));
    }

    #[test]
    fn test_quasi_iso_same_cohomology() {
        let dga_a = make_ext_dga();
        let dga_b = make_ext_dga();
        assert_eq!(are_quasi_isomorphic(&dga_a, &dga_b), None);
    }

    #[test]
    fn test_quasi_iso_different_cohomology() {
        let dga_a = make_ext_dga();

        let mut dims = HashMap::new();
        dims.insert(0, 2);
        let gvs = GradedVectorSpace::new(dims);
        let dga_b = DGA::new(
            gvs,
            HashMap::new(),
            crate::dga::MultiplicationTable::empty(),
        );

        assert_eq!(are_quasi_isomorphic(&dga_a, &dga_b), Some(false));
    }

    #[test]
    fn test_quasi_isomorphism_new() {
        let dga = make_ext_dga();
        let id_maps: HashMap<i32, LinearMap> = dga
            .graded_vs
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        let morphism = DGAMorphism::new(id_maps);
        let qi = QuasiIsomorphism::new(&dga, &dga, morphism, 1e-10);
        assert!(qi.is_some());
    }

    #[test]
    fn test_quasi_isomorphism_verify() {
        let dga = make_ext_dga();
        let id_maps: HashMap<i32, LinearMap> = dga
            .graded_vs
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        let morphism = DGAMorphism::new(id_maps);
        let qi = QuasiIsomorphism::new(&dga, &dga, morphism, 1e-10).unwrap();
        assert!(qi.verify(&dga, &dga, 1e-10));
    }

    #[test]
    fn test_homotopy_trivial() {
        let dga = make_ext_dga();
        let id_maps: HashMap<i32, LinearMap> = dga
            .graded_vs
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        let f = DGAMorphism::new(id_maps.clone());
        let g = DGAMorphism::new(id_maps);
        // f - g = 0, so h = 0 works
        let h = DGAHomotopy::new(HashMap::new());
        assert!(h.verify(&dga, &dga, &f, &g, 1e-10));
    }

    #[test]
    fn test_not_quasi_iso_different_ranks() {
        let dga_a = make_ext_dga();

        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 2);
        let gvs = GradedVectorSpace::new(dims);
        let dga_b = DGA::new(
            gvs,
            HashMap::new(),
            crate::dga::MultiplicationTable::empty(),
        );

        let mut maps = HashMap::new();
        maps.insert(0, LinearMap::identity(1));
        maps.insert(1, LinearMap::from_rows(vec![vec![1.0, 0.0]]));
        let morphism = DGAMorphism::new(maps);

        assert!(!is_quasi_isomorphism(&dga_a, &dga_b, &morphism, 1e-10));
    }
}
