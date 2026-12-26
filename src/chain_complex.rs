//! Chain complexes: ... → Vⁿ → Vⁿ⁺¹ → ... with d² = 0.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// A linear map from Vᵏ (dim `domain_dim`) to Vᵏ⁺¹ (dim `codomain_dim`),
/// stored as a row-major matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearMap {
    pub domain_dim: usize,
    pub codomain_dim: usize,
    pub entries: Vec<Vec<f64>>,
}

impl LinearMap {
    pub fn zero(domain_dim: usize, codomain_dim: usize) -> Self {
        Self {
            domain_dim,
            codomain_dim,
            entries: vec![vec![0.0; domain_dim]; codomain_dim],
        }
    }

    pub fn identity(dim: usize) -> Self {
        let mut m = Self::zero(dim, dim);
        for i in 0..dim {
            m.entries[i][i] = 1.0;
        }
        m
    }

    pub fn from_rows(rows: Vec<Vec<f64>>) -> Self {
        let codomain_dim = rows.len();
        let domain_dim = if codomain_dim > 0 { rows[0].len() } else { 0 };
        Self {
            domain_dim,
            codomain_dim,
            entries: rows,
        }
    }

    /// `None` if the map or the vector has the wrong shape.
    pub fn apply(&self, v: &[f64]) -> Option<Vec<f64>> {
        (self.well_formed() && v.len() == self.domain_dim).then(|| {
            self.entries
                .iter()
                .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect()
        })
    }

    /// Whether `entries` has the stated shape and only finite numbers.
    pub fn well_formed(&self) -> bool {
        self.entries.len() == self.codomain_dim
            && self
                .entries
                .iter()
                .all(|r| r.len() == self.domain_dim && r.iter().all(|x| x.is_finite()))
    }

    /// `self` after `other`, or `None` if the shapes do not fit.
    pub fn compose(&self, other: &Self) -> Option<Self> {
        if !self.well_formed() || !other.well_formed() || other.codomain_dim != self.domain_dim {
            return None;
        }
        let mut result = Self::zero(other.domain_dim, self.codomain_dim);
        for (out, row) in result.entries.iter_mut().zip(&self.entries) {
            for (a, other_row) in row.iter().zip(&other.entries) {
                for (o, b) in out.iter_mut().zip(other_row) {
                    *o += a * b;
                }
            }
        }
        Some(result)
    }

    /// Check if this map is (approximately) zero.
    pub fn is_zero(&self, tol: f64) -> bool {
        self.entries
            .iter()
            .all(|row| row.iter().all(|x| x.abs() < tol))
    }

    /// Scale the map.
    pub fn scale(&self, s: f64) -> Self {
        Self {
            domain_dim: self.domain_dim,
            codomain_dim: self.codomain_dim,
            entries: self
                .entries
                .iter()
                .map(|row| row.iter().map(|x| x * s).collect())
                .collect(),
        }
    }

    /// Add two maps.
    pub fn add(&self, other: &Self) -> Option<Self> {
        if self.domain_dim != other.domain_dim || self.codomain_dim != other.codomain_dim {
            return None;
        }
        Some(Self {
            domain_dim: self.domain_dim,
            codomain_dim: self.codomain_dim,
            entries: self
                .entries
                .iter()
                .zip(&other.entries)
                .map(|(r1, r2)| r1.iter().zip(r2).map(|(a, b)| a + b).collect())
                .collect(),
        })
    }

    /// Numerical rank. Pivots below `1e-10` times the largest entry count as
    /// zero. Call [`LinearMap::well_formed`] first on data from outside.
    pub fn rank(&self) -> usize {
        rank_of(self.entries.clone())
    }

    /// Transpose.
    pub fn transpose(&self) -> Self {
        let mut entries = vec![vec![0.0; self.codomain_dim]; self.domain_dim];
        for i in 0..self.codomain_dim {
            for j in 0..self.domain_dim {
                entries[j][i] = self.entries[i][j];
            }
        }
        Self {
            domain_dim: self.codomain_dim,
            codomain_dim: self.domain_dim,
            entries,
        }
    }

    /// Kernel dimension = domain_dim - rank.
    pub fn kernel_dim(&self) -> usize {
        self.domain_dim.saturating_sub(self.rank())
    }

    /// Image dimension = rank.
    pub fn image_dim(&self) -> usize {
        self.rank()
    }
}

/// A chain complex: ... → Vᵏ → Vᵏ⁺¹ → ...
/// Stored as a map from degree k to (dim Vᵏ, differential d: Vᵏ → Vᵏ⁺¹).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainComplex {
    /// Dimensions: degree → dimension of Vᵏ.
    pub dimensions: HashMap<i32, usize>,
    /// Differentials: degree k → matrix for d: Vᵏ → Vᵏ⁺¹.
    pub differentials: HashMap<i32, LinearMap>,
}

impl ChainComplex {
    pub fn new(dimensions: HashMap<i32, usize>, differentials: HashMap<i32, LinearMap>) -> Self {
        Self {
            dimensions,
            differentials,
        }
    }

    /// Every differential `d_k` maps degree `k` to degree `k + 1`, has finite
    /// entries, and no degree is larger than [`MAX_DIM`].
    pub fn well_formed(&self) -> bool {
        self.dimensions.values().all(|&d| d <= MAX_DIM)
            && self.differentials.iter().all(|(&k, d)| {
                d.well_formed()
                    && d.domain_dim == self.dim(k)
                    && k.checked_add(1)
                        .is_some_and(|n| d.codomain_dim == self.dim(n))
            })
    }

    /// False also when the complex is not well formed.
    pub fn check_d_squared_zero(&self, tol: f64) -> bool {
        self.well_formed()
            && self.differentials.iter().all(|(&k, d_k)| {
                self.differentials
                    .get(&(k + 1))
                    .is_none_or(|next| next.compose(d_k).is_some_and(|d2| d2.is_zero(tol)))
            })
    }

    /// Dimension of Vᵏ.
    pub fn dim(&self, k: i32) -> usize {
        *self.dimensions.get(&k).unwrap_or(&0)
    }

    /// Betti numbers, or `None` if this is not a chain complex (bad shapes,
    /// non-finite entries or `d^2 != 0`). A missing differential is zero.
    pub fn betti_numbers(&self) -> Option<HashMap<i32, usize>> {
        let largest = self
            .differentials
            .values()
            .flat_map(|d| d.entries.iter().flatten())
            .fold(1.0f64, |m, x| m.max(x.abs()));
        if !self.check_d_squared_zero(1e-9 * largest * largest) {
            return None;
        }
        let rank = |k: i32| self.differentials.get(&k).map_or(0, LinearMap::rank);
        self.degrees()
            .into_iter()
            .map(|k| {
                let into = k.checked_sub(1).map_or(0, rank);
                Some((k, self.dim(k).checked_sub(rank(k) + into)?))
            })
            .collect()
    }

    /// All degrees present.
    pub fn degrees(&self) -> Vec<i32> {
        let mut ds: Vec<i32> = self.dimensions.keys().copied().collect();
        ds.sort();
        ds
    }

    /// Direct sum of two chain complexes.
    pub fn direct_sum(&self, other: &Self) -> Self {
        let mut dims = self.dimensions.clone();
        for (&k, &d) in &other.dimensions {
            *dims.entry(k).or_insert(0) += d;
        }
        let mut diffs = HashMap::new();
        let all_degrees: std::collections::HashSet<i32> = self
            .differentials
            .keys()
            .chain(other.differentials.keys())
            .copied()
            .collect();
        for &k in &all_degrees {
            let d1 = self.differentials.get(&k);
            let d2 = other.differentials.get(&k);
            match (d1, d2) {
                (Some(a), Some(b)) => {
                    // Block diagonal
                    let n = a.domain_dim + b.domain_dim;
                    let m = a.codomain_dim + b.codomain_dim;
                    let mut entries = vec![vec![0.0; n]; m];
                    for i in 0..a.codomain_dim {
                        for j in 0..a.domain_dim {
                            entries[i][j] = a.entries[i][j];
                        }
                    }
                    for i in 0..b.codomain_dim {
                        for j in 0..b.domain_dim {
                            entries[a.codomain_dim + i][a.domain_dim + j] = b.entries[i][j];
                        }
                    }
                    diffs.insert(
                        k,
                        LinearMap {
                            domain_dim: n,
                            codomain_dim: m,
                            entries,
                        },
                    );
                }
                (Some(a), None) => {
                    diffs.insert(k, a.clone());
                }
                (None, Some(b)) => {
                    diffs.insert(k, b.clone());
                }
                _ => {}
            }
        }
        Self::new(dims, diffs)
    }

    /// Shift the chain complex by n: (C[n])ᵏ = Cᵏ⁺ⁿ.
    pub fn shift(&self, n: i32) -> Self {
        let dims = self.dimensions.iter().map(|(&k, &d)| (k + n, d)).collect();
        let diffs = self
            .differentials
            .iter()
            .map(|(&k, d)| (k + n, d.clone()))
            .collect();
        Self::new(dims, diffs)
    }

    /// The Euler characteristic: Σ (-1)ᵏ dim(Cᵏ).
    pub fn euler_characteristic(&self) -> i64 {
        self.dimensions
            .iter()
            .map(|(&k, &d)| ((-1i64).pow(k as u32)) * d as i64)
            .sum()
    }

    /// The cone of `f: self -> other`: `C^n = self^(n+1) + other^n` with
    /// `d(a, b) = (-da, fa + db)`. `None` unless `f` is a chain map between
    /// two well formed complexes. Missing components of `f` are zero.
    pub fn mapping_cone(&self, other: &Self, f: &ChainMap) -> Option<Self> {
        if !f.check_chain_map(self, other, 1e-9) {
            return None;
        }
        let mut degrees: BTreeSet<i32> = other.dimensions.keys().copied().collect();
        for &k in self.dimensions.keys() {
            degrees.insert(k.checked_sub(1)?);
        }
        let parts = |n: i32| (n.checked_add(1).map_or(0, |m| self.dim(m)), other.dim(n));
        let dims: HashMap<i32, usize> = degrees
            .iter()
            .map(|&n| (n, parts(n).0 + parts(n).1))
            .collect();
        let mut diffs = HashMap::new();
        for &n in &degrees {
            let next = n.checked_add(1)?;
            let ((a, b), (a2, b2)) = (parts(n), parts(next));
            if a + b == 0 || a2 + b2 == 0 {
                continue;
            }
            let mut d = LinearMap::zero(a + b, a2 + b2);
            let mut put = |block: Option<&LinearMap>, row: usize, col: usize, sign: f64| {
                for (i, r) in block.iter().flat_map(|m| m.entries.iter().enumerate()) {
                    for (j, x) in r.iter().enumerate() {
                        d.entries[row + i][col + j] = sign * x;
                    }
                }
            };
            put(self.differentials.get(&next), 0, 0, -1.0);
            put(f.maps.get(&next), a2, 0, 1.0);
            put(other.differentials.get(&n), a2, a, 1.0);
            diffs.insert(n, d);
        }
        Some(Self::new(dims, diffs))
    }

    /// Whether `f: self -> other` is a chain map inducing isomorphisms on
    /// cohomology, decided by whether its cone is acyclic.
    pub fn is_quasi_isomorphism(&self, other: &Self, f: &ChainMap) -> bool {
        self.mapping_cone(other, f)
            .and_then(|cone| cone.betti_numbers())
            .is_some_and(|b| b.values().all(|&b| b == 0))
    }
}

/// A chain map between two chain complexes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainMap {
    /// The maps fᵏ: Vᵏ → Wᵏ for each degree.
    pub maps: HashMap<i32, LinearMap>,
}

impl ChainMap {
    pub fn new(maps: HashMap<i32, LinearMap>) -> Self {
        Self { maps }
    }

    /// `d f = f d` in every degree. A missing component or differential is
    /// zero. False for badly shaped input.
    pub fn check_chain_map(&self, source: &ChainComplex, target: &ChainComplex, tol: f64) -> bool {
        let shaped = self.maps.iter().all(|(&k, m)| {
            m.well_formed() && m.domain_dim == source.dim(k) && m.codomain_dim == target.dim(k)
        });
        shaped
            && source.well_formed()
            && target.well_formed()
            && source.dimensions.keys().all(|&k| {
                let Some(next) = k.checked_add(1) else {
                    return false;
                };
                let (rows, cols) = (target.dim(next), source.dim(k));
                let product = |a: Option<&LinearMap>, b: Option<&LinearMap>| match (a, b) {
                    (Some(a), Some(b)) => a.compose(b),
                    _ => Some(LinearMap::zero(cols, rows)),
                };
                let lhs = product(self.maps.get(&next), source.differentials.get(&k));
                let rhs = product(target.differentials.get(&k), self.maps.get(&k));
                matches!((lhs, rhs), (Some(l), Some(r))
                    if l.add(&r.scale(-1.0)).is_some_and(|d| d.is_zero(tol)))
            })
    }

    /// Zero chain map.
    pub fn zero() -> Self {
        Self {
            maps: HashMap::new(),
        }
    }

    /// Identity chain map.
    pub fn identity(complex: &ChainComplex) -> Self {
        let maps = complex
            .dimensions
            .iter()
            .map(|(&k, &d)| (k, LinearMap::identity(d)))
            .collect();
        Self { maps }
    }

    /// Compose two chain maps.
    pub fn compose(&self, other: &Self) -> Self {
        let mut maps = HashMap::new();
        for (&k, f) in &self.maps {
            if let Some(g) = other.maps.get(&k) {
                if let Some(product) = f.compose(g) {
                    maps.insert(k, product);
                }
            }
        }
        Self { maps }
    }
}

/// Rank of a matrix given by rows of equal length (or of its transpose).
pub(crate) fn rank_of(mut mat: Vec<Vec<f64>>) -> usize {
    let cols = mat.iter().map(Vec::len).min().unwrap_or(0);
    let largest = mat.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    let tol = largest * 1e-10;
    let mut rank = 0;
    for col in 0..cols {
        let best =
            (rank..mat.len()).max_by(|&a, &b| mat[a][col].abs().total_cmp(&mat[b][col].abs()));
        let Some(best) = best.filter(|&r| mat[r][col].abs() > tol) else {
            continue;
        };
        mat.swap(rank, best);
        for row in rank + 1..mat.len() {
            let factor = mat[row][col] / mat[rank][col];
            for j in col..cols {
                mat[row][j] -= factor * mat[rank][j];
            }
        }
        rank += 1;
    }
    rank
}

/// Largest dimension of one degree that the cohomology routines accept.
pub const MAX_DIM: usize = 4096;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_map_zero() {
        let m = LinearMap::zero(3, 2);
        assert!(m.is_zero(1e-10));
        assert_eq!(m.domain_dim, 3);
        assert_eq!(m.codomain_dim, 2);
    }

    #[test]
    fn test_linear_map_identity() {
        let m = LinearMap::identity(3);
        let v = vec![1.0, 2.0, 3.0];
        assert_eq!(m.apply(&v).unwrap(), v);
    }

    #[test]
    fn test_linear_map_apply() {
        let m = LinearMap::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let result = m.apply(&[1.0, 0.0]).unwrap();
        assert!((result[0] - 1.0).abs() < 1e-10);
        assert!((result[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_linear_map_compose() {
        let a = LinearMap::from_rows(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let b = LinearMap::from_rows(vec![vec![2.0, 0.0], vec![0.0, 3.0]]);
        let c = a.compose(&b).unwrap();
        assert!((c.entries[0][0] - 2.0).abs() < 1e-10);
        assert!((c.entries[1][1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_linear_map_scale() {
        let m = LinearMap::from_rows(vec![vec![1.0, 2.0]]);
        let s = m.scale(3.0);
        assert!((s.entries[0][0] - 3.0).abs() < 1e-10);
        assert!((s.entries[0][1] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_linear_map_rank() {
        let m = LinearMap::from_rows(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert_eq!(m.rank(), 2);

        let m2 = LinearMap::from_rows(vec![vec![1.0, 2.0], vec![2.0, 4.0]]);
        assert_eq!(m2.rank(), 1);
    }

    #[test]
    fn test_linear_map_transpose() {
        let m = LinearMap::from_rows(vec![vec![1.0, 2.0, 3.0]]);
        let t = m.transpose();
        assert_eq!(t.codomain_dim, 3);
        assert_eq!(t.domain_dim, 1);
        assert!((t.entries[0][0] - 1.0).abs() < 1e-10);
        assert!((t.entries[2][0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_chain_complex_d_squared() {
        // Simple: V⁰ --d₀--> V¹ --d₁--> V²
        // d₀ = [[1], [-1]], d₁ = [[1, 1]]
        // d₁ ∘ d₀ = [[1*1 + 1*(-1)]] = [[0]] ✓
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        dims.insert(1, 2);
        dims.insert(2, 1);

        let mut diffs = HashMap::new();
        diffs.insert(0, LinearMap::from_rows(vec![vec![1.0], vec![-1.0]]));
        diffs.insert(1, LinearMap::from_rows(vec![vec![1.0, 1.0]]));

        let cc = ChainComplex::new(dims, diffs);
        assert!(cc.check_d_squared_zero(1e-10));
    }

    #[test]
    fn test_chain_complex_betti() {
        // 0 → Z → 0 (single Z in degree 0, no differentials)
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let betti = cc.betti_numbers().unwrap();
        assert_eq!(betti.get(&0), Some(&1));
    }

    #[test]
    fn test_chain_complex_euler() {
        let mut dims = HashMap::new();
        dims.insert(0, 3);
        dims.insert(1, 2);
        dims.insert(2, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        assert_eq!(cc.euler_characteristic(), 3 - 2 + 1);
    }

    #[test]
    fn test_chain_complex_shift() {
        let mut dims = HashMap::new();
        dims.insert(0, 1);
        let cc = ChainComplex::new(dims, HashMap::new());
        let shifted = cc.shift(2);
        assert_eq!(shifted.dim(2), 1);
    }

    #[test]
    fn test_chain_map_identity() {
        let mut dims = HashMap::new();
        dims.insert(0, 2);
        let cc = ChainComplex::new(dims, HashMap::new());
        let id = ChainMap::identity(&cc);
        let v = vec![1.0, 2.0];
        assert_eq!(id.maps[&0].apply(&v), Some(v));
    }

    #[test]
    fn test_chain_complex_direct_sum() {
        let mut dims1 = HashMap::new();
        dims1.insert(0, 1);
        let cc1 = ChainComplex::new(dims1, HashMap::new());

        let mut dims2 = HashMap::new();
        dims2.insert(0, 2);
        let cc2 = ChainComplex::new(dims2, HashMap::new());

        let sum = cc1.direct_sum(&cc2);
        assert_eq!(sum.dim(0), 3);
    }
}
