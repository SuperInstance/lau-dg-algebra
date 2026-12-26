use lau_dg_algebra::*;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Rank over the field of two elements, by listing the image.
fn image_bits(m: &[Vec<u8>], cols: usize) -> u32 {
    let mut seen = std::collections::HashSet::new();
    for v in 0..1u32 << cols {
        let image: Vec<u8> = m
            .iter()
            .map(|r| (0..cols).map(|j| r[j] * ((v >> j) as u8 & 1)).sum::<u8>() % 2)
            .collect();
        seen.insert(image);
    }
    seen.len().trailing_zeros()
}

/// A two term complex whose map is a partial identity, so ranks are known.
fn two_term(a: usize, b: usize, rank: usize) -> ChainComplex {
    let mut d = LinearMap::zero(a, b);
    for i in 0..rank {
        d.entries[i][i] = 1.0;
    }
    ChainComplex::new(HashMap::from([(0, a), (1, b)]), HashMap::from([(0, d)]))
}

#[test]
fn betti_ext_and_cones_match_brute_force() {
    let mut r = Rng(1);
    for _ in 0..300 {
        let (a, b) = (1 + r.below(4) as usize, 1 + r.below(4) as usize);
        let rank = r.below(a.min(b) as u64 + 1) as usize;
        let c = two_term(a, b, rank);
        let bits: Vec<Vec<u8>> = c.differentials[&0]
            .entries
            .iter()
            .map(|row| row.iter().map(|&x| x as u8).collect())
            .collect();
        assert_eq!(image_bits(&bits, a) as usize, rank);
        let betti = c.betti_numbers().unwrap();
        assert_eq!((betti[&0], betti[&1]), (a - rank, b - rank));

        let mut cat = DerivedCategory::new("t");
        let x = cat.add_object(DerivedObject::new(c.clone(), "x"));
        let ext = |n| cat.ext_group(x, x, n).unwrap();
        let (h0, h1) = (a - rank, b - rank);
        assert_eq!(
            (ext(-1), ext(0), ext(1)),
            (h1 * h0, h0 * h0 + h1 * h1, h0 * h1)
        );

        assert!(c.is_quasi_isomorphism(&c, &ChainMap::identity(&c)));
        assert_eq!(
            c.is_quasi_isomorphism(&c, &ChainMap::zero()),
            h0 == 0 && h1 == 0
        );
    }
}

#[test]
fn free_algebra_dimensions_match_counting() {
    let mut r = Rng(2);
    for _ in 0..200 {
        let n = r.below(5) as usize;
        let degrees: Vec<i32> = (0..n).map(|_| 1 + r.below(3) as i32).collect();
        let odd: Vec<bool> = (0..n).map(|_| r.below(2) == 0).collect();
        let mut want: HashMap<i32, usize> = HashMap::new();
        for code in 0..7u32.pow(n as u32) {
            let exps: Vec<i32> = (0..n)
                .map(|i| (code / 7u32.pow(i as u32) % 7) as i32)
                .collect();
            let degree: i32 = exps.iter().zip(&degrees).map(|(e, d)| e * d).sum();
            if degree <= 6 && exps.iter().zip(&odd).all(|(&e, &o)| !o || e <= 1) {
                *want.entry(degree).or_insert(0) += 1;
            }
        }
        let got = FreeGradedAlgebra::new(degrees, odd).dimensions(6).unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn a_broken_leibniz_rule_fails_the_second_relation() {
    let one = || LinearMap::from_rows(vec![vec![1.0]]);
    let mut m1 = AInfinityOperation::new(1);
    m1.maps.insert(vec![0], (1, one()));
    let mut m2 = AInfinityOperation::new(2);
    m2.maps.insert(vec![0, 0], (0, one()));
    let a = AInfinityAlgebra::new(HashMap::from([(0, 1), (1, 1)]), vec![m1, m2]);
    assert!(a.check_relation(2, 1e-10) != Some(true));
}

/// du = ab and dv = bc in degree 1 classes, with the products u c and a v.
#[test]
fn massey_representative_is_closed() {
    let dims = HashMap::from([(1, 5), (2, 4)]);
    // degree 1: a b c u v; degree 2: ab bc uc av
    let mut d = LinearMap::zero(5, 4);
    d.entries[0][3] = 1.0;
    d.entries[1][4] = 1.0;
    let mut m = LinearMap::zero(25, 4);
    for (x, y, out) in [(0, 1, 0), (1, 2, 1), (3, 2, 2), (0, 4, 3)] {
        m.entries[out][x * 5 + y] = 1.0;
        m.entries[out][y * 5 + x] = -1.0;
    }
    let dga = DGA::new(
        GradedVectorSpace::new(dims),
        HashMap::from([(1, d)]),
        MultiplicationTable::new(HashMap::from([((1, 1), m)])),
    );
    let e = |i: usize| {
        let mut v = vec![0.0; 5];
        v[i] = 1.0;
        v
    };
    let p = TripleMasseyProduct::compute(&dga, 1, &e(0), 1, &e(1), 1, &e(2), 1e-9).unwrap();
    assert_eq!(p.result, vec![0.0, 0.0, 1.0, 1.0]);
    assert!(!p.is_trivial(1e-9));
}

#[test]
fn saved_algebras_load() {
    let dga = DeRhamDGA::new(2).dga;
    let text = serde_json::to_string(&dga).unwrap();
    let back: DGA = serde_json::from_str(&text).unwrap();
    assert!(back.check_associativity(1, 1, 0, 1e-10));
}
