//! Basic example for `lau-dg-algebra`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

use lau_dg_algebra::*;
use std::collections::HashMap;

fn main() {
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
    println!("lau-dg-algebra basic example ok");
}
