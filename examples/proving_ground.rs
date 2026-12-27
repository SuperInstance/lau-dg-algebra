//! Proving-ground harness for `lau-dg-algebra`: runs the README quick-start workload
//! 20 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use lau_dg_algebra::*;
use std::collections::HashMap;

fn main() {
    let iterations: u64 = 20;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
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
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=lau-dg-algebra iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
