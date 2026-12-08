//! Agreement with the Python oracle (`tools/params`), field by field.
//!
//! `tests/fixtures/oracle.json` comes from `python3 -m tools.params oracle`:
//! exact certificates and sized records for seven topologies, both primes,
//! `n = 2^20, 2^27, 2^34`, with and without the no-overflow bound.
use fastbool_params::fraction::Fraction;
use fastbool_params::model::parse_prime;
use fastbool_params::radix::default_thetas;
use fastbool_params::size::{size_all, topology_checks};
use fastbool_params::{certificate_hash, certify, Certificate, Topology};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture() -> Value {
    let text = include_str!("fixtures/oracle.json");
    serde_json::from_str(text).unwrap()
}

fn sha(s: &str) -> String {
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn certificates_match_python() {
    for rec in fixture()["topologies"].as_array().unwrap() {
        let top: Topology = serde_json::from_value(rec["topology"].clone()).unwrap();
        let want: Certificate = serde_json::from_value(rec["certificate"].clone()).unwrap();
        let got = certify(&top).unwrap();
        let label = top.label();
        assert_eq!(got.hash, want.hash, "{label}");
        assert_eq!(certificate_hash(&top), want.hash, "{label}");
        assert_eq!(got.rho_grid_exponent, want.rho_grid_exponent, "{label}");
        assert_eq!(got.rho, want.rho, "{label}");
        assert_eq!(got.rho_expression, want.rho_expression, "{label}");
        assert_eq!(got.failure_numerator, want.failure_numerator, "{label}");
        assert_eq!(got.failure_denominator, want.failure_denominator, "{label}");
        assert_eq!(got.next_failure_numerator, want.next_failure_numerator, "{label}");
        assert_eq!(got.distribution_bins, want.distribution_bins, "{label}");
        assert_eq!(got.scalar, want.scalar, "{label}");
        assert_eq!(got.exact_checks, want.exact_checks, "{label}");
        assert!((got.projection_bits_approx - want.projection_bits_approx).abs() < 1e-9, "{label}");
        assert!((got.atom_barrier_bits_approx - want.atom_barrier_bits_approx).abs() < 1e-6, "{label}");
        want.check().unwrap();
        got.check().unwrap();
    }
}

#[test]
fn sized_records_match_python() {
    let thetas = default_thetas();
    for rec in fixture()["topologies"].as_array().unwrap() {
        let cert: Certificate = serde_json::from_value(rec["certificate"].clone()).unwrap();
        for s in rec["sized"].as_array().unwrap() {
            let q = parse_prime(s["prime"].as_str().unwrap()).unwrap();
            let log_n = s["log_n"].as_u64().unwrap() as u32;
            let overflow = s["overflow_enforced"].as_bool().unwrap();
            let ctx = format!("{} {} n=2^{log_n} overflow={overflow}", cert.topology.label(), s["prime"]);
            let t = topology_checks(&q, log_n, &cert).unwrap();
            assert_eq!(t.cap.cap.to_string(), s["cap_per_group"].as_str().unwrap(), "{ctx}");
            assert_eq!(u64::from(t.cap.order), s["honest_moment_order"].as_u64().unwrap(), "{ctx}");
            let q0: Fraction = s["source_threshold_Q0"].as_str().unwrap().parse().unwrap();
            assert_eq!(t.source_threshold, q0, "{ctx}");
            assert_eq!(t.comparison_prefix_max.to_string(), s["comparison_prefix_max"].as_str().unwrap(), "{ctx}");
            let failed: Vec<&str> = t.failed.iter().map(|f| f.name()).collect();
            for (name, ok) in s["checks"].as_object().unwrap() {
                assert_eq!(!failed.contains(&name.as_str()), ok.as_bool().unwrap(), "{ctx} {name}");
            }
            let bounds: Option<Vec<u32>> = serde_json::from_value(s["overflow_exponent_bounds"].clone()).unwrap();
            if overflow {
                assert_eq!(t.overflow_bounds, bounds, "{ctx}");
            }
            let sized = size_all(&q, log_n, &cert, &thetas, overflow).unwrap();
            assert_eq!(sized.feasible, s["feasible"].as_bool().unwrap(), "{ctx}");
            let want = s["geometries"].as_array().unwrap();
            assert_eq!(sized.geometries.len(), want.len(), "{ctx}");
            for (g, w) in sized.geometries.iter().zip(want) {
                let exps: Vec<u32> = serde_json::from_value(w["radix_exponents"].clone()).unwrap();
                assert_eq!(g.radix_exponents, exps, "{ctx}");
                let thetas: Vec<Fraction> = serde_json::from_value(w["thetas"].clone()).unwrap();
                assert_eq!(g.thetas, thetas, "{ctx}");
                let c = &g.costs;
                for (axis, value) in [("R1", u128::from(c.r1)), ("V", c.v), ("S", c.s), ("W", c.w), ("P", c.p)] {
                    assert_eq!(value, w[axis].as_u64().unwrap() as u128, "{ctx} {axis}");
                }
                assert!((g.overflow_margin_bits - w["overflow_margin_bits"].as_f64().unwrap()).abs() < 1e-9, "{ctx}");
            }
        }
    }
}

#[test]
fn paper_point_reproduces_the_paper() {
    // Paper Section 6 and fast-bool-paper experiments/results/dense160-frontier.json.
    let cert = certify(&Topology::new(4, &[43, 43, 43, 43, 40])).unwrap();
    assert_eq!(cert.hash, "8c0261e11dfe3820917f");
    assert_eq!(cert.rho_grid_exponent, 1344);
    assert_eq!(cert.rho_expression, "(1/1024)^5*(33/32)^1344");
    assert_eq!(sha(&cert.failure_numerator.to_string()),
               "3b4c794a69d8f6d780901ab6b5293c4b6307368befc638c8894ee0938f2a14ac");
    assert_eq!(sha(&cert.next_failure_numerator.to_string()),
               "9726a24fe1f18f326f5217f936c402a6678437942eba4a9d28ff90fad8590288");
    assert_eq!(cert.distribution_bins, vec![299, 302, 302, 302, 302]);
    assert!((cert.projection_bits_approx - 136.01317384483127).abs() < 1e-9);

    let q = parse_prime("p64").unwrap();
    let p = fastbool_params::size(&q, 27, &cert).unwrap();
    assert_eq!(p.cap.to_string(), "14309027038767932");
    assert_eq!(p.honest_moment_order, 20);
    assert!((p.source_threshold_log2_approx - 44.00207867787685).abs() < 1e-9);
    assert_eq!(p.radix_exponents, vec![14, 4, 3, 3, 3]);
    let c = p.costs;
    assert_eq!((c.r1, c.v, c.s, c.w, c.p), (172, 3_109_760, 1_509_472, 64_903_168, 22_575));
    p.check().unwrap();

    // The balanced family that `fastbool::params` hardcodes (capped at e_1 <= 15).
    let table: [(u32, u64, [u32; 5]); 15] = [
        (20, 111_789_273_740_375, [10, 3, 3, 2, 2]),
        (21, 223_578_547_480_749, [11, 3, 3, 2, 2]),
        (22, 447_157_094_961_498, [11, 3, 3, 2, 3]),
        (23, 894_314_189_922_996, [12, 3, 3, 2, 3]),
        (24, 1_788_628_379_845_992, [12, 4, 3, 2, 3]),
        (25, 3_577_256_759_691_983, [13, 4, 3, 2, 3]),
        (26, 7_154_513_519_383_966, [13, 4, 3, 3, 3]),
        (27, 14_309_027_038_767_932, [14, 4, 3, 3, 3]),
        (28, 28_618_054_077_535_863, [14, 5, 3, 3, 3]),
        (29, 57_236_108_155_071_725, [15, 5, 3, 3, 3]),
        (30, 114_472_216_310_143_449, [15, 5, 4, 3, 3]),
        (31, 228_944_432_620_286_897, [15, 6, 4, 3, 3]),
        (32, 457_888_865_240_573_794, [15, 6, 4, 3, 4]),
        (33, 915_777_730_481_147_587, [15, 6, 4, 4, 4]),
        (34, 1_831_555_460_962_295_174, [15, 7, 4, 4, 4]),
    ];
    for (log_n, cap, exps) in table {
        let p = fastbool_params::size(&q, log_n, &cert).unwrap();
        assert_eq!(p.cap, cap.into(), "{log_n}");
        assert_eq!(p.radix_exponents, exps.to_vec(), "{log_n}");
    }
}

#[test]
fn infeasible_names_the_inequality() {
    let cert = certify(&Topology::new(4, &[43, 43, 43, 43, 40])).unwrap();
    // A modulus too small for the threshold.
    let q = fastbool_params::fraction::Fraction::small(1, 1).numer() << 26u32;
    let err = fastbool_params::size(&(q + 15u32), 27, &cert).unwrap_err();
    assert_eq!(err.name(), "terminal_cap_below_comparison_ceiling");
    // A tampered parameter set fails its recheck.
    let mut p = fastbool_params::size(&parse_prime("p64").unwrap(), 27, &cert).unwrap();
    p.cap -= 1u32;
    assert_eq!(p.check().unwrap_err().name(), "honest_abort_moment_bound");
}
