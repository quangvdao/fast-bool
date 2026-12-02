//! FastBool parameters with exact arithmetic.
//!
//! A FastBool parameter set has three layers, and this crate handles each:
//!
//! 1. **Certify a topology** ([`certify`]). A topology is `g` groups of
//!    chained ternary cores with output widths `c_1..c_L` and the per-group
//!    integer-cap terminal rule. Its certificate is the smallest grid point
//!    `rho = (1/1024)^L (33/32)^e` at which the exact, upward-rounded lower
//!    tail of the projected energy is at most `2^-136`. It does not depend on
//!    the prime or on `n`, takes from milliseconds to about a second, and
//!    serializes to `certificates/<hash>.json`.
//! 2. **Size it** ([`size`]) for a prime `q` and `n = 2^log_n`: the honest
//!    cap `C`, the source threshold `Q0 = (C + 1)/rho`, every modulus check,
//!    the per-stage no-overflow inequality, and the exact radix search. This
//!    takes well under a millisecond to a few milliseconds and is meant to run
//!    at runtime. A failure names the inequality ([`Infeasible`]).
//! 3. **Search** (the `fastbool-params` binary, [`search`]): enumerate
//!    topologies, screen them with a float model, certify the candidates near
//!    the frontier, size them for each `(q, n)`, and write Pareto sets and the
//!    `params/<prime>/n<k>.json` files.
//!
//! Every accepted inequality uses exact integers ([`num_bigint::BigUint`] and
//! fixed-width limb vectors). Floats appear only in the screen, in ranking the
//! honest cap's moment orders (as in the Python oracle), and in fields whose
//! names end in `_approx` or `_bits` that are for display.
//!
//! ```
//! use fastbool_params::{certify, size, Infeasible, model::{p64, p128, Topology}};
//!
//! let cert = certify(&Topology::new(4, &[43, 43, 43, 43, 40])).unwrap();
//! assert_eq!(cert.rho_grid_exponent, 1344);
//!
//! let params = size(&p64(), 27, &cert).unwrap();
//! assert_eq!(params.costs.r1, 172);
//! params.check().unwrap();
//!
//! // A source too large for a 64-bit modulus names the failing check.
//! let wide = certify(&Topology::new(16, &[15, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 10])).unwrap();
//! assert_eq!(size(&p64(), 34, &wide).unwrap_err(), Infeasible::SourceThresholdBelowModulus);
//! assert!(size(&p128(), 34, &wide).is_ok());
//! ```
//!
//! The Python package `tools/params` is the test oracle: the tests in
//! `tests/oracle.rs` compare certificates and sized parameters field by field.
pub mod cap;
pub mod certify;
pub mod file;
pub mod fraction;
mod limbs;
pub mod model;
pub mod radix;
pub mod size;

#[cfg(feature = "parallel")]
pub mod report;
#[cfg(feature = "parallel")]
pub mod screen;
#[cfg(feature = "parallel")]
pub mod search;

pub use certify::{certificate_hash, certify, Certificate, Certifier, CertifyError};
pub use file::ParamsFile;
pub use fraction::Fraction;
pub use model::Topology;
pub use radix::Costs;
pub use size::{size, size_with, Infeasible, Parameters, SizeOptions};
