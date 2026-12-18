//! The chi-square quantiles behind every "within 3σ" the report states.
//!
//! A distance \\( d^2 = \Delta^\top \Sigma^{-1} \Delta \\) of a \\( k \\)-dimensional offset is
//! \\( \chi^2_k \\) distributed when the offset is pure scatter under \\( \Sigma \\). "Within 3σ" of
//! a \\( k \\)-dimensional solution therefore means \\( d^2 \le \chi^2_{k,p} \\) with
//! \\( p = \mathrm{erf}(3/\sqrt 2) = 99.73\,\% \\), not \\( \sqrt{d^2/k} \le 3 \\): for \\( k = 6 \\)
//! the latter admits \\( d^2 \le 54 \\), about 6.2σ, where the 99.73 % quantile is 20.06.
//!
//! The report's score is \\( \sigma_\text{eq} = \sqrt{d^2/k} \\), so the bound on it is
//! \\( \sqrt{\chi^2_{k,p}/k} \\) (1.83 for \\( k = 6 \\), 2.17 for \\( k = 3 \\)), and the value
//! the model expects is the median of \\( \sqrt{\chi^2_k/k} \\) (0.94 for \\( k = 6 \\)).
//!
//! The quantile is computed here, by inverting the regularized lower incomplete gamma function
//! \\( P(k/2, x/2) \\), the \\( \chi^2_k \\) distribution function. The tests check it against the
//! closed forms of the distribution function for \\( k = 2, 3, 6 \\) and against values computed
//! independently of this module.

use std::f64::consts::PI;

/// The probability inside three standard deviations of a normal distribution,
/// \\( \mathrm{erf}(3/\sqrt 2) \\) (99.7300203936740 %): what "within 3σ" means for a
/// \\( k \\)-dimensional chi-square distance.
pub const THREE_SIGMA_PROBABILITY: f64 = 0.997_300_203_936_739_8;

/// \\( \ln \Gamma(x) \\) for \\( x > 0 \\) (Lanczos, g = 7, n = 9; relative error below 1e-14).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection.
        return (PI / (PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularized lower incomplete gamma function \\( P(a, x) \\) for \\( a > 0, x \ge 0 \\):
/// the series for \\( x < a + 1 \\), the continued fraction (modified Lentz) beyond.
fn gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let lg = ln_gamma(a);
    if x < a + 1.0 {
        let (mut sum, mut term, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..10_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        sum * (-x + a * x.ln() - lg).exp()
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (-x + a * x.ln() - lg).exp() * h
    }
}

/// The \\( \chi^2_k \\) distribution function \\( P(\chi^2_k \le x) \\).
pub fn chi2_cdf(x: f64, k: u32) -> f64 {
    gamma_p(f64::from(k) / 2.0, x / 2.0)
}

/// The \\( \chi^2_k \\) quantile: the \\( x \\) with \\( P(\chi^2_k \le x) = p \\), for
/// \\( 0 < p < 1 \\), by bisection on the distribution function (monotone, so it cannot
/// fail to converge).
pub fn chi2_quantile(p: f64, k: u32) -> f64 {
    assert!(p > 0.0 && p < 1.0 && k > 0, "chi2_quantile({p}, {k})");
    let (mut lo, mut hi) = (0.0, f64::from(k).max(1.0));
    while chi2_cdf(hi, k) < p {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if chi2_cdf(mid, k) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The largest \\( d^2 \\) within 3σ of a \\( k \\)-dimensional solution: the
/// \\( \chi^2_k \\) quantile at [`THREE_SIGMA_PROBABILITY`] (20.06 for 6, 14.16 for 3).
pub fn bound_d2(k: u32) -> f64 {
    chi2_quantile(THREE_SIGMA_PROBABILITY, k)
}

/// The same bound on \\( \sigma_\text{eq} = \sqrt{d^2/k} \\) (1.83 for 6, 2.17 for 3).
pub fn bound_sigma_eq(k: u32) -> f64 {
    (bound_d2(k) / f64::from(k)).sqrt()
}

/// The value of \\( \sigma_\text{eq} \\) the model expects as the median: the median of
/// \\( \sqrt{\chi^2_k/k} \\) (0.944 for 6, 0.888 for 3).
pub fn median_sigma_eq(k: u32) -> f64 {
    (chi2_quantile(0.5, k) / f64::from(k)).sqrt()
}

/// The fraction of \\( \sigma_\text{eq} \\) the model expects at or below `s`.
pub fn expected_fraction_within(s: f64, k: u32) -> f64 {
    chi2_cdf(f64::from(k) * s * s, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distribution functions of \\( \chi^2_k \\) for small \\( k \\) in closed form, which
    /// share no code with the incomplete gamma function above.
    fn closed(x: f64, k: u32) -> f64 {
        match k {
            2 => 1.0 - (-x / 2.0).exp(),
            3 => {
                // erf(sqrt(x/2)) - sqrt(2x/pi) e^{-x/2}, erf by its Maclaurin series.
                let z = (x / 2.0).sqrt();
                let mut erf = 0.0;
                let mut term = z;
                for n in 0..200 {
                    erf += term / (2 * n + 1) as f64;
                    term *= -z * z / (n + 1) as f64;
                }
                erf *= 2.0 / PI.sqrt();
                erf - (2.0 * x / PI).sqrt() * (-x / 2.0).exp()
            }
            6 => 1.0 - (-x / 2.0).exp() * (1.0 + x / 2.0 + x * x / 8.0),
            _ => unreachable!(),
        }
    }

    #[test]
    fn the_distribution_function_equals_the_closed_forms() {
        // Deep in the tail the k = 2 and k = 6 closed forms still hold to 1e-12.
        for k in [2, 6] {
            for x in [40.0, 80.0] {
                assert!((chi2_cdf(x, k) - closed(x, k)).abs() < 1e-12, "k {k} x {x}");
            }
        }
        for k in [2, 3, 6] {
            // (The k = 3 closed form below sums an alternating series for erf, which keeps its
            // digits only for x up to about 25.)
            for x in [0.01, 0.5, 1.0, 3.0, 6.0, 14.16, 20.06] {
                let (a, b) = (chi2_cdf(x, k), closed(x, k));
                assert!((a - b).abs() < 1e-12, "k {k} x {x}: {a} vs {b}");
            }
        }
    }

    /// The 99.73 % quantiles, 20.06 for six degrees of freedom and 14.16 for three, to the digits
    /// an independent bisection on the closed forms gave (Python `math`, no scipy):
    /// 20.06208616571398 and 14.156413609126567; the median of sqrt(chi2/k) for k = 6 is
    /// 0.944115161358959, and the fraction of sigma_eq <= 1 is 0.5768099188731565.
    #[test]
    fn the_three_sigma_bound_is_the_chi_square_quantile() {
        assert!(
            (bound_d2(6) - 20.062_086_165_713_98).abs() < 1e-8,
            "{}",
            bound_d2(6)
        );
        assert!(
            (bound_d2(3) - 14.156_413_609_126_567).abs() < 1e-8,
            "{}",
            bound_d2(3)
        );
        assert!((bound_sigma_eq(6) - 1.828_573_495_274_115_7).abs() < 1e-9);
        assert!((bound_sigma_eq(3) - 2.172_280_952_474_11).abs() < 1e-8);
        assert!((median_sigma_eq(6) - 0.944_115_161_358_959).abs() < 1e-9);
        assert!((expected_fraction_within(1.0, 6) - 0.576_809_918_873_156_5).abs() < 1e-12);
        // The probability constant is erf(3/sqrt 2): the 3σ probability of a normal variable.
        let z = 3.0 / 2f64.sqrt();
        let mut erf = 0.0;
        let mut term = z;
        for n in 0..400 {
            erf += term / (2 * n + 1) as f64;
            term *= -z * z / (n + 1) as f64;
        }
        erf *= 2.0 / PI.sqrt();
        assert!((erf - THREE_SIGMA_PROBABILITY).abs() < 1e-13, "{erf}");
    }

    /// The old rule, sigma_eq <= 3, admits d^2 <= 9 k: 54 for k = 6, which is not 3σ.
    #[test]
    fn the_old_bound_of_three_sigma_eq_admitted_six_point_two_sigma() {
        let old_d2 = 9.0 * 6.0;
        assert!(old_d2 > 2.6 * bound_d2(6));
        // The chance of a 6-dimensional chi-square distance at or below 54 is within 1e-8 of one.
        assert!(1.0 - chi2_cdf(old_d2, 6) < 1e-8);
        assert!(bound_sigma_eq(6) < 2.0 && bound_sigma_eq(3) < 2.2);
    }

    #[test]
    fn the_quantile_inverts_the_distribution_function() {
        for k in [1, 2, 3, 6, 9] {
            for p in [0.01, 0.5, 0.9, THREE_SIGMA_PROBABILITY, 0.999_999] {
                let x = chi2_quantile(p, k);
                assert!((chi2_cdf(x, k) - p).abs() < 1e-12, "k {k} p {p}");
            }
        }
    }
}
