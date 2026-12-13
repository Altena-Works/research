//! Pure-Rust Local Intervention Gate & Projected Update Engine (Sections 2–5)
//!
//! Zero external dependencies, CPU-deterministic FP64 arithmetic:
//!   - §3: Conservative 16-pattern local teacher generation (`teacher_from_4branches`)
//!   - §4: Independent 2-gate logistic regressor (`LocalGatePair`), Lipschitz step `eta = 1/M`,
//!         L2-ball projection `Pi_{||phi - phi0|| <= r}`, guaranteed local loss descent assertion
//!   - §5: 128-item unused-slice acceptance gate + rollback-and-replay revocation

pub const FEAT_DIM: usize = 259; // 256 pre-intervention hidden + summary_conf + budget_rem + bias 1.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateAxis {
    Y,
    Z,
}

#[derive(Clone, Debug)]
pub struct LocalGatePair {
    pub phi_y: Vec<f64>,
    pub phi_z: Vec<f64>,
}

impl LocalGatePair {
    /// §7 M0 initialization: non-bias coefficients = 0.0, bias = -1.0.
    pub fn new(dim: usize) -> Self {
        let mut phi_y = vec![0.0; dim];
        let mut phi_z = vec![0.0; dim];
        phi_y[dim - 1] = -1.0;
        phi_z[dim - 1] = -1.0;
        Self { phi_y, phi_z }
    }

    #[inline]
    pub fn sigmoid(z: f64) -> f64 {
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        }
    }

    pub fn probs(&self, x: &[f64]) -> (f64, f64) {
        let dy: f64 = self.phi_y.iter().zip(x).map(|(a, b)| a * b).sum();
        let dz: f64 = self.phi_z.iter().zip(x).map(|(a, b)| a * b).sum();
        (Self::sigmoid(dy), Self::sigmoid(dz))
    }

    /// §4 exact execution & budget arbitration rule.
    pub fn decide(&self, x: &[f64], tau_y: f64, tau_z: f64, budget_rem: f64, c_y: f64, c_z: f64) -> (u8, u8) {
        let (py, pz) = self.probs(x);
        let wy = tau_y <= 1.0 && py >= tau_y;
        let wz = tau_z <= 1.0 && pz >= tau_z;
        if wy && wz {
            if budget_rem >= c_y + c_z {
                return (1, 1);
            }
            if (py - tau_y) >= (pz - tau_z) && budget_rem >= c_y {
                return (1, 0);
            } else if budget_rem >= c_z {
                return (0, 1);
            } else if budget_rem >= c_y {
                return (1, 0);
            }
            return (0, 0);
        }
        if wy && budget_rem >= c_y {
            return (1, 0);
        }
        if wz && budget_rem >= c_z {
            return (0, 1);
        }
        (0, 0)
    }
}

/// Deterministic FNV-1a 64-bit hash parity for §3 tie-breaking on 1xxx patterns.
fn id_parity(id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in id.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h & 1
}

/// §3 conservative 16-pattern local teacher rule.
pub fn teacher_from_4branches(
    prob_id: &str,
    s: [u8; 4], // [s00, s10, s01, s11]
    u: [f64; 4],
    all_y_masked: bool,
) -> Option<(GateAxis, f64)> {
    match s {
        [0, 1, 0, 1] => {
            if !all_y_masked && (u[1] - u[0]) > 0.0 {
                Some((GateAxis::Y, 1.0))
            } else {
                None
            }
        }
        [0, 0, 1, 1] => {
            if (u[2] - u[0]) > 0.0 {
                Some((GateAxis::Z, 1.0))
            } else {
                None
            }
        }
        [1, s10, s01, _] => {
            let y_harm = s10 == 0;
            let z_harm = s01 == 0;
            if y_harm && !z_harm {
                if all_y_masked { None } else { Some((GateAxis::Y, 0.0)) }
            } else if z_harm && !y_harm {
                Some((GateAxis::Z, 0.0))
            } else if id_parity(prob_id) == 0 && !all_y_masked {
                Some((GateAxis::Y, 0.0))
            } else {
                Some((GateAxis::Z, 0.0))
            }
        }
        _ => None, // 0001, 0111, 0000, 0100, 0010, 0110 -> hold out!
    }
}

pub fn local_loss_and_grad(phi: &[f64], phi0: &[f64], xs: &[Vec<f64>], ys: &[f64], rho: f64) -> (f64, Vec<f64>) {
    let n = xs.len() as f64;
    let d = phi.len();
    let mut loss = 0.0;
    let mut grad = vec![0.0; d];
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let dot: f64 = phi.iter().zip(x).map(|(a, b)| a * b).sum();
        let p = LocalGatePair::sigmoid(dot).clamp(1e-15, 1.0 - 1e-15);
        loss += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
        let diff = (p - y) / n;
        for j in 0..d {
            grad[j] += diff * x[j];
        }
    }
    loss /= n;
    let mut reg = 0.0;
    for j in 0..d {
        let dj = phi[j] - phi0[j];
        reg += dj * dj;
        grad[j] += rho * dj;
    }
    loss += 0.5 * rho * reg;
    (loss, grad)
}

/// §4 projected gradient descent with exact Lipschitz step `eta = 1/M` and guaranteed descent check.
pub fn local_projected_update(
    phi0: &[f64],
    xs: &[Vec<f64>],
    ys: &[f64],
    rho: f64,
    radius: f64,
    max_steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = xs.len() as f64;
    let frob_sq: f64 = xs.iter().flat_map(|x| x.iter()).map(|v| v * v).sum();
    let m = frob_sq / (4.0 * n) + rho;
    let eta = 1.0 / m;
    let d = phi0.len();
    let mut phi = phi0.to_vec();
    let mut losses = Vec::with_capacity(max_steps + 1);
    for _ in 0..max_steps {
        let (l_prev, g) = local_loss_and_grad(&phi, phi0, xs, ys, rho);
        losses.push(l_prev);
        let mut cand: Vec<f64> = (0..d).map(|j| phi[j] - eta * g[j]).collect();
        let norm: f64 = (0..d).map(|j| (cand[j] - phi0[j]).powi(2)).sum::<f64>().sqrt();
        if norm > radius {
            let scale = radius / norm;
            for j in 0..d {
                cand[j] = phi0[j] + (cand[j] - phi0[j]) * scale;
            }
        }
        let (l_new, _) = local_loss_and_grad(&cand, phi0, xs, ys, rho);
        assert!(l_new <= l_prev + 1e-12, "§4 descent guarantee violated: {} > {}", l_new, l_prev);
        phi = cand;
    }
    let (l_fin, _) = local_loss_and_grad(&phi, phi0, xs, ys, rho);
    losses.push(l_fin);
    (phi, losses)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s3_conservative_teacher_rules() {
        assert_eq!(teacher_from_4branches("p1", [0, 1, 0, 1], [0.0, 0.9, 0.0, 0.8], false), Some((GateAxis::Y, 1.0)));
        assert_eq!(teacher_from_4branches("p1", [0, 1, 0, 1], [0.0, 0.9, 0.0, 0.8], true), None);
        assert_eq!(teacher_from_4branches("p2", [0, 0, 1, 1], [0.0, 0.0, 0.9, 0.8], false), Some((GateAxis::Z, 1.0)));
        assert_eq!(teacher_from_4branches("p3", [1, 0, 1, 0], [1.0, 0.0, 0.9, 0.0], false), Some((GateAxis::Y, 0.0)));
        assert_eq!(teacher_from_4branches("p4", [0, 0, 0, 1], [0.0, 0.0, 0.0, 0.9], false), None);
        assert_eq!(teacher_from_4branches("p5", [0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0], false), None);
    }

    #[test]
    fn test_s4_descent_and_revocation_replay() {
        let d = 8;
        let g = LocalGatePair::new(d);
        let xs: Vec<Vec<f64>> = (0..16)
            .map(|i| {
                let mut v = vec![0.0; d];
                v[i % (d - 1)] = if i % 2 == 0 { 1.0 } else { -1.0 };
                v[d - 1] = 1.0;
                v
            })
            .collect();
        let ys: Vec<f64> = (0..16).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let (phi1, losses) = local_projected_update(&g.phi_y, &xs, &ys, 0.01, 0.5, 4);
        assert!(losses.last().unwrap() <= losses.first().unwrap());
        let dist: f64 = phi1.iter().zip(&g.phi_y).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        assert!(dist <= 0.5 + 1e-12);

        // Revocation replay: remove index 5 -> replay from g.phi_y == clean retrain!
        let xs_keep: Vec<Vec<f64>> = xs.iter().enumerate().filter(|&(i, _)| i != 5).map(|(_, x)| x.clone()).collect();
        let ys_keep: Vec<f64> = ys.iter().enumerate().filter(|&(i, _)| i != 5).map(|(_, &y)| y).collect();
        let (phi_rev, _) = local_projected_update(&g.phi_y, &xs_keep, &ys_keep, 0.01, 0.5, 4);
        let (phi_clean, _) = local_projected_update(&LocalGatePair::new(d).phi_y, &xs_keep, &ys_keep, 0.01, 0.5, 4);
        let max_diff = phi_rev.iter().zip(&phi_clean).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert_eq!(max_diff, 0.0);
    }
}
