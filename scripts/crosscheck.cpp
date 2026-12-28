// Zero-dependency ISO C++17 independent cross-check for PC-2092:
//   (1) T1: Quadrature of sharp spherical constant alpha_d (d=2..6)
//   (2) T2: Kernel moments & Epanechnikov efficiency ratios (d=2,3)
//   (3) T3: Bessel J_nu shells, complex tridiagonal dispersion & cutoffs k_c
//   (4) T4: vMF self-consistency roots kappa(rho) for d=2,3
//   (5) T1/T3: Nonlinear kinetic Vicsek PDE solver (local vs nonlocal R->0)
//   (6) T2: Static i.i.d. sampling empirical-field MSE on [0,1)^2 (NOT a particle SDE)
//   (7) T4/T5: Spatially homogeneous (k=0) interacting N-particle SDE on S^1 + algebraic self-interaction check
//   (8) T6: Non-smooth 1D-torus x S^1 interacting N-particle SDE vs local kinetic Vicsek PDE (Epanechnikov & uniform disk)
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror crosscheck.cpp -o crosscheck_bin
// No external libraries; deterministic fixed-seed std::mt19937_64.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// --- High-accuracy Bessel J_n(x) and I_n(x) via power series / Miller ---
double bessel_J_int(int n, double x) {
    if (x == 0.0) return (n == 0) ? 1.0 : 0.0;
    double half_x = 0.5 * x;
    double term = 1.0;
    for (int k = 1; k <= n; ++k) term *= half_x / static_cast<double>(k);
    double sum = term;
    double neg_hx2 = -half_x * half_x;
    for (int k = 1; k <= 120; ++k) {
        term *= neg_hx2 / (static_cast<double>(k) * static_cast<double>(k + n));
        sum += term;
        if (std::abs(term) <= 1e-16 * std::abs(sum)) break;
    }
    return sum;
}

double bessel_I_int(int n, double x) {
    if (x == 0.0) return (n == 0) ? 1.0 : 0.0;
    double half_x = 0.5 * x;
    double term = 1.0;
    for (int k = 1; k <= n; ++k) term *= half_x / static_cast<double>(k);
    double sum = term;
    double hx2 = half_x * half_x;
    for (int k = 1; k <= 150; ++k) {
        term *= hx2 / (static_cast<double>(k) * static_cast<double>(k + n));
        sum += term;
        if (std::abs(term) <= 1e-16 * std::abs(sum)) break;
    }
    return sum;
}

double khat_d2(int kind, double xi) {
    // 0: local (R=0), 1: gaussian, 2: epanechnikov, 3: uniform_ball
    if (kind == 0 || std::abs(xi) < 1e-14) return 1.0;
    if (kind == 1) return std::exp(-0.5 * xi * xi);
    if (kind == 2) return 8.0 * bessel_J_int(2, xi) / (xi * xi);
    return 2.0 * bessel_J_int(1, xi) / xi;
}

double simpson_integral(double (*fn)(double, int), int param, double a, double b, int n) {
    double h = (b - a) / static_cast<double>(n);
    double s = fn(a, param) + fn(b, param);
    for (int i = 1; i < n; ++i) {
        double x = a + h * static_cast<double>(i);
        s += ((i % 2 == 1) ? 4.0 : 2.0) * fn(x, param);
    }
    return s * (h / 3.0);
}

double f_num_alpha(double th, int d) { return std::cos(th) * std::pow(std::sin(th), d - 2); }
double f_den_alpha(double th, int d) { return std::pow(std::sin(th), d - 2); }

// --- Solve tridiagonal complex linear system (Thomas algorithm) ---
std::vector<std::complex<double>> solve_tridiag(
    const std::vector<std::complex<double>>& diag,
    const std::vector<std::complex<double>>& off,
    const std::vector<std::complex<double>>& rhs) {
    const int n = static_cast<int>(diag.size());
    std::vector<std::complex<double>> c(n, 0.0), d(n, 0.0), x(n, 0.0);
    c[0] = (n > 1) ? off[0] / diag[0] : std::complex<double>(0.0);
    d[0] = rhs[0] / diag[0];
    for (int i = 1; i < n; ++i) {
        std::complex<double> denom = diag[i] - off[i - 1] * c[i - 1];
        c[i] = (i < n - 1) ? off[i] / denom : std::complex<double>(0.0);
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / denom;
    }
    x[n - 1] = d[n - 1];
    for (int i = n - 2; i >= 0; --i) x[i] = d[i] - c[i] * x[i + 1];
    return x;
}

// --- Inverse iteration for leading longitudinal eigenvalue (d=2, M=16) ---
std::complex<double> d2_long_eig(double k, double rho, double R, int kind, int M = 16) {
    const int n = M + 1;
    const double kh = khat_d2(kind, R * k);
    std::vector<std::complex<double>> base_diag(n), off(n - 1);
    for (int m = 0; m < n; ++m) {
        base_diag[m] = static_cast<double>(-m * m) + ((m == 1) ? 0.5 * rho * kh : 0.0);
    }
    for (int m = 0; m < n - 1; ++m) {
        off[m] = (m == 0) ? std::complex<double>(0.0, -k / std::sqrt(2.0))
                          : std::complex<double>(0.0, -0.5 * k);
    }
    // Initial complex shift near leading longitudinal mode (-0.2 + 0.7i for k=1, rho=1.5)
    std::complex<double> shift(-0.2, 0.7 * k);
    std::vector<std::complex<double>> v(n, 0.0);
    v[0] = 1.0;
    std::complex<double> lam = shift;
    for (int iter = 0; iter < 25; ++iter) {
        std::vector<std::complex<double>> diag(n);
        for (int m = 0; m < n; ++m) diag[m] = base_diag[m] - shift;
        auto w = solve_tridiag(diag, off, v);
        // Normalize (Euclidean)
        double norm = 0.0;
        for (auto& z : w) norm += std::norm(z);
        norm = std::sqrt(norm);
        for (auto& z : w) z /= norm;
        // Complex-symmetric Rayleigh quotient: (w^T M w) / (w^T w) -> cubic convergence!
        std::complex<double> num = 0.0, den = 0.0;
        for (int m = 0; m < n; ++m) {
            std::complex<double> mw = base_diag[m] * w[m];
            if (m > 0) mw += off[m - 1] * w[m - 1];
            if (m + 1 < n) mw += off[m] * w[m + 1];
            num += w[m] * mw;
            den += w[m] * w[m];
        }
        lam = num / den;
        shift = lam;
        v = w;
    }
    return lam;
}

double shear_cf_zero(double k, double rho, double R, int kind, int M = 35) {
    double kh = khat_d2(kind, R * k);
    double tail = 0.0;
    double q = 0.25 * k * k;
    for (int m = M; m >= 2; --m) tail = q / (static_cast<double>(m * m) + tail);
    return -1.0 + 0.5 * rho * kh - tail;
}

double find_root_bisect(double a, double b, double rho, double R, int kind) {
    double fa = shear_cf_zero(a, rho, R, kind);
    for (int i = 0; i < 90; ++i) {
        double m = 0.5 * (a + b);
        double fm = shear_cf_zero(m, rho, R, kind);
        if (fa * fm <= 0.0) {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    return 0.5 * (a + b);
}

// --- Deterministic 1D-space x S^1-angle nonlinear kinetic Vicsek PDE solver ---
// Solves: d_t f + cos(th) d_x f + d_th( (J_y*cos(th) - J_x*sin(th)) f ) = d_th^2 f
// where J_R = K_R * J[f] on x in [0, 2*pi) with exact spatial Fourier convolution!
// Uses RK4 in time with spatial DFT (Nx=32) and angular Fourier modes (N_th=24 collocation -> spectral d_th).
struct PdeResult {
    std::vector<double> f; // Nx * Nth
    double max_f;
    double min_f;
    double mass;
};

double kernel_hat_1d(int kind, double R, int k_int) {
    if (k_int == 0 || kind == 0 || R == 0.0) return 1.0;
    double xi = R * static_cast<double>(std::abs(k_int));
    if (kind == 1) return std::exp(-0.5 * xi * xi);
    if (kind == 2) return 8.0 * bessel_J_int(2, xi) / (xi * xi);
    // 1D uniform box indicator on [-R, R]: sinc(R*k) = sin(xi)/xi (non-smooth!)
    // Use 2D radial uniform disk factor 2 J_1(xi)/xi to match our 2D plane-wave slice!
    return 2.0 * bessel_J_int(1, xi) / xi;
}

void pde_rhs(const std::vector<double>& f, int Nx, int Nth, int kind, double R, std::vector<double>& df) {
    // 1. Compute J_x(x), J_y(x) = (1/Nth) sum_j (cos th_j, sin th_j) f(x, th_j)
    std::vector<double> Jx(Nx, 0.0), Jy(Nx, 0.0);
    std::vector<double> cth(Nth), sth(Nth);
    for (int j = 0; j < Nth; ++j) {
        double th = 2.0 * kPi * j / Nth;
        cth[j] = std::cos(th);
        sth[j] = std::sin(th);
    }
    for (int ix = 0; ix < Nx; ++ix) {
        double sx = 0.0, sy = 0.0;
        for (int j = 0; j < Nth; ++j) {
            double fv = f[ix * Nth + j];
            sx += cth[j] * fv;
            sy += sth[j] * fv;
        }
        Jx[ix] = sx / Nth;
        Jy[ix] = sy / Nth;
    }
    // 2. Spatial convolution J_R = K_R * J via exact DFT (Nx=32 -> tiny)
    std::vector<double> JRx(Nx, 0.0), JRy(Nx, 0.0);
    if (kind == 0 || R == 0.0) {
        JRx = Jx;
        JRy = Jy;
    } else {
        int Kmax = Nx / 2;
        std::vector<std::complex<double>> hx(Kmax + 1, 0.0), hy(Kmax + 1, 0.0);
        for (int k = 0; k <= Kmax; ++k) {
            std::complex<double> ax = 0.0, ay = 0.0;
            for (int ix = 0; ix < Nx; ++ix) {
                double ph = -2.0 * kPi * k * ix / Nx;
                std::complex<double> e(std::cos(ph), std::sin(ph));
                ax += Jx[ix] * e;
                ay += Jy[ix] * e;
            }
            double kh = kernel_hat_1d(kind, R, k);
            hx[k] = (ax / static_cast<double>(Nx)) * kh;
            hy[k] = (ay / static_cast<double>(Nx)) * kh;
        }
        for (int ix = 0; ix < Nx; ++ix) {
            double vx = hx[0].real(), vy = hy[0].real();
            for (int k = 1; k < Kmax; ++k) {
                double ph = 2.0 * kPi * k * ix / Nx;
                std::complex<double> e(std::cos(ph), std::sin(ph));
                vx += 2.0 * (hx[k] * e).real();
                vy += 2.0 * (hy[k] * e).real();
            }
            double nyq = (ix % 2 == 0) ? 1.0 : -1.0;
            vx += hx[Kmax].real() * nyq;
            vy += hy[Kmax].real() * nyq;
            JRx[ix] = vx;
            JRy[ix] = vy;
        }
    }
    // 3. Spatial derivative -cos(th) d_x f via exact DFT for each angle j
    df.assign(Nx * Nth, 0.0);
    int Kmax = Nx / 2;
    for (int j = 0; j < Nth; ++j) {
        std::vector<std::complex<double>> fk(Kmax + 1, 0.0);
        for (int k = 0; k < Kmax; ++k) {
            std::complex<double> a = 0.0;
            for (int ix = 0; ix < Nx; ++ix) {
                double ph = -2.0 * kPi * k * ix / Nx;
                a += f[ix * Nth + j] * std::complex<double>(std::cos(ph), std::sin(ph));
            }
            fk[k] = a / static_cast<double>(Nx);
        }
        for (int ix = 0; ix < Nx; ++ix) {
            double fx = 0.0;
            for (int k = 1; k < Kmax; ++k) {
                double ph = 2.0 * kPi * k * ix / Nx;
                std::complex<double> dfk = std::complex<double>(0.0, static_cast<double>(k)) * fk[k];
                fx += 2.0 * (dfk * std::complex<double>(std::cos(ph), std::sin(ph))).real();
            }
            df[ix * Nth + j] -= cth[j] * fx;
        }
    }
    // 4. Angular operators: d_th^2 f - d_th( (JRy*cos - JRx*sin) * f ) via spectral DFT in theta
    int Mmax = Nth / 2;
    for (int ix = 0; ix < Nx; ++ix) {
        std::vector<std::complex<double>> ak(Mmax + 1, 0.0), bk(Mmax + 1, 0.0);
        for (int m = 0; m < Mmax; ++m) {
            std::complex<double> a = 0.0, b = 0.0;
            for (int j = 0; j < Nth; ++j) {
                double ph = -2.0 * kPi * m * j / Nth;
                std::complex<double> e(std::cos(ph), std::sin(ph));
                double fv = f[ix * Nth + j];
                double drift = JRy[ix] * cth[j] - JRx[ix] * sth[j];
                a += fv * e;
                b += (drift * fv) * e;
            }
            ak[m] = a / static_cast<double>(Nth);
            bk[m] = b / static_cast<double>(Nth);
        }
        for (int j = 0; j < Nth; ++j) {
            double lap = 0.0, adv = 0.0;
            for (int m = 1; m < Mmax; ++m) {
                double ph = 2.0 * kPi * m * j / Nth;
                std::complex<double> e(std::cos(ph), std::sin(ph));
                lap += 2.0 * (static_cast<double>(-m * m) * ak[m] * e).real();
                adv += 2.0 * (std::complex<double>(0.0, static_cast<double>(m)) * bk[m] * e).real();
            }
            df[ix * Nth + j] += lap - adv;
        }
    }
}

PdeResult run_pde(int kind, double R, double T = 0.25, int steps = 100) {
    const int Nx = 32, Nth = 16;
    std::vector<double> f(Nx * Nth);
    for (int ix = 0; ix < Nx; ++ix) {
        double x = 2.0 * kPi * ix / Nx;
        for (int j = 0; j < Nth; ++j) {
            double th = 2.0 * kPi * j / Nth;
            f[ix * Nth + j] = 1.0 + 0.25 * std::cos(x) + 0.20 * std::cos(x) * std::cos(th);
        }
    }
    double dt = T / steps;
    std::vector<double> k1, k2, k3, k4, tmp(Nx * Nth);
    for (int s = 0; s < steps; ++s) {
        pde_rhs(f, Nx, Nth, kind, R, k1);
        for (size_t i = 0; i < f.size(); ++i) tmp[i] = f[i] + 0.5 * dt * k1[i];
        pde_rhs(tmp, Nx, Nth, kind, R, k2);
        for (size_t i = 0; i < f.size(); ++i) tmp[i] = f[i] + 0.5 * dt * k2[i];
        pde_rhs(tmp, Nx, Nth, kind, R, k3);
        for (size_t i = 0; i < f.size(); ++i) tmp[i] = f[i] + dt * k3[i];
        pde_rhs(tmp, Nx, Nth, kind, R, k4);
        for (size_t i = 0; i < f.size(); ++i) {
            f[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    double mx = f[0], mn = f[0], mass = 0.0;
    for (double v : f) {
        mx = std::max(mx, v);
        mn = std::min(mn, v);
        mass += v;
    }
    mass /= static_cast<double>(Nx * Nth);
    return {f, mx, mn, mass};
}

double linf_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// --- Microscopic kernel evaluation on unit torus [0,1)^2 ---
double wrap_dist2(double x1, double y1, double x2, double y2) {
    double dx = std::abs(x1 - x2);
    if (dx > 0.5) dx = 1.0 - dx;
    double dy = std::abs(y1 - y2);
    if (dy > 0.5) dy = 1.0 - dy;
    return dx * dx + dy * dy;
}

double eval_kernel_2d(int kind, double R, double r2) {
    double u2 = r2 / (R * R);
    if (kind == 1) {
        // Gaussian sigma = R (truncated beyond 6R negligible < 1e-8)
        return (1.0 / (2.0 * kPi * R * R)) * std::exp(-0.5 * u2);
    }
    if (kind == 2) {
        // Epanechnikov support r <= R
        return (u2 < 1.0) ? (2.0 / (kPi * R * R)) * (1.0 - u2) : 0.0;
    }
    // Uniform disk support r <= R
    return (u2 <= 1.0) ? (1.0 / (kPi * R * R)) : 0.0;
}

// Empirical AMISE of J_R^N(x) on [0,1)^2 with rho(x) = 1 + 0.35 cos(2*pi*x) and J_x = 0.4 cos(2*pi*x)
double simulate_field_mse(int kind, int N, double R, int trials, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const int ngrid = 8; // 8x8 = 64 eval points on [0,1)^2
    double tot_mse = 0.0;
    std::vector<double> px(N), py(N), vx(N), vy(N);
    for (int tr = 0; tr < trials; ++tr) {
        for (int i = 0; i < N; ++i) {
            // Rejection sample x from rho(x) = 1 + 0.35 cos(2*pi*x) (max 1.35)
            double x, y;
            while (true) {
                x = U(rng);
                y = U(rng);
                if (1.35 * U(rng) <= 1.0 + 0.35 * std::cos(2.0 * kPi * x)) break;
            }
            // Given x, sample V_x = cos(th) with E[cos th | x] = 0.4*cos(2*pi*x)/(1 + 0.35*cos(2*pi*x))
            double mean_c = 0.4 * std::cos(2.0 * kPi * x) / (1.0 + 0.35 * std::cos(2.0 * kPi * x));
            double th;
            while (true) {
                th = 2.0 * kPi * U(rng);
                if (2.0 * U(rng) <= 1.0 + 2.0 * mean_c * std::cos(th)) break;
            }
            px[i] = x;
            py[i] = y;
            vx[i] = std::cos(th);
            vy[i] = std::sin(th);
        }
        double err2 = 0.0;
        for (int gx = 0; gx < ngrid; ++gx) {
            double ex = (gx + 0.5) / ngrid;
            for (int gy = 0; gy < ngrid; ++gy) {
                double ey = (gy + 0.5) / ngrid;
                double jx_est = 0.0, jy_est = 0.0;
                for (int i = 0; i < N; ++i) {
                    double w = eval_kernel_2d(kind, R, wrap_dist2(ex, ey, px[i], py[i]));
                    jx_est += w * vx[i];
                    jy_est += w * vy[i];
                }
                jx_est /= static_cast<double>(N);
                jy_est /= static_cast<double>(N);
                double jx_true = 0.4 * std::cos(2.0 * kPi * ex);
                err2 += (jx_est - jx_true) * (jx_est - jx_true) + jy_est * jy_est;
            }
        }
        tot_mse += err2 / static_cast<double>(ngrid * ngrid);
    }
    return tot_mse / static_cast<double>(trials);
}

// Finite-N subcritical polar variance for spatially homogeneous (k=0) SDE on S^1 (exact angle-coord EM):
// d theta_k = (rho/N) sum_i sin(theta_i - theta_k) dt + sqrt(2) dW_k
// Linearized / N->inf limit: N * E[|V_bar|^2] -> 2 / (2 - rho) (NOT exact at finite N for rho > 0;
// at N=1 it equals 1 identically, and at N=2 it equals 1 + I_1(rho/2)/I_0(rho/2)).
double simulate_polar_var(double rho, int N, int steps, int burn, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 2.0 * kPi);
    std::normal_distribution<double> Z(0.0, 1.0);
    std::vector<double> th(N);
    for (int i = 0; i < N; ++i) th[i] = U(rng);
    const double dt = 0.02;
    const double sq2dt = std::sqrt(2.0 * dt);
    double sum_v2 = 0.0;
    int cnt = 0;
    for (int s = 0; s < steps; ++s) {
        double cx = 0.0, sy = 0.0;
        for (int i = 0; i < N; ++i) {
            cx += std::cos(th[i]);
            sy += std::sin(th[i]);
        }
        double bx = cx / N, by = sy / N;
        if (s >= burn) {
            sum_v2 += (bx * bx + by * by);
            ++cnt;
        }
        for (int i = 0; i < N; ++i) {
            double c = std::cos(th[i]), sn = std::sin(th[i]);
            double drift = rho * (by * c - bx * sn);
            th[i] += drift * dt + sq2dt * Z(rng);
        }
    }
    return N * (sum_v2 / static_cast<double>(cnt));
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(14);

    // 1. T1: alpha_d quadrature (d=2..6)
    for (int d = 2; d <= 6; ++d) {
        double num = simpson_integral(f_num_alpha, d, 0.0, 0.5 * kPi, 2000);
        double den = 2.0 * simpson_integral(f_den_alpha, d, 0.0, 0.5 * kPi, 2000);
        double ad = num / den;
        std::cout << "T1_alpha_d" << d << "=" << ad << "\n";
    }

    // 2. T2: Epanechnikov vs ball vs Gaussian efficiency in d=2,3 via exact analytic ratios
    //    Check radial 1D quadrature for d=2: ||K_E||_2^2, mu_2
    double l2_e2 = 0.0, mu2_e2 = 0.0, l2_b2 = 0.0, mu2_b2 = 0.0;
    const int nq = 4000;
    for (int i = 0; i < nq; ++i) {
        double r = (i + 0.5) / nq;
        double dr = 1.0 / nq;
        double w = 2.0 * kPi * r * dr;
        double ke = (2.0 / kPi) * (1.0 - r * r);
        double kb = 1.0 / kPi;
        l2_e2 += w * ke * ke;
        mu2_e2 += w * ke * (0.5 * r * r);
        l2_b2 += w * kb * kb;
        mu2_b2 += w * kb * (0.5 * r * r);
    }
    double eta_b2 = std::pow((l2_b2 * l2_b2 * l2_b2 * l2_b2 * std::pow(mu2_b2, 4.0)) /
                                 (l2_e2 * l2_e2 * l2_e2 * l2_e2 * std::pow(mu2_e2, 4.0)),
                             1.0 / 6.0);
    double l2_g2 = 1.0 / (4.0 * kPi);
    double eta_g2 = std::pow((std::pow(l2_g2, 4.0) * 1.0) /
                                 (std::pow(l2_e2, 4.0) * std::pow(mu2_e2, 4.0)),
                             1.0 / 6.0);
    std::cout << "T2_d2_eta_ball=" << eta_b2 << "\n";
    std::cout << "T2_d2_eta_gauss=" << eta_g2 << "\n";

    // 3. T3: Bessel negative minima & dispersion & supercritical cutoffs
    auto min_khat = [](int kind, double a, double b) {
        // Golden section search for minimum
        const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
        double c = b - gr * (b - a), d = a + gr * (b - a);
        double fc = khat_d2(kind, c), fd = khat_d2(kind, d);
        for (int i = 0; i < 90; ++i) {
            if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = khat_d2(kind, c); }
            else { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = khat_d2(kind, d); }
        }
        double xm = 0.5 * (a + b);
        return std::pair<double, double>{xm, khat_d2(kind, xm)};
    };
    auto mb = min_khat(3, 4.5, 6.0);
    auto me = min_khat(2, 5.5, 7.5);
    std::cout << "T3_d2_ball_min_xi=" << mb.first << "\n";
    std::cout << "T3_d2_ball_min_val=" << mb.second << "\n";
    std::cout << "T3_d2_epan_min_xi=" << me.first << "\n";
    std::cout << "T3_d2_epan_min_val=" << me.second << "\n";

    // Subcritical leading eigenvalues at k=1, rho=1.5
    std::cout << "T3_lam_local=" << d2_long_eig(1.0, 1.5, 0.0, 0).real() << "\n";
    std::cout << "T3_lam_R0p5_gauss=" << d2_long_eig(1.0, 1.5, 0.5, 1).real() << "\n";
    std::cout << "T3_lam_R0p5_epan=" << d2_long_eig(1.0, 1.5, 0.5, 2).real() << "\n";
    std::cout << "T3_lam_R0p5_ball=" << d2_long_eig(1.0, 1.5, 0.5, 3).real() << "\n";

    // Supercritical cutoffs at rho=3.0 (verified brackets spanning sign change)
    std::cout << "T3_kc_local=" << find_root_bisect(2.5, 3.5, 3.0, 0.0, 0) << "\n";
    std::cout << "T3_kc_R0p5_gauss=" << find_root_bisect(1.0, 2.0, 3.0, 0.5, 1) << "\n";
    std::cout << "T3_kc_R0p5_epan=" << find_root_bisect(2.0, 3.0, 3.0, 0.5, 2) << "\n";
    std::cout << "T3_kc_R0p5_ball=" << find_root_bisect(1.8, 2.8, 3.0, 0.5, 3) << "\n";

    // 4. T4: vMF roots for d=2 (I_1/I_0 = k/rho) and d=3 (coth(k)-1/k = k/rho) at rho/d = 1.5
    auto vmf_root = [](int d, double rho) {
        double a = 0.1, b = 10.0;
        for (int i = 0; i < 90; ++i) {
            double m = 0.5 * (a + b);
            double fm = (d == 2 ? bessel_I_int(1, m) / bessel_I_int(0, m) : (std::cosh(m) / std::sinh(m) - 1.0 / m)) - m / rho;
            if (fm > 0.0) a = m; else b = m;
        }
        return 0.5 * (a + b);
    };
    std::cout << "T4_vmf_d2_rho3=" << vmf_root(2, 3.0) << "\n";
    std::cout << "T4_vmf_d3_rho4p5=" << vmf_root(3, 4.5) << "\n";

    // 5. PDE nonlocal-to-local R->0 convergence rate (Gaussian, Epanechnikov, AND discontinuous disk!)
    auto p_loc = run_pde(0, 0.0, 0.25, 100);
    double m0_init = 1.0;
    double alpha2 = 1.0 / kPi;
    double f0_max = 1.45;
    double env_T025 = 1.0 / (1.0 / f0_max - alpha2 * 0.25);
    std::cout << std::setprecision(10);
    std::cout << "PDE_local_mass_err=" << std::abs(p_loc.mass - m0_init) << "\n";
    std::cout << "PDE_local_min_f=" << p_loc.min_f << "\n";
    std::cout << "PDE_local_max_f=" << p_loc.max_f << "\n";
    std::cout << "PDE_T1_envelope_T0p25=" << env_T025 << "\n";
    for (int kind = 1; kind <= 3; ++kind) {
        std::string kn = (kind == 1) ? "gauss" : ((kind == 2) ? "epan" : "ball");
        auto p1 = run_pde(kind, 0.20, 0.25, 100);
        auto p2 = run_pde(kind, 0.10, 0.25, 100);
        double e1 = linf_diff(p1.f, p_loc.f);
        double e2 = linf_diff(p2.f, p_loc.f);
        std::cout << "PDE_" << kn << "_err_R0p2=" << e1 << "\n";
        std::cout << "PDE_" << kn << "_err_R0p1=" << e2 << "\n";
        std::cout << "PDE_" << kn << "_rate_ratio=" << (e1 / e2) << "\n";
    }

    // 6. Algebraic self-interaction check, static i.i.d. empirical-field sampling, and k=0 S^1 particle SDE
    // 6a. Algebraic self-interaction exact zero check: sin(theta_0 - theta_0) == 0
    double th_self[3] = {0.3, 1.1, 2.5};
    double d_incl = 0.0, d_excl = 0.0;
    for (int i = 0; i < 3; ++i) {
        d_incl += std::sin(th_self[i] - th_self[0]);
        if (i != 0) d_excl += std::sin(th_self[i] - th_self[0]);
    }
    std::cout << "ALG_self_interaction_diff=" << std::abs(d_incl - d_excl) << "\n";

    // 6b. Static i.i.d. sampling (NOT a particle SDE): fixed m_N = N*R^2 = 8 (Epanechnikov, kind=2, R = sqrt(8/N))
    double mse_sub_200 = simulate_field_mse(2, 200, std::sqrt(8.0 / 200.0), 16, 2092001ULL);
    double mse_sub_800 = simulate_field_mse(2, 800, std::sqrt(8.0 / 800.0), 12, 2092002ULL);
    std::cout << "IID_fixed_m8_N200_mse=" << mse_sub_200 << "\n";
    std::cout << "IID_fixed_m8_N800_mse=" << mse_sub_800 << "\n";

    // 6c. Static i.i.d. sampling (NOT a particle SDE): optimal scaling R* = c * N^{-1/6} for Epanechnikov (c=0.45): N=400 vs N=3200
    double mse_opt_400 = simulate_field_mse(2, 400, 0.45 * std::pow(400.0, -1.0 / 6.0), 24, 2092011ULL);
    double mse_opt_3200 = simulate_field_mse(2, 3200, 0.45 * std::pow(3200.0, -1.0 / 6.0), 12, 2092012ULL);
    std::cout << "IID_opt_epan_N400_mse=" << mse_opt_400 << "\n";
    std::cout << "IID_opt_epan_N3200_mse=" << mse_opt_3200 << "\n";
    std::cout << "IID_opt_epan_decay_ratio=" << (mse_opt_400 / mse_opt_3200) << "\n";

    // 6d. Spatially homogeneous (k=0) interacting N-particle SDE on S^1:
    //     First verify exact small-N values at d=2, rho=1.0 (NOT equal to linearized limit 2.0!):
    double emp_n1 = simulate_polar_var(1.0, 1, 10000, 1000, 2092091ULL);
    double emp_n2 = simulate_polar_var(1.0, 2, 200000, 2000, 2092092ULL);
    double gibbs_n2 = 1.0 + bessel_I_int(1, 0.5) / bessel_I_int(0, 0.5);
    std::cout << "SDE_polar_var_N1_rho10_emp=" << emp_n1 << "\n";
    std::cout << "SDE_polar_var_N2_rho10_emp=" << emp_n2 << "\n";
    std::cout << "SDE_polar_var_N2_rho10_gibbs=" << gibbs_n2 << "\n";

    //     Next N=256 sweep vs linearized N->inf limit 2/(2-rho) (finite-N Gibbs values checked in check_all.py)
    double rhos[4] = {0.0, 0.5, 1.0, 1.5};
    for (int i = 0; i < 4; ++i) {
        double emp = simulate_polar_var(rhos[i], 256, 30000, 2000, 2092100ULL + i);
        double lin_lim = 2.0 / (2.0 - rhos[i]);
        std::cout << "SDE_polar_var_rho" << static_cast<int>(rhos[i] * 10) << "_emp=" << emp << "\n";
        std::cout << "SDE_polar_var_rho" << static_cast<int>(rhos[i] * 10) << "_lin_limit=" << lin_lim << "\n";
    }

    // 7. T6: Spatially inhomogeneous interacting N-particle Vicsek SDE on T^1 x S^1 (periodic [0, 2*pi))
    //    vs local kinetic Vicsek PDE run_pde(0, 0.0, T=0.25) for NON-SMOOTH compactly supported kernels:
    //      kind=2: 1D Epanechnikov K_E(y) = (3/4)*(1 - y^2)_+  (Lipschitz, not C^1)
    //      kind=3: 1D uniform box K_B(y) = (1/2)*1_{|y| <= 1}  (discontinuous!)
    //    Initial datum f_0(x, th) = 1 + 0.25*cos(x) + 0.20*cos(x)*cos(th) (normalized on [0,2*pi)^2 -> mass 1),
    //    R_N = 0.8 * N^{-1/5} (AMISE-optimal d=1 exponent, so N*R_N = 0.8*N^{4/5} -> inf!).
    //    Compare first spatial-Fourier flux mode E[cos(X_i) cos(th_i)] and E[cos(X_i)] against local PDE!
    auto eval_1d_nonsmooth = [](int kind, double R, double dx) {
        double u = std::abs(dx) / R;
        if (u >= 1.0) return 0.0;
        if (kind == 2) return (0.75 / R) * (1.0 - u * u); // 1D Epanechnikov, int = 1
        return 0.5 / R;                                   // 1D uniform box, int = 1
    };
    auto pde_local_t6 = run_pde(0, 0.0, 0.25, 100);
    double pde_c10 = 0.0, pde_c11 = 0.0;
    for (int ix = 0; ix < 32; ++ix) {
        double x = 2.0 * kPi * ix / 32.0;
        for (int j = 0; j < 16; ++j) {
            double th = 2.0 * kPi * j / 16.0;
            double fv = pde_local_t6.f[ix * 16 + j] / 512.0;
            pde_c10 += fv * std::cos(x);
            pde_c11 += fv * std::cos(x) * std::cos(th);
        }
    }
    std::cout << "T6_PDE_local_cosX=" << pde_c10 << "\n";
    std::cout << "T6_PDE_local_cosXcosTh=" << pde_c11 << "\n";
    auto run_t6_particle_vs_pde = [&](int kind, int N, int trials, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::normal_distribution<double> Z(0.0, 1.0);
        const double R = 0.8 * std::pow(static_cast<double>(N), -0.2);
        const double T = 0.25;
        const int steps = 25;
        const double dt = T / steps;
        const double sq2dt = std::sqrt(2.0 * dt);
        double sum_c10 = 0.0, sum_c11 = 0.0;
        std::vector<double> x(N), th(N), cth(N), sth(N), jx(N), jy(N);
        for (int tr = 0; tr < trials; ++tr) {
            // Rejection sample i.i.d. from f_0(x, th) = 1 + 0.25*cos(x) + 0.20*cos(x)*cos(th) (max = 1.45)
            for (int i = 0; i < N; ++i) {
                while (true) {
                    double xi = 2.0 * kPi * U(rng);
                    double ti = 2.0 * kPi * U(rng);
                    if (1.45 * U(rng) <= 1.0 + 0.25 * std::cos(xi) + 0.20 * std::cos(xi) * std::cos(ti)) {
                        x[i] = xi;
                        th[i] = ti;
                        break;
                    }
                }
            }
            for (int s = 0; s < steps; ++s) {
                for (int i = 0; i < N; ++i) {
                    cth[i] = std::cos(th[i]);
                    sth[i] = std::sin(th[i]);
                    jx[i] = 0.0;
                    jy[i] = 0.0;
                }
                for (int i = 0; i < N; ++i) {
                    double sxi = 0.0, syi = 0.0;
                    for (int j = 0; j < N; ++j) {
                        if (j == i) continue; // exact zero self-term
                        double d = std::abs(x[i] - x[j]);
                        if (d > kPi) d = 2.0 * kPi - d;
                        if (d < R) {
                            double w = eval_1d_nonsmooth(kind, R, d);
                            sxi += w * cth[j];
                            syi += w * sth[j];
                        }
                    }
                    // Density normalization: f_0 integrates to 2*pi on [0, 2*pi), so 1/N * sum K_R(x-X_j) V_j estimates J/(2*pi)!
                    // Multiply by 2*pi to match PDE convention int_{S^1} f dv = 1 + 0.25 cos(x).
                    jx[i] = (2.0 * kPi / static_cast<double>(N)) * sxi;
                    jy[i] = (2.0 * kPi / static_cast<double>(N)) * syi;
                }
                for (int i = 0; i < N; ++i) {
                    double drift = jy[i] * cth[i] - jx[i] * sth[i];
                    x[i] += cth[i] * dt;
                    if (x[i] >= 2.0 * kPi) x[i] -= 2.0 * kPi;
                    if (x[i] < 0.0) x[i] += 2.0 * kPi;
                    th[i] += drift * dt + sq2dt * Z(rng);
                }
            }
            double sc10 = 0.0, sc11 = 0.0;
            for (int i = 0; i < N; ++i) {
                double cx = std::cos(x[i]);
                sc10 += cx;
                sc11 += cx * std::cos(th[i]);
            }
            sum_c10 += sc10 / static_cast<double>(N);
            sum_c11 += sc11 / static_cast<double>(N);
        }
        double e10 = sum_c10 / static_cast<double>(trials);
        double e11 = sum_c11 / static_cast<double>(trials);
        return std::pair<double, double>{e10, e11};
    };
    auto t6_ep = run_t6_particle_vs_pde(2, 512, 32, 2092601ULL);
    auto t6_bx = run_t6_particle_vs_pde(3, 512, 32, 2092602ULL);
    std::cout << "T6_SDE_epan_N512_cosX=" << t6_ep.first << "\n";
    std::cout << "T6_SDE_epan_N512_cosXcosTh=" << t6_ep.second << "\n";
    std::cout << "T6_SDE_box_N512_cosX=" << t6_bx.first << "\n";
    std::cout << "T6_SDE_box_N512_cosXcosTh=" << t6_bx.second << "\n";
    return 0;
}
