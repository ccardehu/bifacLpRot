#include <RcppArmadillo.h>

// [[Rcpp::depends(RcppArmadillo)]]

using namespace Rcpp;
using namespace arma;

// Non-smooth part of the Augmented Lagrangian
double Qp(arma::mat& B, double p) {
    return arma::accu(arma::pow(arma::abs(B.cols(1, B.n_cols - 1)), p));
}

// Smooth part of the Augmented Lagrangian
double obj2(arma::mat& B, arma::mat& R, arma::mat& L,
            const arma::mat& AAt, double rho1) {

    arma::mat Phi = R * R.t();
    arma::mat resid = AAt - B * Phi * B.t();
    // arma::mat tmp1 = L.t() * resid;

    double term1 = 0.5 * rho1 * arma::accu(arma::square(resid));
    double term2 = arma::accu(L % resid);

    return term1 + term2 ;
}

arma::mat gradB(arma::mat& B, arma::mat& R, arma::mat& L,
                const arma::mat& AAt, double rho1){
    // if (arma::abs(B).max() > 1e10) {
    //     Rcpp::stop("B update diverged. Reduce penalty (rho) or step size (t)");
    // }
    arma::mat Phi = R*R.t();
    arma::mat BP = B*Phi;
    arma::mat dB = -2.0 * rho1 * (AAt - BP*B.t())*BP - 2.0*L*BP ;
    if(!dB.is_finite()){
        Rcpp::stop("Non-finite gradient: dB");
    }
    return(dB);
}

// arma::vec hessB(arma::mat& B, arma::mat& R, arma::mat& L,
//                 const arma::mat& AAt, const arma::mat& Kpq, double rho) {
//
//     arma::mat Phi = R*R.t();
//     arma::mat BP = B*Phi;
//     arma::vec d1 = arma::diagvec(rho * (BP * B.t() - AAt) - L);
//     arma::vec M1 = 2.0 * arma::repmat(d1, R.n_rows, 1);
//     arma::vec d2 = arma::diagvec(BP.t() * BP);
//     arma::vec M2 = 2.0 * rho * arma::repelem(d2, B.n_rows, 1);
//     arma::vec M3 = 2.0 * rho * arma::diagvec(arma::kron(BP.t(), BP) * Kpq);
//     arma::vec dB2 = M1 + M2 + M3;
//     if(!dB2.is_finite()){
//         Rcpp::stop("Non-finite gradient: dB");
//     }
//     return (dB2);
// }

arma::mat gradR(arma::mat& B, arma::mat& R, arma::mat& L,
                const arma::mat& AAt, double rho) {

    arma::mat Phi = R*R.t();
    arma::mat BtLB = B.t()*L*B;
    arma::mat BP = B*Phi;
    arma::mat Bt = B.t();
    arma::mat dR = -2.0 * rho * Bt*(AAt - BP*Bt)*B*R - 2.0 * BtLB*R;
    dR = arma::trimatl(dR);
    dR.row(0).zeros();
    dR.col(0).zeros();
    if (!dR.is_finite()) {
        Rcpp::stop("Non-finite gradient: dR");
    }
    return (dR);
}

// arma::mat prox_LpZero(arma::mat X, arma::vec lambda) {
//     arma::mat lam_mat = arma::reshape(lambda, X.n_rows, X.n_cols);
//     arma::mat tau_mat = arma::square(2.0*lam_mat);
//     arma::mat fix_mat = arma::conv_to<arma::mat>::from(arma::abs(X) > tau_mat);
//     return X % fix_mat;
// }

arma::mat prox_LpOne(arma::mat X, arma::vec lambda) {
    arma::mat lam_mat = arma::reshape(lambda, X.n_rows, X.n_cols);
    return arma::sign(X) % arma::clamp(arma::abs(X) - lam_mat, 0.0, arma::datum::inf);
}

arma::mat prox_LpOneHalf(arma::mat X, arma::vec lambda){
    arma::mat lam_mat = arma::reshape(lambda, X.n_rows, X.n_cols);
    arma::mat tau_mat = 1.5*arma::pow(lam_mat,2.0/3.0);
    arma::mat fix_mat = arma::conv_to<arma::mat>::from(arma::abs(X) > tau_mat);
    arma::mat X_safe = arma::abs(X) + (1.0 - fix_mat);

    arma::mat arg_mat = -(3.0 * std::sqrt(3.0) / 4.0) * lam_mat % arma::pow(X_safe, -1.5);
    arg_mat = arma::clamp(arg_mat, -1.0, 1.0);
    arma::mat out = (2.0 / 3.0) * X % (1.0 + arma::cos((2.0 / 3.0) * arma::acos(arg_mat)));
    return out % fix_mat;

}

arma::mat prox_LpTwoThirds(arma::mat X, arma::vec lambda){
    arma::mat lam_mat = arma::reshape(lambda, X.n_rows, X.n_cols);
    arma::mat tau_mat = 2.0 * arma::pow((2.0 / 3.0) * lam_mat, 0.75);
    arma::mat fix_mat = arma::conv_to<arma::mat>::from(arma::abs(X) > tau_mat);
    arma::mat X_safe = arma::abs(X) + (1.0 - fix_mat);

    arma::mat X2 = arma::square(X_safe);
    arma::mat X4 = arma::square(X2);
    arma::mat lam_mat3 = arma::pow(lam_mat, 3.0);

    arma::mat tmp1 = arma::clamp(X4 / 256.0 - 8.0 / 729.0 * lam_mat3, 0.0, arma::datum::inf);
    tmp1 = arma::sqrt(tmp1);

    // arma::pow(x,e) fails when x < 0 and e fractional, split into sign and value
    arma::mat tmp2p = X2 / 16.0 + tmp1;
    arma::mat tmp2m = X2 / 16.0 - tmp1;
    arma::mat t = arma::sign(tmp2p) % arma::pow(arma::abs(tmp2p), 1.0 / 3.0)
        + arma::sign(tmp2m) % arma::pow(arma::abs(tmp2m), 1.0 / 3.0);

    arma::mat sqr2t = arma::sqrt(2.0 * t);
    arma::mat sqr2t_safe = sqr2t + (1.0 - fix_mat); // guard division

    arma::mat inner = arma::clamp(2.0 * X_safe / sqr2t_safe - 2.0 * t,
                                  0.0, arma::datum::inf);
    arma::mat val = sqr2t + arma::sqrt(inner);
    arma::mat out = arma::sign(X) % arma::pow(val, 3.0) / 8.0;

    return out % fix_mat;
}

// Proximal operator of x -> sum_k C_k |x_k|^p, 0 < p < 1, element-wise.
// Bisection method of Liu & Lin (2024, J. Comput. Appl. Math. 447, 115897), Algorithm 1.
// lambda holds C_k in the column-major order of X.
// At |x_k| == tau_bar the prox is the set {0, sign(x_k) * rho}; this returns 0.
arma::mat prox_LpGeneral(const arma::mat& X, const arma::vec& lambda,
                         double p, double eps = 1e-6) {
    if (!(p > 0.0 && p < 1.0)) Rcpp::stop("prox_LpGeneral: requires 0 < p < 1.");
    if (lambda.n_elem != X.n_elem) Rcpp::stop("prox_LpGeneral: lambda needs one value per element of X.");
    if (!(eps > 0.0)) Rcpp::stop("prox_LpGeneral: eps must be positive.");

    const double e = 1.0 / (2.0 - p);
    arma::mat out(arma::size(X), arma::fill::zeros);

    // 1. Threshold, eq. (2.5): entries with |x| <= tau_bar map to 0 (no root-finding).
    //    Keep the others, with their starting interval [a, b] for the largest root of
    //    J'(t) = t + C p t^(p-1) - |x|:
    //    Lemma 3.1: tau_tilde < root < |x|;  Lemma 3.2: |x| - C < root  if |x| >= C + 1.
    std::vector<arma::uword> idx;
    std::vector<double> a, b;
    idx.reserve(X.n_elem); a.reserve(X.n_elem); b.reserve(X.n_elem);
    double C_max = 0.0;
    for (arma::uword k = 0; k < X.n_elem; ++k) {
        const double C  = lambda[k];
        const double ax = std::abs(X[k]);
        const double tau_bar = (2.0 - p) / (2.0 * (1.0 - p)) * std::pow(2.0 * C * (1.0 - p), e);
        if (ax <= tau_bar) continue;
        idx.push_back(k);
        a.push_back(ax < C + 1.0 ? std::pow(C * p * (1.0 - p), e) : ax - C);
        b.push_back(ax);
        C_max = std::max(C_max, C);
    }
    if (idx.empty()) return out;

    // 2. Bisection on all kept entries at once. J' < 0 on [a, root) and J' > 0 on (root, b],
    //    so the sign of J'(c) alone picks the half (an exact zero at c keeps the root in [a, c]).
    //    Iterations from Thm 3.1, error < (C + 1) / 2^(n+1); the count is finite, so the loop
    //    also ends when eps is below the floating-point spacing of |x|.
    const int n_iter = static_cast<int>(std::ceil(std::log2((C_max + 1.0) / eps)));
    const std::size_t m = idx.size();
    for (int n = 0; n < n_iter; ++n) {
        double width = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const arma::uword k = idx[j];
            const double c  = 0.5 * (a[j] + b[j]);
            const double Jc = c + lambda[k] * p * std::pow(c, p - 1.0) - std::abs(X[k]);
            if (Jc < 0.0) a[j] = c; else b[j] = c;
            width = std::max(width, b[j] - a[j]);
        }
        if (0.5 * width <= eps) break;        // stopping rule of Algorithm 1
    }

    // 3. Midpoint of the final interval, with the sign of x restored (eq. 2.3).
    for (std::size_t j = 0; j < m; ++j)
        out[idx[j]] = std::copysign(0.5 * (a[j] + b[j]), X[idx[j]]);
    return out;
}

using ProxFun = std::function<arma::mat(arma::mat, arma::vec)>;
inline bool same_p(double a, double b) { return std::abs(a - b) < 1e-10; }
inline bool has_closed_prox(double p) {
    return same_p(p, 1.0) || same_p(p, 2.0 / 3.0) || same_p(p, 0.5);
}

ProxFun make_prox(double p, double eps = 1e-6) {
    if (same_p(p, 1.0))       return prox_LpOne;
    if (same_p(p, 2.0 / 3.0)) return prox_LpTwoThirds;
    if (same_p(p, 0.5))       return prox_LpOneHalf;
    return [p, eps](arma::mat X, arma::vec lambda) {
        return prox_LpGeneral(X, lambda, p, eps);
    };
}

double p_ceiling(double p) {
    if (p <= 0.5 + 1e-10)       return 0.5;
    if (p <= 2.0 / 3.0 + 1e-10) return 2.0 / 3.0;
    return 1.0;
}

void ProxL(arma::mat& R) {
    arma::vec row_norms = arma::sqrt(arma::sum(arma::square(R), 1));
    R.each_col() /= row_norms;
}

// void fixPhi(arma::mat& Phi) {
//     Phi.row(0).zeros();
//     Phi.col(0).zeros();
//     Phi.diag().ones();
// }

arma::uvec ordCol(arma::mat& B){
    arma::rowvec ss = arma::sum(arma::square(B),0);
    arma::uvec idx = arma::stable_sort_index(ss, "descend");
    return idx;
}

void fixB_internal(arma::mat& B,
                   arma::mat& Phi) {
    arma::uvec idx = ordCol(B);
    B = B.cols(idx);
    Phi = Phi.submat(idx, idx);
    arma::rowvec signs(B.n_cols);
    for (arma::uword i = 0; i < B.n_cols; ++i) {
        arma::uword max_idx = arma::abs(B.col(i)).index_max();
        signs(i) = (B(max_idx, i) >= 0) ? 1.0 : -1.0;
    }
    B.each_row() %= signs;
    Phi.each_col() %= signs.t();
    Phi.each_row() %= signs;
}

//' Compute reciprocal L2-condition number
//'
//' @param B Loading matrix
//' @export
// [[Rcpp::export]]
 double kappa0 (arma::mat& B){
     arma::vec sv = arma::svd(B);
     return arma::min(sv)/arma::max(sv);
 }

// [[Rcpp::export]]
arma::vec freeR(arma::mat& R) {
    arma::mat sub = R.submat(1, 1, R.n_rows - 1, R.n_cols - 1);
    return sub.elem(arma::trimatl_ind(arma::size(sub)));
}

bool bt4B(arma::mat& B, arma::mat& Bn, arma::mat& R, arma::mat& L,
          const arma::mat& AAt, double rho1,
          arma::mat& grad, double& t, double p,
          const ProxFun& ProxB,
          const int maxit_bt = 20, const double delta = 0.1) {
    const double t_entry = t;
    const double fx = obj2(B, R, L, AAt, rho1);
    const double Qp_old = Qp(B, p);
    const bool   convex = std::abs(p - 1.0) < 1e-10;
    arma::vec lam(B.n_elem - B.n_rows);

    for (int i = 0; i < maxit_bt; ++i) {
        lam.fill(t);
        Bn = B - t * grad;
        Bn.cols(1, B.n_cols - 1) = ProxB(Bn.cols(1, B.n_cols - 1), lam);

        if (Bn.is_finite()) {
            const arma::mat diff = Bn - B;
            const double fnew = obj2(Bn, R, L, AAt, rho1);
            const double linear = arma::accu(grad % diff);
            const double quad = (1.0 - delta) * arma::accu(arma::square(diff)) / (2.0 * t);
            const bool ista_ok = (fnew <= fx + linear + quad);
            // For p < 1 (non-convex Q_p), also require descent on S + Q_p
            const bool descent_ok = convex || (fnew + Qp(Bn, p) <= fx + Qp_old);
            if (ista_ok && descent_ok) return true;
        }
        t *= 0.5;
    }
    Bn = B;
    t  = t_entry;
    return false;
}

// void bt4B(arma::mat& B, arma::mat& Bn, arma::mat& R, arma::mat& L,
//           const arma::mat& AAt, double rho1,
//           arma::mat& grad, double& t, double p,
//           const std::function<arma::mat(arma::mat, arma::vec)>& ProxB,
//           const int maxit_bt = 20, const double delta = 0.1) {
//
//     double fx = obj2(B, R, L, AAt, rho1);
//     arma::mat Ph = R * R.t();
//     double Qp_old = Qp(B,p);
//     arma::vec lam(B.n_elem - B.n_rows);
//
//     for (int i = 0; i < maxit_bt; ++i) {
//         lam.fill(t);
//         Bn = B - t * grad;
//         Bn.cols(1, B.n_cols - 1) = ProxB(Bn.cols(1, B.n_cols - 1), lam);
//
//         // Quadratic upper bound check smooth h(B,Phi) when p == 1 (i.e., convex)
//         arma::mat diff = Bn - B;
//         double fnew  = obj2(Bn, R, L, AAt, rho1);
//         double linear = arma::accu(grad % diff);
//         double quad   = (1.0-delta) * arma::accu(arma::square(diff)) / (2.0 * t);
//         bool ista_ok = (fnew <= fx + linear + quad);
//
//         // Added check for non-convex settings (p < 1): require descent on Q_p + h
//         bool descent_ok = true;
//         if (std::abs(p - 1.0) >= 1e-10) {
//             double Qp_new = Qp(Bn,p);
//             descent_ok = (fnew + Qp_new <= fx + Qp_old);
//         }
//         if (ista_ok && descent_ok) return;
//         t *= 0.5;
//     }
// }

bool bt4R(arma::mat& B, arma::mat& R, arma::mat& Rn, arma::mat& L,
          const arma::mat& AAt, double rho1,
          arma::mat& grad, double& t,
          const int maxit_bt = 20, const double delta = 0.1) {
    const double t_entry = t;
    const double fx = obj2(B, R, L, AAt, rho1);

    for (int i = 0; i < maxit_bt; ++i) {
        Rn = R - t * grad;
        ProxL(Rn);
        if (Rn.is_finite()) {
            const arma::mat diff = Rn - R;
            const double fnew = obj2(B, Rn, L, AAt, rho1);
            const double linear = arma::accu(grad % diff);
            const double quad = (1.0 - delta) * arma::accu(arma::square(diff)) / (2.0 * t);
            if (fnew <= fx + linear + quad) return true;
        }
        t *= 0.5;
    }
    Rn = R;
    t  = t_entry;
    return false;
}

// void bt4R(arma::mat& B, arma::mat& R, arma::mat& Rn, arma::mat& L,
//           const arma::mat& AAt, double rho1,
//           arma::mat& grad, double& t,
//           const int maxit_bt = 20, const double delta = 0.1) {
//     double fx = obj2(B, R, L, AAt, rho1);
//     for (int i = 0; i < maxit_bt; ++i) {
//         Rn = R - t * grad;
//         ProxL(Rn);
//         arma::mat diff = Rn - R;
//         double fnew  = obj2(B, Rn, L, AAt, rho1);
//         double linear = arma::accu(grad % diff);
//         double quad   = (1.0-delta) * arma::accu(arma::square(diff)) / (2.0 * t);
//         if (fnew <= fx + linear + quad) return;
//         t *= 0.5;
//     }
// }

// arma::mat commutation_matrix(int p, int q) {
//     arma::mat K(p * q, p * q, arma::fill::zeros);
//     for (int i = 0; i < p; ++i) {
//         for (int j = 0; j < q; ++j) {
//             K(j * p + i, i * q + j) = 1.0;
//         }
//     }
//     return K;
// }

// [[Rcpp::export]]
Rcpp::List ALM_cpp(Rcpp::Nullable<arma::mat> A0_,
                   Rcpp::Nullable<arma::mat> Phi0_ = R_NilValue,
                   Rcpp::Nullable<arma::mat> Bstart_ = R_NilValue,
                   Rcpp::Nullable<arma::mat> Phistart_ = R_NilValue,
                   double rho = 10,
                   double t = 1e-3,
                   int maxit_ou = 4e3, int maxit_in = 4e2, int maxit_bt = 2e1,
                   bool orthogonal = false,
                   double tol1 = 1e-6, double tol2 = 1e-6, double tol3 = 1e-6,
                   bool verbose = true, int v_every = 10,
                   double c1 = 10, double c2 = 0.25,
                   double p = 1, const double rho_max = 1e8,
                   const double delta = 0.1,
                   int iter_warm = 0) {

    // Input validation
    if (c1 <= 1.0) Rcpp::stop("Fix c1 argument, must be c1 > 1");
    if (c2 <= 0.0 || c2 >= 1.0) Rcpp::stop("Fix c2 argument, must be 0 < c2 < 1");
    if (p <= 0.0 || p > 1.0) Rcpp::stop("Fix p argument, must be 0 < p <= 1");
    if (iter_warm < 0) Rcpp::stop("Fix iter_warm argument, must be iter_warm >= 0");

    // Initialization of B and Phi
    if(A0_.isNull()) Rcpp::stop("Initial matrix A0 is NULL");
    arma::mat A0 = Rcpp::as<arma::mat>(A0_);
    arma::mat Phi0 = Phi0_.isNotNull() ? Rcpp::as<arma::mat>(Phi0_) : arma::eye(A0.n_cols, A0.n_cols);
    arma::mat B = Bstart_.isNotNull() ? Rcpp::as<arma::mat>(Bstart_) : A0;
    arma::mat Phi = Phistart_.isNotNull() ? Rcpp::as<arma::mat>(Phistart_) : arma::eye(B.n_cols, B.n_cols);

    // Loadings and Correlation normalization
    fixB_internal(B, Phi);
    fixB_internal(A0, Phi0);
    arma::mat R = arma::chol(Phi, "lower");

    // Initialize Lagrange multipliers
    arma::mat L(B.n_rows, B.n_rows, arma::fill::zeros);

    // Number of parameters (for scaling)
    int NR = orthogonal ? 0 : (static_cast<int>(freeR(R).n_elem) - 1);
    int NP = static_cast<int>(B.n_elem) + NR;
    // int NJ = B.n_rows * (B.n_rows + 1)/2;

    // const arma::mat Kpq = commutation_matrix(B.n_rows, B.n_cols);

    double outn = Qp(B,p);
    if (verbose) Rcpp::Rcout << "\n Qp(B) (iter: 0): " << std::fixed << std::setprecision(3) << outn;

    const arma::mat AAt = A0 * Phi0 * A0.t();
    // double froAAt = arma::norm(AAt,"fro");

    int i = 0, bt_fails = 0;
    double critR1 = 0, stopC1 = 0;

    const ProxFun prox_target = make_prox(p);
    const double  p_warm      = has_closed_prox(p) ? p : p_ceiling(p);
    if (has_closed_prox(p)) iter_warm = 0;
    const ProxFun prox_warm   = make_prox(p_warm);

    // Tolerances:
    tol1 = std::max(tol1, std::sqrt(arma::datum::eps));
    tol2 = std::max(tol2, std::sqrt(arma::datum::eps));
    tol3 = std::max(tol3, std::sqrt(arma::datum::eps));
    bool converged = false;
    double tB = t , tR = t ;

    for (i = 0; i < maxit_ou; i++) {
        if (i % 10 == 0) Rcpp::checkUserInterrupt();
        // double tB = t , tR = t ;
        const bool     warm  = i < iter_warm;
        const double   p_cur = warm ? p_warm : p;
        const ProxFun& ProxB = warm ? prox_warm : prox_target;
        arma::mat Bo = B;
        arma::mat Ro = R;
        arma::mat Phio = Ro * Ro.t();

        for (int j = 0; j < maxit_in; j++) {
            if (j % 10 == 0) Rcpp::checkUserInterrupt();
            arma::mat Bn = B;
            arma::mat Rn = R;
            double critR0 = 0.0;

            // in-place backtracking fix for Bn
            arma::mat gradb = gradB(B, R, L, AAt, rho);
            const bool okB = bt4B(B, Bn, R, L, AAt, rho, gradb, tB, p_cur, ProxB, maxit_bt, delta);

            bool okR = true;

            if (!orthogonal) {
                // in-place backtracking fix for Rn
                arma::mat gradr = gradR(Bn, R, L, AAt, rho);
                okR = bt4R(Bn, R, Rn, L, AAt, rho, gradr, tR, maxit_bt, delta);
                critR0 = arma::accu(arma::square(freeR(R) - freeR(Rn)));
            }
            bt_fails += static_cast<int>(!okB) + static_cast<int>(!okR);
            double stopC0 = (arma::accu(arma::square(B - Bn)) + critR0) / NP;
            B = Bn;
            R = Rn;
            if (!okB && !okR) break;
            if (std::sqrt(stopC0) < tol3) break;
            if (okB) tB *= 2.0;
            if (okR) tR *= 2.0;
        }
        Phi = R * R.t();

        // Update Lagrange multipliers
        L += rho * (AAt - B * Phi * B.t());
        L = 0.5 * (L + L.t());
        // L = arma::clamp(L, -Lmax, Lmax);
        // arma::uvec idL = arma::find(arma::abs(L) == Lmax);
        // L(idL).fill(0.0);
        outn = Qp(B, p_cur);

        if (verbose && (i % v_every == 0)) {
            Rcpp::Rcout << "\r Qp(B) (outer iter: " << i+1 << "): " << std::fixed
                        << std::setprecision(3) << outn << std::flush;
        }

        critR1 = orthogonal ? 0.0 : arma::accu(arma::square(freeR(R) - freeR(Ro)));
        stopC1 = (arma::accu(arma::square(B - Bo)) + critR1) / NP;
        double resid_new = arma::norm(AAt - B * Phi * B.t(), "fro");

        if (!warm && (std::sqrt(stopC1) < tol1) && (resid_new < tol2)){
            converged = true;
            break;
        }

        // Adaptive rho update; frozen during the warm phase so that rho (and the
        // step sizes it rescales) is not inflated before the target prox takes over
        if (!warm) {
            const double resid_old = arma::norm(AAt - Bo * Phio * Bo.t(), "fro");
            if (resid_new > c2 * resid_old) {
                const double rho_new = std::min(rho * c1, rho_max);
                tB *= rho / rho_new;
                tR *= rho / rho_new;
                rho = rho_new;
            }
        }
        // rho = std::min(rho*c1, rho_max);
    }

    fixB_internal(B, Phi);
    outn = Qp(B, p);

    if (verbose) {
        Rcpp::Rcout << "\r Qp(B) (outer iter: " << i+1 << "): " << std::fixed
                    << std::setprecision(3) << outn << std::endl;
    }

    return Rcpp::List::create(
        Rcpp::Named("B") = B,
        Rcpp::Named("Phi") = Phi,
        Rcpp::Named("obj.end") = outn,
        Rcpp::Named("cons.end") = arma::norm(AAt - B*Phi*B.t(), "fro"),
        Rcpp::Named("tol.end") = std::sqrt(stopC1),
        Rcpp::Named("rho.end") = rho,
        Rcpp::Named("iter.end") = i,
        Rcpp::Named("bt.fails.end") = bt_fails,
        Rcpp::Named("converged") = converged
    );
}
