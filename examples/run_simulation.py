import itertools
import numpy as np
from scipy.stats import norm

from glmhmm import (
    HomogeneousGLMHMM,
    HeterogeneousGLMHMM,
    AutoregressiveGLMHMM,
    simulate_homo_hmm,
    simulate_hetero_hmm,
    simulate_auto_hmm,
)


def align_states(est_B, est_B_se, est_trans, est_trans_se, true_B):
    """
    Resolve HMM label switching by matching estimated emission rows to true rows.
    """
    M = true_B.shape[0]
    best_perm = list(
        min(
            itertools.permutations(range(M)),
            key=lambda p: np.sum((est_B[list(p)] - true_B) ** 2),
        )
    )
    aligned_B = est_B[best_perm]
    aligned_B_se = est_B_se[best_perm]

    n_cols = len(est_trans) // M
    aligned_trans = est_trans.reshape(M, n_cols)[best_perm].ravel()
    aligned_trans_se = est_trans_se.reshape(M, n_cols)[best_perm].ravel()

    return aligned_B, aligned_B_se, aligned_trans, aligned_trans_se


def compute_ic(ll, k_params, n_obs):
    aic = -2.0 * ll + 2.0 * k_params
    bic = -2.0 * ll + np.log(n_obs) * k_params
    return aic, bic


def run_monte_carlo_study(
    N=1000,
    T=10,
    n_replications=20,
    dist_type="poisson",
    dist_params=None,
    seed=99,
):
    M = 3
    true_Q_0 = np.array([0.3334, 0.3333, 0.3333])

    true_beta_emission = np.array(
        [
            [-1.0, -1.0],
            [1.0, -0.5],
            [2.0, 2.0],
        ]
    )

    true_parameters = np.array(
        [
            -2.0, -0.5, 0.5, 0.25,
            -0.5, -2.0, 0.75, 0.5,
            0.5, -0.5, 1.0, 0.75,
        ]
    )

    inits_B = np.array([[-0.75, -1.11], [0.5, 1.0], [0.75, 2.0]])
    np.random.seed(seed)

    print(f"=== GENERATING {n_replications} MONTE CARLO DATASETS ({dist_type.upper()}, N={N}, T={T}) ===")
    # Sim_Set shape: (N*T, n_replications * (6 + M))
    # X_tran_all shape: (n_replications * N * (T - 1), 2)
    Sim_Set, X_tran_all = simulate_auto_hmm(
        N, T, n_replications, true_parameters, true_Q_0, true_beta_emission, M, dist_type, dist_params
    )

    block_cols = 6 + M
    tr_rows = N * (T - 1)

    all_B, all_B_se = [], []
    all_G, all_G_se = [], []

    aic_wins = {"Homogeneous": 0, "Heterogeneous": 0, "Autoregressive": 0}
    bic_wins = {"Homogeneous": 0, "Heterogeneous": 0, "Autoregressive": 0}

    n_obs = N * T
    p = true_beta_emission.shape[1]
    k_homo = M * p + M * (M - 1)
    k_het = M * p + M * M
    k_ar = M * p + M * (M + 1)

    for n in range(n_replications):
        # Extract n-th replication columns from Sim_Set and rows from X_tran_all
        sim_n = Sim_Set[:, block_cols * n : block_cols * (n + 1)]
        X_trans_ar = X_tran_all[tr_rows * n : tr_rows * (n + 1)]

        Y_n = sim_n[:, 5]
        X_n = sim_n[:, 3:5]
        X_trans_het = X_trans_ar[:, 1:2]  # Covariate column X_t

        inits_params_ar = np.random.normal(0.0, 0.1, size=len(true_parameters))
        inits_params_het = np.random.normal(0.0, 0.1, size=M * M)

        # 1. Homogeneous GLM-HMM
        m_homo = HomogeneousGLMHMM(n_states=M, dist_type=dist_type, dist_params=dist_params, max_iter=200)
        m_homo.fit(Y_n, X_n, T, inits_B, np.ones((M, M)) / M)

        # 2. Heterogeneous GLM-HMM
        m_het = HeterogeneousGLMHMM(n_states=M, dist_type=dist_type, dist_params=dist_params, max_iter=200)
        m_het.fit(Y_n, X_n, X_trans_het, T, inits_B, inits_params_het)

        # 3. Autoregressive GLM-HMM
        m_ar = AutoregressiveGLMHMM(n_states=M, dist_type=dist_type, dist_params=dist_params, max_iter=200)
        m_ar.fit(Y_n, X_n, X_trans_ar, T, inits_B, inits_params_ar)

        if m_ar.is_fitted_:
            b_al, b_se_al, g_al, g_se_al = align_states(
                m_ar.emission_coef_,
                m_ar.emission_se_,
                m_ar.transition_coef_,
                m_ar.transition_se_,
                true_beta_emission,
            )
            all_B.append(b_al)
            all_B_se.append(b_se_al)
            all_G.append(g_al)
            all_G_se.append(g_se_al)

            aics = {
                "Homogeneous": compute_ic(m_homo.ll_history_[-1], k_homo, n_obs)[0],
                "Heterogeneous": compute_ic(m_het.ll_history_[-1], k_het, n_obs)[0],
                "Autoregressive": compute_ic(m_ar.ll_history_[-1], k_ar, n_obs)[0],
            }
            bics = {
                "Homogeneous": compute_ic(m_homo.ll_history_[-1], k_homo, n_obs)[1],
                "Heterogeneous": compute_ic(m_het.ll_history_[-1], k_het, n_obs)[1],
                "Autoregressive": compute_ic(m_ar.ll_history_[-1], k_ar, n_obs)[1],
            }
            aic_wins[min(aics, key=aics.get)] += 1
            bic_wins[min(bics, key=bics.get)] += 1
            print(f"Replication {n + 1}/{n_replications} completed.")

    all_B = np.array(all_B)
    all_B_se = np.array(all_B_se)
    all_G = np.array(all_G)
    all_G_se = np.array(all_G_se)
    z = norm.ppf(0.975)

    print("\n" + "=" * 86)
    print(f"MONTE CARLO PARAMETER ESTIMATES ({dist_type.upper()}, N={N}, T={T}, Valid Reps={len(all_B)})")
    print("=" * 86)
    print(f"{'Parameter':<12} {'True':>8} {'Mean':>9} {'Bias':>9} {'RMSE':>9} {'Emp.SD':>9} {'Mean.SE':>9} {'95% Cov':>8}")
    print("-" * 86)

    for m in range(M):
        for j in range(p):
            est = all_B[:, m, j]
            se = all_B_se[:, m, j]
            tr = true_beta_emission[m, j]
            emp_sd = np.std(est, ddof=1) if len(est) > 1 else 0.0
            rmse = np.sqrt(np.mean((est - tr) ** 2))
            cov = np.mean((tr >= est - z * se) & (tr <= est + z * se)) * 100.0
            print(
                f"beta_{m+1},{j+1:<5} {tr:>8.4f} {np.mean(est):>9.4f} {np.mean(est)-tr:>9.4f} "
                f"{rmse:>9.4f} {emp_sd:>9.4f} {np.mean(se):>9.4f} {cov:>7.1f}%"
            )

    print("-" * 86)
    for idx, tr in enumerate(true_parameters):
        est = all_G[:, idx]
        se = all_G_se[:, idx]
        emp_sd = np.std(est, ddof=1) if len(est) > 1 else 0.0
        rmse = np.sqrt(np.mean((est - tr) ** 2))
        cov = np.mean((tr >= est - z * se) & (tr <= est + z * se)) * 100.0
        print(
            f"gamma_{idx//4+1},{idx%4+1:<4} {tr:>8.4f} {np.mean(est):>9.4f} {np.mean(est)-tr:>9.4f} "
            f"{rmse:>9.4f} {emp_sd:>9.4f} {np.mean(se):>9.4f} {cov:>7.1f}%"
        )

    print("\n" + "=" * 86)
    print("MODEL SELECTION RATES (%)")
    print("=" * 86)
    n_valid = max(len(all_B), 1)
    for mdl in ["Homogeneous", "Heterogeneous", "Autoregressive"]:
        print(
            f"{mdl:<16} | AIC Win: {100.0 * aic_wins[mdl] / n_valid:5.1f}% "
            f"| BIC Win: {100.0 * bic_wins[mdl] / n_valid:5.1f}%"
        )


if __name__ == "__main__":
    run_monte_carlo_study(N=1000, T=10, n_replications=20, dist_type="poisson", dist_params=None)