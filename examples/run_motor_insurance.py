from pathlib import Path
import numpy as np
import scipy.io as sio
import statsmodels.api as sm

from glmhmm.models import (
    HomogeneousGLMHMM,
    HeterogeneousGLMHMM,
    AutoregressiveGLMHMM,
)


def generate_init_beta_from_glm(X, Y, M, seed=42):
    """Initialize state-specific GLM coefficients from a pooled Poisson GLM."""
    p = X.shape[1]
    rng = np.random.default_rng(seed)

    try:
        pooled_glm = sm.GLM(Y, X, family=sm.families.Poisson()).fit(disp=False)
        b = pooled_glm.params
    except Exception:
        b = rng.normal(0.0, 0.1, size=p)

    B0 = np.tile(b, (M, 1))
    B0 = B0 * (1.0 + 0.02 * rng.standard_normal((M, p)))

    # Spread baseline risk levels across states
    B0[:, 0] += np.linspace(-0.5, 0.5, M)
    if p > 1:
        B0[:, 1:] *= np.linspace(0.9, 1.1, M).reshape(-1, 1)

    return B0


def load_panel_data(mat_path, T_total=5, T_train=4):
    """Load longitudinal motor insurance data and construct clean panel arrays."""
    data = sio.loadmat(mat_path)["dataex5_2"]

    XX = data[:, list(range(2, 8)) + list(range(10, 13))]
    YY = data[:, 8:10]

    K = XX.shape[0] // T_total
    XX_panel = XX.reshape((K, T_total, -1))
    YY_panel = YY.reshape((K, T_total, -1))

    # Emission inputs (t = 1, ..., T_train)
    Y = YY_panel[:, :T_train, 0].ravel()
    X = np.column_stack(
        (
            np.ones(K * T_train),
            XX_panel[:, :T_train, 8].ravel(),
            XX_panel[:, :T_train, 4].ravel(),
        )
    )

    # Transition inputs (t = 2, ..., T_train)
    Y_prev = YY_panel[:, : T_train - 1, 0].ravel()
    X_curr = XX_panel[:, 1:T_train, 4].ravel()

    return Y, X, Y_prev, X_curr


def main():
    data_path = Path(__file__).resolve().parent.parent / "data" / "dataex5_2.mat"
    Y, X, Y_prev, X_curr = load_panel_data(data_path, T_total=5, T_train=4)

    M = 3
    T = 4
    dist_type = "poisson"
    init_beta = generate_init_beta_from_glm(X, Y, M, seed=123)

    # 1. Homogeneous GLM-HMM
    print("\n--- Fitting Homogeneous GLM-HMM ---")
    init_Q = np.ones((M, M)) / M
    model_homo = HomogeneousGLMHMM(
        n_states=M, dist_type=dist_type, max_iter=2000, tol=1e-4
    )
    model_homo.fit(Y=Y, X=X, T=T, inits_B=init_beta, inits_Q=init_Q)

    # 2. Heterogeneous GLM-HMM (Covariate X_t)
    print("\n--- Fitting Heterogeneous GLM-HMM ---")
    X_trans_het = X_curr.reshape(-1, 1)
    init_params_het = np.zeros(M * M)
    model_het = HeterogeneousGLMHMM(
        n_states=M, dist_type=dist_type, max_iter=3000, tol=1e-4
    )
    model_het.fit(
        Y=Y,
        X=X,
        X_transition=X_trans_het,
        T=T,
        inits_B=init_beta,
        inits_params=init_params_het,
    )

    # 3. Autoregressive Heterogeneous GLM-HMM (Y_{t-1} + X_t)
    print("\n--- Fitting Autoregressive GLM-HMM ---")
    X_trans_ar = np.column_stack((Y_prev, X_curr))
    init_params_ar = np.zeros(M * (M + 1))
    model_ar = AutoregressiveGLMHMM(
        n_states=M, dist_type=dist_type, max_iter=3000, tol=1e-4
    )
    model_ar.fit(
        Y=Y,
        X=X,
        X_transition=X_trans_ar,
        T=T,
        inits_B=init_beta,
        inits_params=init_params_ar,
    )

    # Summary Output
    print("\n" + "=" * 70)
    print("ESTIMATION SUMMARY")
    print("=" * 70)

    for name, mdl in [
        ("Homogeneous", model_homo),
        ("Heterogeneous", model_het),
        ("Autoregressive", model_ar),
    ]:
        print(f"\n[{name} GLM-HMM] Final LL: {mdl.ll_history_[-1]:.4f} (Iter: {mdl.iterations_})")
        print("Emission coefficients:\n", mdl.emission_coef_)
        if hasattr(mdl, "transition_matrix_"):
            print("Transition matrix:\n", mdl.transition_matrix_)
        else:
            print("Transition coefficients:\n", mdl.transition_coef_)


if __name__ == "__main__":
    main()