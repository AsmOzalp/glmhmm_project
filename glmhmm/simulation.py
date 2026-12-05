import numpy as np
from .utils import generate_emission


def _compute_single_Q(X_trans_t, parameters, M, is_autoregressive=False):
    param = parameters.reshape((M, M + 1 if is_autoregressive else M))

    eta_params = param[:, :M - 1]
    eta_params1 = param[:, M - 1:M]  # DÜZELTME: [:, M-1] yerine [:, M-1:M] yaparak (M, 1) boyutunda tutuyoruz

    eta = eta_params + X_trans_t[1 if is_autoregressive else 0] * eta_params1
    if is_autoregressive:
        eta += X_trans_t[0] * param[:, M:M + 1]  # DÜZELTME: (M, 1) boyutunda tutuyoruz

    exp_eta = np.exp(-eta)
    Q1 = np.concatenate([exp_eta, np.ones((M, 1))], axis=1)
    return Q1 / np.sum(Q1, axis=1, keepdims=True)


def simulate_homo_hmm(N, T, N_Samp, Q_true, beta_emission, M, dist_type, dist_params=None):
    K = N * T
    p = beta_emission.shape[1]
    Sim_Set = np.zeros((K, N_Samp * (4 + p)))
    for n in range(N_Samp):
        Y = np.zeros((K, 4 + p))
        for i in range(N):
            np.random.seed(T * i + 17 + n * 19)
            a = np.random.rand()
            X = np.column_stack((np.ones(T), np.full(T, a)))
            states = np.zeros(T, dtype=int)
            count = np.zeros(T)
            np.random.seed(T * i + 117 + n * 119)
            states[0] = np.argmax(np.random.multinomial(1, np.ones(M) / M))
            count[0] = generate_emission(X[0, :], beta_emission[states[0], :], dist_type, dist_params, T * i + 171)
            for t in range(1, T):
                np.random.seed(T * i + 1 + t * 1237)
                states[t] = np.argmax(np.random.multinomial(1, Q_true[states[t - 1], :]))
                count[t] = generate_emission(X[t, :], beta_emission[states[t], :], dist_type, dist_params, i + t * 11)

            start_idx = i * T
            end_idx = (i + 1) * T
            Y[start_idx:end_idx, 0] = np.ones(T) * (i + 1)
            Y[start_idx:end_idx, 1] = np.arange(1, T + 1)
            Y[start_idx:end_idx, 2] = states + 1
            Y[start_idx:end_idx, 3:3 + p] = X
            Y[start_idx:end_idx, 3 + p] = count

        start_col = (4 + p) * n
        end_col = (4 + p) * (n + 1)
        Sim_Set[:, start_col:end_col] = Y
    return Sim_Set


def simulate_hetero_hmm(N, T, N_Samp, parameters, Q_0, beta_emission, M, dist_type, dist_params=None):
    K = N * T
    Sim_Set = np.zeros((K, N_Samp * (6 + M)))
    X_tran = None
    for n in range(N_Samp):
        Y = np.zeros((K, 6 + M))
        X_transition = np.zeros(((T - 1) * N, 1))
        for i in range(N):
            np.random.seed(T * i + 17 + n * 19)
            X = np.column_stack((np.ones(T), np.full(T, np.random.rand())))
            label_Raw = np.zeros((T, M))
            label = np.zeros(T, dtype=int)
            count = np.zeros(T)
            np.random.seed(T * i + 117 + n * 119)
            label_Raw[0, :] = np.random.multinomial(1, Q_0)
            label[0] = np.argmax(label_Raw[0, :])
            count[0] = generate_emission(X[0, :], beta_emission[label[0], :], dist_type, dist_params, T * i + 171)
            for t in range(1, T):
                X_transition_t = np.array([X[t, 1]])
                X_transition[i * (T - 1) + (t - 1), :] = X_transition_t
                Q = _compute_single_Q(X_transition_t, parameters, M, is_autoregressive=False)
                np.random.seed(T * i + 1 + t * 1237)
                label_Raw[t, :] = np.random.multinomial(1, Q[label[t - 1], :])
                label[t] = np.argmax(label_Raw[t, :])
                count[t] = generate_emission(X[t, :], beta_emission[label[t], :], dist_type, dist_params, i + t * 11)

            start_idx, end_idx = i * T, (i + 1) * T
            Y[start_idx:end_idx, 0] = np.ones(T) * (i + 1)
            Y[start_idx:end_idx, 1] = np.arange(1, T + 1)
            Y[start_idx:end_idx, 2] = label + 1
            Y[start_idx:end_idx, 3:5] = X
            Y[start_idx:end_idx, 5] = count
            Y[start_idx:end_idx, 6:6 + M] = label_Raw

        Sim_Set[:, (6 + M) * n: (6 + M) * (n + 1)] = Y
        if X_tran is None:
            X_tran = X_transition
        else:
            X_tran = np.vstack((X_tran, X_transition))
    return Sim_Set, X_tran


def simulate_auto_hmm(N, T, N_Samp, parameters, Q_0, beta_emission, M, dist_type, dist_params=None):
    K = N * T
    Sim_Set = np.zeros((K, N_Samp * (6 + M)))
    X_tran = None
    for n in range(N_Samp):
        Y = np.zeros((K, 6 + M))
        X_transition = np.zeros(((T - 1) * N, 2))
        for i in range(N):
            np.random.seed(T * i + 17 + n * 19)
            X = np.column_stack((np.ones(T), np.full(T, np.random.rand())))
            label_Raw = np.zeros((T, M))
            label = np.zeros(T, dtype=int)
            count = np.zeros(T)
            np.random.seed(T * i + 117 + n * 119)
            label_Raw[0, :] = np.random.multinomial(1, Q_0)
            label[0] = np.argmax(label_Raw[0, :])
            count[0] = generate_emission(X[0, :], beta_emission[label[0], :], dist_type, dist_params, T * i + 171)
            for t in range(1, T):
                X_transition_t = np.array([np.log(count[t - 1] + 1), X[t, 1]])
                X_transition[i * (T - 1) + (t - 1), :] = X_transition_t
                Q = _compute_single_Q(X_transition_t, parameters, M, is_autoregressive=True)
                np.random.seed(T * i + 1 + t * 1237)
                label_Raw[t, :] = np.random.multinomial(1, Q[label[t - 1], :])
                label[t] = np.argmax(label_Raw[t, :])
                count[t] = generate_emission(X[t, :], beta_emission[label[t], :], dist_type, dist_params, i + t * 11)

            start_idx, end_idx = i * T, (i + 1) * T
            Y[start_idx:end_idx, 0] = np.ones(T) * (i + 1)
            Y[start_idx:end_idx, 1] = np.arange(1, T + 1)
            Y[start_idx:end_idx, 2] = label + 1
            Y[start_idx:end_idx, 3:5] = X
            Y[start_idx:end_idx, 5] = count
            Y[start_idx:end_idx, 6:6 + M] = label_Raw

        Sim_Set[:, (6 + M) * n: (6 + M) * (n + 1)] = Y
        if X_tran is None:
            X_tran = X_transition
        else:
            X_tran = np.vstack((X_tran, X_transition))
    return Sim_Set, X_tran