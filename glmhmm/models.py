import numpy as np
import time
from scipy.optimize import minimize
from scipy.stats import norm
from .base import BaseGLMHMM
from .utils import hmm_fwd_back_homo, hmm_fwd_back, compute_numerical_hessian

class HomogeneousGLMHMM(BaseGLMHMM):
    def __init__(self, n_states=3, dist_type='poisson', dist_params=None, max_iter=200, tol=1e-6):
        super().__init__(n_states, dist_type, dist_params, max_iter, tol)
        self.transition_matrix_ = None
        self.transition_se_ = None

    def fit(self, Y, X, T, inits_B, inits_Q):
        K = len(Y) // T
        self.emission_coef_ = np.copy(inits_B)
        self.transition_matrix_ = np.copy(inits_Q)
        p0 = np.ones(self.n_states) / self.n_states
        start_time = time.time()

        for iter_step in range(1, self.max_iter + 1):
            gamma = np.zeros((self.n_states, T, K))
            xi = np.zeros((self.n_states, self.n_states, K * (T - 1)))
            loglik_subjects = np.zeros(K)
            llst_reshaped = self._compute_emission_probs(Y, X, K, T)

            for k in range(K):
                gamma[:, :, k], xi[:, :, k * (T - 1):(k + 1) * (T - 1)], _, _, ll_subj = hmm_fwd_back_homo(
                    p0, self.transition_matrix_, llst_reshaped[k]
                )
                loglik_subjects[k] = ll_subj

            # Homojen geçiş matrisi analitik güncellemesi
            xi_sum = np.sum(xi, axis=2)
            row_sums = np.sum(xi_sum, axis=1, keepdims=True)
            self.transition_matrix_ = xi_sum / np.maximum(row_sums, 1e-15)

            total_emission_nll = self._m_step_emission(Y, X, gamma, K, T)
            if self._check_convergence(np.sum(loglik_subjects), iter_step, start_time, total_emission_nll):
                break

        self._calculate_emission_stats(Y, X, gamma, K, T)
        self.transition_se_ = np.zeros_like(self.transition_matrix_)
        for i in range(self.n_states):
            expected_n = row_sums[i, 0]
            if expected_n > 0:
                self.transition_se_[i, :] = np.sqrt(
                    self.transition_matrix_[i, :] * (1 - self.transition_matrix_[i, :]) / expected_n
                )
        return self


class HeterogeneousGLMHMM(BaseGLMHMM):
    def __init__(self, n_states=3, dist_type='poisson', dist_params=None, max_iter=200, tol=1e-6):
        super().__init__(n_states, dist_type, dist_params, max_iter, tol)
        self.transition_coef_ = None
        self.transition_se_ = None
        self.transition_pvalues_ = None

    def _compute_transition_matrix_for_hessian(self, X_trans, params):
        M = self.n_states
        N_obs = X_trans.shape[0]
        param = params.reshape((M, M))
        eta = param[:, :M - 1][np.newaxis, :, :] + (X_trans[:, 0, np.newaxis] * param[:, M - 1]).reshape(N_obs, M, 1)
        Q1 = np.concatenate([np.exp(-eta), np.ones((N_obs, M, 1))], axis=2)
        return np.transpose(Q1 / np.sum(Q1, axis=2, keepdims=True), (1, 2, 0))

    def _compute_transition_matrix(self, X_trans):
        return self._compute_transition_matrix_for_hessian(X_trans, self.transition_coef_)

    def _transition_obj_fun(self, params, xi, X_transition, qf_diag):
        M = self.n_states
        P = self._compute_transition_matrix_for_hessian(X_transition, params)
        f = -np.sum(xi * np.log(P + 1e-15)) + 0.5 * np.sum(params ** 2 * qf_diag)

        g = np.zeros(len(params))
        xi_M_l = np.sum(xi, axis=1)
        X_curr = X_transition[:, 0]
        for l in range(M):
            eta_contrib = xi[l, :M - 1, :] - P[l, :M - 1, :] * xi_M_l[l]
            g[l * M + np.arange(M - 1)] = np.sum(eta_contrib, axis=1)
            g[l * M + M - 1] = np.sum(X_curr * np.sum(eta_contrib, axis=0))
        return f, g + params * qf_diag

    def _transition_hessian(self, params, xi, X_transition, qf_diag):
        M = self.n_states
        P = self._compute_transition_matrix_for_hessian(X_transition, params)
        num_params = len(params)
        H = np.zeros((num_params, num_params))
        
        xi_M_l = np.sum(xi, axis=1)
        X_fix = np.ones(X_transition.shape[0])
        X_curr = X_transition[:, 0]
        
        for l in range(M):
            p = P[l, :M-1, :] 
            p_sum_affected = np.sum(p, axis=0) 
            xi_l = xi_M_l[l, :] 
            
            for j in range(M-1):
                eta_j_idx = l * M + j
                for h in range(M-1):
                    eta_h_idx = l * M + h
                    if j == h:
                        val = np.sum(X_fix * X_fix * p[j, :] * (1 - p[j, :]) * xi_l)
                    else:
                        val = -np.sum(X_fix * X_fix * p[j, :] * p[h, :] * xi_l)
                    H[eta_j_idx, eta_h_idx] = val
                    
            beta_l_idx = l * M + M - 1
            H[beta_l_idx, beta_l_idx] = np.sum(X_curr * X_curr * p_sum_affected * (1 - p_sum_affected) * xi_l)
            
            for j in range(M-1):
                eta_j_idx = l * M + j
                cross_eta_beta = np.sum(X_fix * X_curr * p[j, :] * (1 - p_sum_affected) * xi_l)
                H[eta_j_idx, beta_l_idx] = cross_eta_beta
                H[beta_l_idx, eta_j_idx] = cross_eta_beta

        H += np.diag(qf_diag)
        return H

    def fit(self, Y, X, X_transition, T, inits_B, inits_params):
        K = len(Y) // T
        self.emission_coef_ = np.copy(inits_B)
        self.transition_coef_ = np.copy(inits_params)
        p0 = np.ones(self.n_states) / self.n_states
        qf_params = 0.1 * np.ones(len(self.transition_coef_))
        start_time = time.time()

        for iter_step in range(1, self.max_iter + 1):
            gamma = np.zeros((self.n_states, T, K))
            xi = np.zeros((self.n_states, self.n_states, K * (T - 1)))
            loglik_subjects = np.zeros(K)
            llst_reshaped = self._compute_emission_probs(Y, X, K, T)
            P_all = self._compute_transition_matrix(X_transition)

            for k in range(K):
                gamma[:, :, k], xi[:, :, k * (T - 1):(k + 1) * (T - 1)], _, _, ll_subj = hmm_fwd_back(
                    p0, P_all[:, :, k * (T - 1):(k + 1) * (T - 1)], llst_reshaped[k]
                )
                loglik_subjects[k] = ll_subj

            # MATLAB trust-region karşılığı: trust-exact ve analitik Hessian
            trans_res = minimize(self._transition_obj_fun, self.transition_coef_, args=(xi, X_transition, qf_params),
                                 method='trust-exact', jac=True, hess=self._transition_hessian, options={'gtol': 1e-6})
            self.transition_coef_ = trans_res.x
            
            total_emission_nll = self._m_step_emission(Y, X, gamma, K, T)
            if self._check_convergence(np.sum(loglik_subjects), iter_step, start_time, total_emission_nll):
                break

        self._calculate_emission_stats(Y, X, gamma, K, T)
        H_trans = self._transition_hessian(self.transition_coef_, xi, X_transition, qf_params)
        try:
            trans_cov = np.linalg.inv(H_trans)
        except np.linalg.LinAlgError:
            trans_cov = np.linalg.pinv(H_trans)

        self.transition_se_ = np.sqrt(np.abs(np.diag(trans_cov)))
        z_scores = self.transition_coef_ / (self.transition_se_ + 1e-15)
        self.transition_pvalues_ = 2 * (1 - norm.cdf(np.abs(z_scores)))
        return self


class AutoregressiveGLMHMM(BaseGLMHMM):
    def __init__(self, n_states=3, dist_type='poisson', dist_params=None, max_iter=200, tol=1e-6):
        super().__init__(n_states, dist_type, dist_params, max_iter, tol)
        self.transition_coef_ = None
        self.transition_se_ = None
        self.transition_pvalues_ = None

    def _compute_transition_matrix_for_hessian(self, X_trans, params):
        M = self.n_states
        N_obs = X_trans.shape[0]
        param = params.reshape((M, M + 1))
        eta = param[:, :M - 1][np.newaxis, :, :] + \
              (X_trans[:, 1, np.newaxis] * param[:, M - 1]).reshape(N_obs, M, 1) + \
              (X_trans[:, 0, np.newaxis] * param[:, M]).reshape(N_obs, M, 1)
        Q1 = np.concatenate([np.exp(-eta), np.ones((N_obs, M, 1))], axis=2)
        return np.transpose(Q1 / np.sum(Q1, axis=2, keepdims=True), (1, 2, 0))

    def _compute_transition_matrix(self, X_trans):
        return self._compute_transition_matrix_for_hessian(X_trans, self.transition_coef_)

    def _transition_obj_fun(self, params, xi, X_transition, qf_diag):
        M = self.n_states
        P = self._compute_transition_matrix_for_hessian(X_transition, params)
        f = -np.sum(xi * np.log(P + 1e-15)) + 0.5 * np.sum(params ** 2 * qf_diag)

        g = np.zeros(len(params))
        xi_M_l = np.sum(xi, axis=1)
        X_curr, Y_prev = X_transition[:, 1], X_transition[:, 0]
        
        for l in range(M):
            eta_contrib = xi[l, :M - 1, :] - P[l, :M - 1, :] * xi_M_l[l]
            beta_contrib = np.sum(eta_contrib, axis=0)
            g[l * (M + 1) + np.arange(M - 1)] = np.sum(eta_contrib, axis=1)
            g[l * (M + 1) + M - 1] = np.sum(X_curr * beta_contrib)
            g[l * (M + 1) + M] = np.sum(Y_prev * beta_contrib)
        return f, g + params * qf_diag

    def _transition_hessian(self, params, xi, X_transition, qf_diag):
        M = self.n_states
        P = self._compute_transition_matrix_for_hessian(X_transition, params)
        num_params = len(params)
        H = np.zeros((num_params, num_params))
        
        xi_M_l = np.sum(xi, axis=1)
        X_fix = np.ones(X_transition.shape[0])
        Y_prev = X_transition[:, 0]
        X_curr = X_transition[:, 1]
        
        for l in range(M):
            p = P[l, :M-1, :] 
            p_sum_affected = np.sum(p, axis=0) 
            xi_l = xi_M_l[l, :] 
            
            for j in range(M-1):
                eta_j_idx = l * (M + 1) + j
                for h in range(M-1):
                    eta_h_idx = l * (M + 1) + h
                    if j == h:
                        val = np.sum(X_fix * X_fix * p[j, :] * (1 - p[j, :]) * xi_l)
                    else:
                        val = -np.sum(X_fix * X_fix * p[j, :] * p[h, :] * xi_l)
                    H[eta_j_idx, eta_h_idx] = val
                    
            beta_l_idx = l * (M + 1) + M - 1
            alpha_l_idx = l * (M + 1) + M
            
            H[beta_l_idx, beta_l_idx] = np.sum(X_curr * X_curr * p_sum_affected * (1 - p_sum_affected) * xi_l)
            H[alpha_l_idx, alpha_l_idx] = np.sum(Y_prev * Y_prev * p_sum_affected * (1 - p_sum_affected) * xi_l)
            
            cross_ba = np.sum(X_curr * Y_prev * p_sum_affected * (1 - p_sum_affected) * xi_l)
            H[beta_l_idx, alpha_l_idx] = cross_ba
            H[alpha_l_idx, beta_l_idx] = cross_ba
            
            for j in range(M-1):
                eta_j_idx = l * (M + 1) + j
                
                cross_eta_beta = np.sum(X_fix * X_curr * p[j, :] * (1 - p_sum_affected) * xi_l)
                H[eta_j_idx, beta_l_idx] = cross_eta_beta
                H[beta_l_idx, eta_j_idx] = cross_eta_beta
                
                cross_eta_alpha = np.sum(X_fix * Y_prev * p[j, :] * (1 - p_sum_affected) * xi_l)
                H[eta_j_idx, alpha_l_idx] = cross_eta_alpha
                H[alpha_l_idx, eta_j_idx] = cross_eta_alpha

        H += np.diag(qf_diag)
        return H

    def fit(self, Y, X, X_transition, T, inits_B, inits_params):
        K = len(Y) // T
        self.emission_coef_ = np.copy(inits_B)
        self.transition_coef_ = np.copy(inits_params)
        p0 = np.ones(self.n_states) / self.n_states
        qf_params = 0.1 * np.ones(len(self.transition_coef_))
        start_time = time.time()

        for iter_step in range(1, self.max_iter + 1):
            gamma = np.zeros((self.n_states, T, K))
            xi = np.zeros((self.n_states, self.n_states, K * (T - 1)))
            loglik_subjects = np.zeros(K)
            llst_reshaped = self._compute_emission_probs(Y, X, K, T)
            P_all = self._compute_transition_matrix(X_transition)

            for k in range(K):
                gamma[:, :, k], xi[:, :, k * (T - 1):(k + 1) * (T - 1)], _, _, ll_subj = hmm_fwd_back(
                    p0, P_all[:, :, k * (T - 1):(k + 1) * (T - 1)], llst_reshaped[k]
                )
                loglik_subjects[k] = ll_subj

            # MATLAB trust-region karşılığı: trust-exact ve analitik Hessian
            trans_res = minimize(self._transition_obj_fun, self.transition_coef_, args=(xi, X_transition, qf_params),
                                 method='trust-exact', jac=True, hess=self._transition_hessian, options={'gtol': 1e-6})
            self.transition_coef_ = trans_res.x
            
            total_emission_nll = self._m_step_emission(Y, X, gamma, K, T)
            if self._check_convergence(np.sum(loglik_subjects), iter_step, start_time, total_emission_nll):
                break

        self._calculate_emission_stats(Y, X, gamma, K, T)
        H_trans = self._transition_hessian(self.transition_coef_, xi, X_transition, qf_params)
        try:
            trans_cov = np.linalg.inv(H_trans)
        except np.linalg.LinAlgError:
            trans_cov = np.linalg.pinv(H_trans)

        self.transition_se_ = np.sqrt(np.abs(np.diag(trans_cov)))
        z_scores = self.transition_coef_ / (self.transition_se_ + 1e-15)
        self.transition_pvalues_ = 2 * (1 - norm.cdf(np.abs(z_scores)))
        return self