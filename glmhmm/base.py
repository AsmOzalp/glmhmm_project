import numpy as np
import time
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm
from .utils import m_discrete_ll


class BaseGLMHMM:
    def __init__(self, n_states=3, dist_type='poisson', dist_params=None, max_iter=200, tol=1e-6):
        self.n_states = n_states
        self.dist_type = dist_type.lower()
        self.dist_params = dist_params if dist_params else {}
        self.max_iter = max_iter
        self.tol = tol

        self.emission_coef_ = None
        self.emission_se_ = None
        self.emission_pvalues_ = None
        self.ll_history_ = []
        self.emission_ll_history_ = []
        self.is_fitted_ = False
        self.iterations_ = 0

    def _compute_emission_probs(self, Y, X, K, T):
        etas_all = np.clip(X @ self.emission_coef_.T, -500, 500)
        Y_col = Y[:, np.newaxis]

        if self.dist_type == 'poisson':
            ll_all = -Y_col * etas_all + np.exp(etas_all) + gammaln(Y_col + 1)
        elif self.dist_type == 'binomial':
            n_trials = self.dist_params.get('n', 10)
            p_success_all = 1 / (1 + np.exp(-etas_all))
            ll_all = -gammaln(n_trials + 1) + gammaln(Y_col + 1) + gammaln(n_trials - Y_col + 1) \
                     - Y_col * np.log(p_success_all + 1e-15) - (n_trials - Y_col) * np.log(1 - p_success_all + 1e-15)
        elif self.dist_type == 'negbinom':
            r_param = self.dist_params.get('r', 1)
            mu_all = np.exp(etas_all)
            p_nb_all = r_param / (r_param + mu_all)
            ll_all = -gammaln(Y_col + r_param) + gammaln(Y_col + 1) + gammaln(r_param) \
                     - Y_col * np.log(1 - p_nb_all + 1e-15) - r_param * np.log(p_nb_all + 1e-15)

        llst_normalized_all = np.exp(-ll_all)
        return llst_normalized_all.reshape(K, T, self.n_states).transpose(0, 2, 1)

    def _m_step_emission(self, Y, X, gamma, K, T):
        p = X.shape[1]
        qf_emissions = 0.001 * np.ones(p)
        gamma_reshaped = gamma.reshape((self.n_states, K * T), order='F')
        emission_nll = np.zeros(self.n_states)

        for state in range(self.n_states):
            # utils.py'den gelen m_discrete_ll fonksiyonunu sarıyoruz (f, g, H döndürüyor)
            def objective(params):
                return m_discrete_ll(params, Y, X, qf_emissions, gamma_reshaped[state, :], self.dist_type, self.dist_params)

            # Artık BFGS yerine analitik Hessian ile trust-exact kullanıyoruz
            emiss_res = minimize(
                fun=lambda p: objective(p)[0],
                x0=self.emission_coef_[state, :],
                jac=lambda p: objective(p)[1],
                hess=lambda p: objective(p)[2],
                method='trust-exact',
                options={'gtol': 1e-6}
            )
            
            self.emission_coef_[state, :] = emiss_res.x
            emission_nll[state] = emiss_res.fun

        total_emission_nll = np.sum(emission_nll)
        self.emission_ll_history_.append(-total_emission_nll)
        return total_emission_nll

    def _calculate_emission_stats(self, Y, X, gamma, K, T):
        p = X.shape[1]
        qf_emissions = 0.001 * np.ones(p)
        gamma_reshaped = gamma.reshape((self.n_states, K * T), order='F')

        self.emission_se_ = np.zeros_like(self.emission_coef_)
        self.emission_pvalues_ = np.zeros_like(self.emission_coef_)

        for state in range(self.n_states):
            # Sayısal Hessian yerine DOĞRUDAN analitik Hessian'ı alıyoruz
            _, _, H_emiss = m_discrete_ll(
                self.emission_coef_[state, :], Y, X, qf_emissions, gamma_reshaped[state, :], self.dist_type, self.dist_params
            )
            
            try:
                emiss_cov = np.linalg.inv(H_emiss)
            except np.linalg.LinAlgError:
                emiss_cov = np.linalg.pinv(H_emiss)

            se = np.sqrt(np.abs(np.diag(emiss_cov)))
            self.emission_se_[state, :] = se
            z_scores = self.emission_coef_[state, :] / (se + 1e-15)
            self.emission_pvalues_[state, :] = 2 * (1 - norm.cdf(np.abs(z_scores)))

    def _check_convergence(self, current_ll, iter_step, start_time, total_emission_nll):
        self.ll_history_.append(current_ll)
        self.iterations_ = iter_step
        if iter_step > 1:
            ll_change = abs(self.ll_history_[-1] - self.ll_history_[-2])
            print(
                f'Iter {iter_step:03d}: Full LL = {current_ll:.4f} | Emission LL = {-total_emission_nll:.4f} | LL Change = {ll_change:.4f}')
            if ll_change < self.tol:
                print(f'\n-> Yakınsadı! İterasyon: {iter_step} (Süre: {time.time() - start_time:.1f} saniye)')
                self.is_fitted_ = True
                return True
        else:
            print(f'Iter {iter_step:03d}: Full LL = {current_ll:.4f} | Emission LL = {-total_emission_nll:.4f}')
        return False