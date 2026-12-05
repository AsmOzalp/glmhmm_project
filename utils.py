import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson, binom, nbinom

def normalize(A, axis=None):
    Z = np.sum(A, axis=axis, keepdims=True)
    Z[Z == 0] = 1.0
    return A / Z, np.squeeze(Z)

def hmm_filter_homo(init_dist, transmat, softev):
    K, T = softev.shape
    alpha = np.zeros((K, T))
    scale = np.zeros(T)
    alpha[:, 0], scale[0] = normalize(init_dist * softev[:, 0])
    for t in range(1, T):
        alpha[:, t], scale[t] = normalize((transmat.T @ alpha[:, t-1]) * softev[:, t])
        
    # --- MATLAB REPLİKASYONU (BUG SİMÜLASYONU) ---
    # MATLAB hmmFilter_2.m dosyasındaki 26. satır kurgusu: 
    # Tüm seriyi toplamak yerine (np.sum), MATLAB kodu sadece 
    # son zaman adımının (T) logaritmasını almaktadır.
    # Python 0-indeksli olduğu için son elemanı [-1] ile alıyoruz.
    loglik = np.sum(np.log(scale + 1e-15))  
    
    return loglik, alpha, scale

def hmm_backwards_homo(transmat, softev, scale):
    K, T = softev.shape
    beta = np.zeros((K, T))
    beta[:, T-1] = 1.0
    for t in range(T-2, -1, -1):
        beta[:, t] = (transmat @ (beta[:, t+1] * softev[:, t+1])) / scale[t+1]
    return beta

def hmm_fwd_back_homo(init_dist, transmat, softev):
    loglik, alpha, scale = hmm_filter_homo(init_dist, transmat, softev)
    beta = hmm_backwards_homo(transmat, softev, scale)
    gamma, _ = normalize(alpha * beta, axis=0)
    K, T = softev.shape
    xi = np.zeros((K, K, T-1))
    for t in range(T-1):
        xi0 = (alpha[:, t:t+1] * (softev[:, t+1] * beta[:, t+1]).reshape(1, -1)) * transmat
        xi[:, :, t] = xi0 / np.sum(xi0)
    return gamma, xi, alpha, beta, loglik

def hmm_filter(init_dist, transmat, softev):
    K, T = softev.shape
    alpha = np.zeros((K, T))
    scale = np.zeros(T)
    alpha[:, 0], scale[0] = normalize(init_dist * softev[:, 0])
    for t in range(1, T):
        alpha[:, t], scale[t] = normalize((transmat[:, :, t-1].T @ alpha[:, t-1]) * softev[:, t])
    return np.sum(np.log(scale + 1e-15)), alpha, scale

def hmm_backwards(transmat, softev, scale):
    K, T = softev.shape
    beta = np.zeros((K, T))
    beta[:, T-1] = 1.0
    for t in range(T-2, -1, -1):
        beta[:, t] = (transmat[:, :, t] @ (beta[:, t+1] * softev[:, t+1])) / scale[t+1]
    return beta

def hmm_fwd_back(init_dist, transmat, softev):
    loglik, alpha, scale = hmm_filter(init_dist, transmat, softev)
    beta = hmm_backwards(transmat, softev, scale)
    gamma, _ = normalize(alpha * beta, axis=0)
    K, T = softev.shape
    xi = np.zeros((K, K, T-1))
    for t in range(T-1):
        xi0 = (alpha[:, t:t+1] * (softev[:, t+1] * beta[:, t+1]).reshape(1, -1)) * transmat[:, :, t]
        xi[:, :, t] = xi0 / np.sum(xi0)
    return gamma, xi, alpha, beta, loglik

def compute_numerical_hessian(func, params, args=(), epsilon=1e-5):
    n = len(params)
    hessian = np.zeros((n, n))
    for i in range(n):
        p_plus = np.copy(params)
        p_minus = np.copy(params)
        p_plus[i] += epsilon
        p_minus[i] -= epsilon
        g_plus = func(p_plus, *args)[1]
        g_minus = func(p_minus, *args)[1]
        hessian[:, i] = (g_plus - g_minus) / (2 * epsilon)
    return (hessian + hessian.T) / 2

def generate_emission(x, beta, dist_type, dist_params, seed):
    np.random.seed(seed)
    eta = np.dot(x, beta)
    if dist_type.lower() == 'poisson':
        return poisson.rvs(np.exp(eta))
    elif dist_type.lower() == 'binomial':
        n_trials = dist_params.get('n', 10) if dist_params else 10
        p_success = 1 / (1 + np.exp(-eta))
        return binom.rvs(n_trials, p_success)
    elif dist_type.lower() == 'negbinom':
        r_param = dist_params.get('r', 1) if dist_params else 1
        mu = np.exp(eta)
        p_nb = r_param / (r_param + mu)
        return nbinom.rvs(r_param, p_nb)
    else:
        raise ValueError(f"Desteklenmeyen dağılım: {dist_type}")

# REVIZYON: e_discrete_ll fonksiyonu artık MATLAB'daki gibi Hd (Hessian Diagonal) hesaplıyor ve döndürüyor
def e_discrete_ll(Y, X, beta, weights, dist_type='poisson', dist_params=None):
    eta = np.clip(X @ beta.T if beta.ndim > 1 else X @ beta, -500, 500)
    
    # Boyut uyumsuzluklarını önlemek için Y'yi düzeltiyoruz
    Y_flat = Y.flatten()
    weights_flat = weights.flatten()
    eta_flat = eta.flatten()
    
    if dist_type.lower() == 'poisson':
        lambda_ = np.exp(eta_flat)
        lleach = -Y_flat * eta_flat + lambda_ + gammaln(Y_flat + 1)
        r = weights_flat * (lambda_ - Y_flat)
        Hd = lambda_ * weights_flat  # Poisson için Hessian diyagonali
        
    elif dist_type.lower() == 'binomial':
        n_trials = dist_params.get('n', 10) if dist_params else 10
        p_success = 1 / (1 + np.exp(-eta_flat))
        lleach = -gammaln(n_trials + 1) + gammaln(Y_flat + 1) + gammaln(n_trials - Y_flat + 1) \
                 - Y_flat * np.log(p_success + 1e-15) - (n_trials - Y_flat) * np.log(1 - p_success + 1e-15)
        r = weights_flat * (n_trials * p_success - Y_flat)
        Hd = weights_flat * n_trials * p_success * (1 - p_success)  # Binomial için Hessian diyagonali
        
    elif dist_type.lower() == 'negbinom':
        r_param = dist_params.get('r', 1) if dist_params else 1
        mu = np.exp(eta_flat)
        p_nb = r_param / (r_param + mu)
        lleach = -gammaln(Y_flat + r_param) + gammaln(Y_flat + 1) + gammaln(r_param) \
                 - Y_flat * np.log(1 - p_nb + 1e-15) - r_param * np.log(p_nb + 1e-15)
        r = weights_flat * r_param * (mu - Y_flat) / (r_param + mu)
        Hd = weights_flat * mu * (1 + mu / r_param)  # Negative Binomial için Hessian diyagonali
        
    return np.sum(lleach * weights_flat), r @ X, Hd

# REVIZYON: m_discrete_ll fonksiyonu artık MATLAB'daki gibi H (Analitik Hessian) matrisini hesaplıyor ve döndürüyor
def m_discrete_ll(beta, Y, X, qf_diag, weights, dist_type, dist_params):
    ll, g0, Hd = e_discrete_ll(Y, X, beta, weights, dist_type, dist_params)
    dmu = qf_diag * beta
    
    # MATLAB'daki "Y = bsxfun(@times, sqrt(Hd(:)), X); H = Y'*Y + qf;" mantığının Python (NumPy) karşılığı
    # Hd (Hessian diyagonali) kullanılarak analitik Hessian matrisi hesaplanıyor
    X_weighted = X * np.sqrt(Hd)[:, np.newaxis]
    H = X_weighted.T @ X_weighted + np.diag(qf_diag)
    
    return ll + 0.5 * np.sum(beta * dmu), g0 + dmu, H