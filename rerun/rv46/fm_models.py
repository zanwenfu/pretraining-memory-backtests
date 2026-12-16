"""Score models: Dixon-Coles with time decay (fitted on past results only), and a market-implied score model
(goal rates chosen so that the model reproduces the liquid match-result and total-goals prices).

Both return a score matrix P[i, j] = P(home scores i, away scores j), i, j = 0..MAXG.
"""
import numpy as np
from scipy import optimize, special

MAXG = 10
G = np.arange(MAXG + 1)
LOGFACT = special.gammaln(G + 1)


def poisson_matrix(lam, mu, rho=0.0):
    """Independent Poisson goals with the Dixon-Coles low-score correction (rho), renormalised."""
    ph = np.exp(G * np.log(lam) - lam - LOGFACT)
    pa = np.exp(G * np.log(mu) - mu - LOGFACT)
    m = np.outer(ph, pa)
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def bivariate_poisson_matrix(l1, l2, l3, p_diag=0.0):
    """Karlis-Ntzoufras bivariate Poisson (shared component l3) with diagonal inflation p_diag
    (extra probability spread over the draws 0-0..3-3 in proportion to a Poisson-like weight)."""
    m = np.zeros((MAXG + 1, MAXG + 1))
    for i in G:
        for j in G:
            k = np.arange(min(i, j) + 1)
            m[i, j] = np.exp(-(l1 + l2 + l3)) * np.sum(
                np.exp(-special.gammaln(i - k + 1) - special.gammaln(j - k + 1) - special.gammaln(k + 1)
                       + (i - k) * np.log(l1) + (j - k) * np.log(l2) + k * np.log(max(l3, 1e-12))))
    m /= m.sum()
    if p_diag > 0:
        d = np.zeros_like(m)
        w = np.array([0.4, 0.35, 0.2, 0.05])
        for t in range(4):
            d[t, t] = w[t]
        m = (1 - p_diag) * m + p_diag * d
    return m


# ----------------------------------------------------------------------------------------------------------
# Dixon-Coles with exponential time decay (Dixon & Coles 1997): weight exp(-xi * age in days)
# ----------------------------------------------------------------------------------------------------------

class DixonColes:
    def __init__(self, xi=0.0019, ridge=0.5):
        self.xi, self.ridge = xi, ridge

    def fit(self, home, away, hg, ag, age_days, prior=None, neutral=None, weight=None):
        """home, away: team names; hg, ag: goals (may be fractional, e.g. xG); age_days: days before the forecast date.
        prior: optional dict team -> (attack, defence) prior means for the L2 penalty (default 0 for every team).
        neutral: optional booleans (no home advantage for that match); weight: optional extra match weights."""
        teams = sorted(set(home) | set(away))
        idx = {t: i for i, t in enumerate(teams)}
        h = np.array([idx[t] for t in home]); a = np.array([idx[t] for t in away])
        x = np.asarray(hg, float); y = np.asarray(ag, float)
        w = np.exp(-self.xi * np.asarray(age_days, float))
        if weight is not None:
            w = w * np.asarray(weight, float)
        hf = np.ones(len(x)) if neutral is None else 1.0 - np.asarray(neutral, float)
        n = len(teams)
        pa = np.array([(prior or {}).get(t, (0.0, 0.0))[0] for t in teams])
        pd_ = np.array([(prior or {}).get(t, (0.0, 0.0))[1] for t in teams])
        integer = (x == np.round(x)) & (y == np.round(y))
        c00 = integer & (x == 0) & (y == 0); c01 = integer & (x == 0) & (y == 1)
        c10 = integer & (x == 1) & (y == 0); c11 = integer & (x == 1) & (y == 1)

        def nll(p):
            att, dfn, base, hfa, rho = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], p[2 * n + 2]
            ll = base + hfa * hf + att[h] + dfn[a]
            lm = base + att[a] + dfn[h]
            lam, mu = np.exp(ll), np.exp(lm)
            tau = np.ones_like(lam); dl = np.zeros_like(lam); dm = np.zeros_like(lam); dr = np.zeros_like(lam)
            tau[c00] = 1 - lam[c00] * mu[c00] * rho; dl[c00] = -mu[c00] * rho; dm[c00] = -lam[c00] * rho; dr[c00] = -lam[c00] * mu[c00]
            tau[c01] = 1 + lam[c01] * rho; dl[c01] = rho; dr[c01] = lam[c01]
            tau[c10] = 1 + mu[c10] * rho; dm[c10] = rho; dr[c10] = mu[c10]
            tau[c11] = 1 - rho; dr[c11] = -1.0
            tau = np.clip(tau, 1e-10, None)
            f = x * ll - lam + y * lm - mu + np.log(tau)
            # derivatives of each match's log-likelihood with respect to its two linear predictors and rho
            gl = w * (x - lam + dl * lam / tau)
            gm = w * (y - mu + dm * mu / tau)
            gr = np.sum(w * dr / tau)
            g_att = np.bincount(h, gl, n) + np.bincount(a, gm, n)
            g_dfn = np.bincount(a, gl, n) + np.bincount(h, gm, n)
            val = -(w * f).sum() + self.ridge * (np.sum((att - pa) ** 2) + np.sum((dfn - pd_) ** 2)) + 100.0 * np.mean(att) ** 2
            grad = np.concatenate([-g_att + 2 * self.ridge * (att - pa) + 200.0 * np.mean(att) / n,
                                   -g_dfn + 2 * self.ridge * (dfn - pd_),
                                   [-(gl.sum() + gm.sum()), -(gl * hf).sum(), -gr]])
            return val, grad

        mean_g = (np.sum(w * x) + np.sum(w * y)) / (2 * w.sum())
        p0 = np.concatenate([pa, pd_, [np.log(mean_g), 0.2, -0.05]])
        bounds = [(-3, 3)] * (2 * n) + [(-3, 3), (-1, 1), (-0.3, 0.3)]
        res = optimize.minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000})
        p = res.x
        self.teams, self.idx = teams, idx
        self.att, self.dfn, self.base, self.hfa, self.rho = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], p[2 * n + 2]
        self.converged = bool(res.success)
        self._nll = nll
        self.prior = dict(prior or {})  # teams with no match in the training window fall back to their prior
        return self

    def strengths(self):
        return {t: (float(self.att[i]), float(self.dfn[i])) for t, i in self.idx.items()}

    def rates(self, home, away, neutral=False):
        ah, dh = (self.att[self.idx[home]], self.dfn[self.idx[home]]) if home in self.idx else self.prior.get(home, (0.0, 0.0))
        aa, da = (self.att[self.idx[away]], self.dfn[self.idx[away]]) if away in self.idx else self.prior.get(away, (0.0, 0.0))
        hfa = 0.0 if neutral else self.hfa
        return float(np.exp(self.base + hfa + ah + da)), float(np.exp(self.base + aa + dh))

    def matrix(self, home, away, neutral=False):
        lam, mu = self.rates(home, away, neutral)
        return poisson_matrix(lam, mu, self.rho)


# ----------------------------------------------------------------------------------------------------------
# Market-implied score model: invert the liquid markets
# ----------------------------------------------------------------------------------------------------------

def wdl(m):
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


def p_over(m, line):
    tot = G[:, None] + G[None, :]
    return float(m[tot > line].sum())


def implied_rates(p_wdl, overs, rho=None, w_total=1.0):
    """Fit (lambda, mu[, rho]) so the Dixon-Coles matrix matches de-vigged market probabilities.
    p_wdl: (home, draw, away) probabilities (sum 1) or None; overs: dict line -> P(total goals > line).
    Loss: squared error on the probabilities (the three result probabilities and each over line).
    If rho is None it is fitted too (bounded to [-0.2, 0.2]); otherwise held fixed."""
    lines = sorted(overs)
    target_o = np.array([overs[k] for k in lines])

    def loss(p):
        lam, mu = np.exp(p[0]), np.exp(p[1])
        r = p[2] if rho is None else rho
        m = poisson_matrix(lam, mu, r)
        e = 0.0
        if p_wdl is not None:
            e += np.sum((wdl(m) - p_wdl) ** 2)
        if lines:
            e += w_total * np.sum((np.array([p_over(m, k) for k in lines]) - target_o) ** 2)
        return e

    p0 = [np.log(1.4), np.log(1.1)] + ([-0.05] if rho is None else [])
    bounds = [(np.log(0.05), np.log(6)), (np.log(0.05), np.log(6))] + ([(-0.2, 0.2)] if rho is None else [])
    res = optimize.minimize(loss, p0, method="L-BFGS-B", bounds=bounds)
    lam, mu = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    r = float(res.x[2]) if rho is None else rho
    return lam, mu, r, float(res.fun)


def market_probs(m, keys):
    """The model's probability for each extra-market outcome label (see src/extra.py)."""
    i, j = np.meshgrid(G, G, indexing="ij")
    out = []
    for k in keys:
        if k == "btts":
            out.append(m[1:, 1:].sum())
        elif ">" in k:
            s, line = k[0], float(k[2:])
            d = i - j if s == "H" else j - i
            out.append(m[d > line].sum())
        else:
            s, line = k[0], float(k[5:])
            g = i if s == "H" else j
            out.append(m[g > line].sum())
    return np.array(out)


def implied_rates_rich(p_wdl, overs, extra, group_weights=False):
    """implied_rates with more of Kalshi's busy markets: goal difference (k "H>1.5"), each team's goals ("Hover1.5") and
    both teams to score ("btts"); extra maps those labels to market probabilities.
    Loss: squared error on the probabilities. group_weights=False: every contract counts once. True: each market type
    (result, total goals, goal difference, team goals, both score) has the same total weight, split over its contracts."""
    groups = []
    if p_wdl is not None:
        groups.append(("wdl", None, np.asarray(p_wdl)))
    if overs:
        lines = sorted(overs)
        groups.append(("over", lines, np.array([overs[k] for k in lines])))
    for name, pick in (("spread", lambda k: ">" in k), ("team", lambda k: "over" in k), ("btts", lambda k: k == "btts")):
        ks = sorted(k for k in extra if pick(k))
        if ks:
            groups.append((name, ks, np.array([extra[k] for k in ks])))

    def loss(p):
        m = poisson_matrix(np.exp(p[0]), np.exp(p[1]), p[2])
        e = 0.0
        for name, ks, target in groups:
            if name == "wdl":
                pred = wdl(m)
            elif name == "over":
                pred = np.array([p_over(m, k) for k in ks])
            else:
                pred = market_probs(m, ks)
            sq = np.sum((pred - target) ** 2)
            e += sq / len(target) if group_weights else sq
        return e

    res = optimize.minimize(loss, [np.log(1.4), np.log(1.1), -0.05], method="L-BFGS-B",
                            bounds=[(np.log(0.05), np.log(6)), (np.log(0.05), np.log(6)), (-0.2, 0.2)])
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.x[2]), float(res.fun)
