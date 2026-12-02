"""
Module 5: Class-conditional (Mondrian) Conformal Prediction.

Provides distribution-free coverage guarantees with separate error rates
for legitimate and fraudulent transactions.
"""

import numpy as np


def compute_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute the finite-sample-corrected conformal quantile.

    q_k = quantile at level ceil((n_k + 1) * (1 - alpha_k)) / n_k
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return 1.0
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float(np.max(scores))
    sorted_scores = np.sort(scores)
    return float(sorted_scores[rank - 1])


def predict_sets(probabilities: np.ndarray, q_legit: float, q_fraud: float):
    """Determine prediction sets and confidence statuses for calibrated fraud probabilities.

    s_legit = p
    s_fraud = 1 - p
    legit included if s_legit <= q_legit
    fraud included if s_fraud <= q_fraud
    """
    p = np.asarray(probabilities, dtype=float)
    s_legit = p
    s_fraud = 1.0 - p

    in_legit = s_legit <= q_legit
    in_fraud = s_fraud <= q_fraud

    statuses = []
    sets = []
    for l_in, f_in in zip(in_legit, in_fraud):
        curr_set = []
        if l_in:
            curr_set.append("legit")
        if f_in:
            curr_set.append("fraud")

        if l_in and not f_in:
            stat = "confident_legit"
        elif f_in and not l_in:
            stat = "confident_fraud"
        elif l_in and f_in:
            stat = "uncertain"
        else:
            stat = "unusual"

        statuses.append(stat)
        sets.append(curr_set)

    return statuses, sets, in_legit, in_fraud


def combined_decision_policy(
    prob: np.ndarray,
    amount: np.ndarray,
    statuses: list,
    review_cost: float = 5.0
) -> list:
    """Combined decision policy:
    action = REVIEW if (prob * amount > review_cost) or (status != 'confident_legit')
    else PASS.
    """
    prob = np.asarray(prob, dtype=float)
    amount = np.asarray(amount, dtype=float)
    actions = []
    for p_i, a_i, st in zip(prob, amount, statuses):
        cost_flag = (p_i * a_i) > review_cost
        if cost_flag or st != "confident_legit":
            actions.append("REVIEW")
        else:
            actions.append("PASS")
    return actions
