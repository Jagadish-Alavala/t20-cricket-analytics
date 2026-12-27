"""Shared resource curve and chase convention for the engine and Streamlit."""
import numpy as np


def raw_runs(p, balls, lost, scale=1.0):
    b, w, scale = np.asarray(balls,float), np.asarray(lost,float), np.asarray(scale,float)
    r0, f1, f2, f3, b0, b1, b2, b3, n0 = p
    f = np.maximum(1 + w*(f1 + w*(f2 + w*f3)), 0)
    beta = np.maximum(b0*(1 + w*(b1 + w*(b2 + w*b3))), 1)
    power = np.where(scale > 1.0, np.power(np.maximum(scale, 1e-6), n0 * f), 1.0)
    runs = r0 * f * scale * power * -np.expm1(-np.maximum(b,0) / (beta * power))
    return np.where(w >= 10, 0.0, runs)


def remaining(p, balls, lost, scale=1.0):
    """A wicket cannot increase available runs. Take a cumulative minimum
    over wickets at fixed balls and scoring conditions after fitting the curve.
    The minimum of increasing functions of balls is still increasing in balls.
    """
    b, w, scale = np.broadcast_arrays(balls, lost, scale)
    result = raw_runs(p,b,w,scale)
    if not np.any(w > 0):
        return result
    for prior in range(9):
        use = (w > prior) & (w < 10)
        if np.any(use):
            result[use] = np.minimum(result[use],raw_runs(p,b[use],prior,scale[use]))
    return result


def chase_probability(model, innings, need, balls, lost):
    finished = (balls <= 0) | (lost >= 10)
    result = np.where(need <= 0, 1.0, np.where(need == 1, 0.5, 0.0))
    return np.where((innings == 2) & (finished | (need <= 0)), result, model)


def log_ratio(innings, score, resources, full, target):
    need = np.asarray(target) - score
    chase = np.divide(resources,need,out=np.full(np.shape(need),np.inf),where=need>0)
    ratio = np.where(innings == 1, (score + resources) / full, chase)
    return np.log(np.clip(ratio,1e-6,1e6))


def finish_features(resources,need,balls):
    # On the final delivery a boundary is a common way to win. Model the
    # margin in units proportional to the square root of balls remaining.
    return (resources - need + .5) / np.sqrt(np.maximum(balls,1))


def probability(exponent, innings, score, resources, full, target, balls, lost, finish=None):
    logit = exponent * log_ratio(innings,score,resources,full,target)
    model = 1/(1+np.exp(-logit))
    if finish is not None:
        intercept, slope = finish
        x = finish_features(resources,target-score,balls)
        late = 1/(1+np.exp(-np.clip(intercept+slope*x,-60,60)))
        weight = np.clip((18-np.asarray(balls))/12,0,1) * (innings==2)
        model = weight*late+(1-weight)*model
    return chase_probability(model,innings,target-score,balls,lost)
