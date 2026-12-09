import numpy as np


def se2_exp(value):
    theta, vx, vy = np.asarray(value, dtype=np.float64)
    if abs(theta) < 1e-8:
        a, b = 1-theta*theta/6, theta/2-theta**3/24
    else:
        a, b = np.sin(theta)/theta, (1-np.cos(theta))/theta
    result = np.eye(3)
    result[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    result[:2, 2] = np.array([[a, -b], [b, a]]) @ [vx, vy]
    return result


def se2_log(matrix):
    theta = np.arctan2(matrix[1, 0], matrix[0, 0])
    if abs(theta) < 1e-8:
        a, b = 1-theta*theta/6, theta/2-theta**3/24
    else:
        a, b = np.sin(theta)/theta, (1-np.cos(theta))/theta
    velocity = np.linalg.solve(np.array([[a, -b], [b, a]]), matrix[:2, 2])
    return np.r_[theta, velocity]


def residual_squared(target, source, transform):
    error = source @ transform[:2, :2].T + transform[:2, 2] - target
    return np.sum(error*error, axis=1)


def energy(target, source, transform, nu):
    return float(np.sum(-np.expm1(-residual_squared(target, source, transform)/(2*nu*nu))))


def weighted_fit(target, source, weights):
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0:
        return None
    w = weights/total
    if np.count_nonzero(w > np.finfo(float).eps) < 2:
        return None
    sx, sy = np.sum(source*w[:, None], axis=0), np.sum(target*w[:, None], axis=0)
    x, y = source-sx, target-sy
    covariance = (x*w[:, None]).T @ y
    u, singular, vt = np.linalg.svd(covariance)
    if singular[0] <= np.finfo(float).eps*max(1.,np.linalg.norm(x)*np.linalg.norm(y)):
        return None
    correction = np.eye(2)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    result = np.eye(3)
    result[:2, :2] = rotation
    result[:2, 2] = sy-rotation@sx
    return result


def derive_scales(target, source, support):
    support = np.asarray(support, dtype=np.float64).reshape(-1, 2)
    if len(support) < 2:
        support = target
    distances = np.linalg.norm(support[:, None]-support[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    k = min(6, len(support)-1)
    spacing = float(np.median(np.median(np.sort(distances, axis=1)[:, :k], axis=1)))
    initial_median = float(np.median(np.linalg.norm(target-source, axis=1)))
    numerical_floor = np.sqrt(np.finfo(float).eps)*max(1.,float(np.max(np.ptp(support, axis=0))))
    nu_min = max(spacing/(3*np.sqrt(3)), numerical_floor)
    nu_max = max(3*initial_median, nu_min)
    return nu_max, nu_min, {'initial_residual_median':initial_median,
        'support_spacing_median':spacing,'spacing_neighbors':k,
        'numerical_scale_floor':numerical_floor}


def fit_planar_welsch(target_xy, source_xy, target_support=None,
                      max_iterations=1000, tolerance=1e-5, anderson_history=5):
    target = np.asarray(target_xy, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source_xy, dtype=np.float64).reshape(-1, 2)
    result4 = np.eye(4)
    info = {'solver':'Welsch-MM with safeguarded Anderson acceleration',
            'fixed_correspondences':True,'stages':[],'aa_accepted':0}
    if len(target) != len(source):
        raise ValueError('Mismatched correspondence counts')
    if len(target) < 2:
        return result4, 'insufficient_matches', info
    if not np.isfinite(target).all() or not np.isfinite(source).all():
        raise ValueError('Nonfinite correspondence centers')
    if max_iterations<1 or tolerance<=0 or anderson_history<0:
        raise ValueError('Invalid MM solver parameters')
    if weighted_fit(target, source, np.ones(len(source))) is None:
        return result4, 'degenerate_geometry', info
    support = target if target_support is None else target_support
    nu_max, nu_min, scales = derive_scales(target, source, support)
    info.update(scales,nu_max=nu_max,nu_min=nu_min, tolerance=tolerance,max_iterations_per_scale=max_iterations,
                anderson_history=anderson_history)
    transform = np.eye(3)
    nu = nu_max
    while True:
        history = []
        stage = {'nu':nu,'energy_start':energy(target,source,transform,nu),
                 'iterations':0,'converged':False,'energy_trace':[]}
        for iteration in range(max_iterations):
            previous = transform.copy()
            old_energy = energy(target,source,previous,nu)
            log_w = -residual_squared(target,source,previous)/(2*nu*nu)
            weights = np.exp(log_w-np.max(log_w))
            plain = weighted_fit(target,source,weights)
            if plain is None:
                stage['stop_reason']='insufficient_effective_geometry'
                break
            plain_energy = energy(target,source,plain,nu)
            energy_slack = 1e-12*max(1.,len(source))
            if plain_energy > old_energy+energy_slack:
                stage['stop_reason']='numerical_non_descent'
                break
            transform = plain
            x, g = se2_log(previous), se2_log(plain)
            f = g-x
            f[0] = np.arctan2(np.sin(f[0]),np.cos(f[0]))
            if anderson_history:
                history.append((g,f))
                history = history[-(anderson_history+1):]
                if len(history)>=2:
                    df = np.column_stack([history[j+1][1]-history[j][1] for j in range(len(history)-1)])
                    dg = np.column_stack([history[j+1][0]-history[j][0] for j in range(len(history)-1)])
                    coefficients = np.linalg.lstsq(df,f,rcond=None)[0]
                    candidate_vec = g-dg@coefficients
                    if np.isfinite(candidate_vec).all():
                        accelerated = se2_exp(candidate_vec)
                        accelerated_energy = energy(target,source,accelerated,nu)
                        if accelerated_energy < plain_energy:
                            transform = accelerated
                            info['aa_accepted'] += 1
            stage['iterations']=iteration+1
            stage['energy_trace'].append(energy(target,source,transform,nu))
            if np.linalg.norm(plain-previous,'fro') < tolerance:
                stage['converged']=True
                break
        stage['energy_end']=energy(target,source,transform,nu)
        info['stages'].append(stage)
        if nu <= nu_min:
            break
        nu = max(nu/2,nu_min)
    result4[:2,:2] = transform[:2,:2]
    result4[:2,3] = transform[:2,2]
    info['final_effective_weights'] = np.exp(-residual_squared(target,source,transform)/(2*nu_min*nu_min)).tolist()
    return result4, 'applied', info
