"""Pure interval-compatible route planning; no files, GT, or import-time work.

For every thermal wave, duration and atmosphere remain exact. A batch contains
at most ``capacity`` centers spanning at most ``2 * halfwidth``. Its executed
temperature is the midpoint of its minimum and maximum predicted centers.
All selectors use the same exact fixed-set minimum-run packing policy.

Callers must set numerical-library thread limits before calling ``plan`` with
method='milp'. SciPy/NumPy are imported only inside that branch; HiGHS threads=1.
"""
from bisect import insort
from collections import defaultdict
from math import ceil, exp, isfinite, log
from time import monotonic

VERSION = 'condmsp-0.1'
RESOURCES = ('trials', 'runs', 'hours')


def _limits(resource, budget, limits):
    out = {k: None for k in RESOURCES}
    if limits is not None:
        unknown = set(limits) - set(RESOURCES)
        if unknown:
            raise ValueError(('unknown budget fields', sorted(unknown)))
        out.update(limits)
    if resource is not None:
        if resource not in RESOURCES or budget is None:
            raise ValueError(('resource/budget', resource, budget))
        if out[resource] is not None and out[resource] != budget:
            raise ValueError('conflicting resource and limits budgets')
        out[resource] = budget
    elif budget is not None:
        raise ValueError('budget requires resource')
    for k, v in out.items():
        if v is not None and (not isfinite(float(v)) or v < 0):
            raise ValueError(('invalid budget', k, v))
    return out


def _fits(totals, limits):
    return all(v is None or totals[k] <= v + 1e-9 for k, v in limits.items())


def _nrun(records, width, capacity):
    """Exact minimum count for sorted (center, ID, route-index) records."""
    n = len(records)
    count = left = 0
    while left < n:
        right = left + 1
        while right < min(n, left + capacity) and records[right][0] - records[left][0] <= width:
            right += 1
        count += 1
        left = right
    return count


class _Context:
    def __init__(self, routes, halfwidth, profiles, capacity, overhead, weights=None):
        self.routes = list(routes)
        if not isfinite(float(halfwidth)) or halfwidth < 0:
            raise ValueError('halfwidth must be finite and nonnegative')
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError('capacity must be a positive integer')
        if not isfinite(float(overhead)) or overhead < 0:
            raise ValueError('overhead must be finite and nonnegative')
        self.halfwidth, self.width = float(halfwidth), 2. * float(halfwidth)
        self.capacity, self.overhead = capacity, float(overhead)
        ids = [r['id'] for r in self.routes]
        if len(set(ids)) != len(ids):
            raise ValueError('route IDs must be unique within a target')
        self.stages = []
        self.signatures = []
        for r in self.routes:
            if not isinstance(r['H'], int) or r['H'] < 0:
                raise ValueError(('invalid thermal count', r['id']))
            pp = [r['program']] * r['H'] if profiles is None else profiles[r['id']]
            if len(pp) != r['H']:
                raise ValueError(('profile/thermal count mismatch', r['id']))
            stages = []
            canonical = []
            for h, p in enumerate(pp):
                if len(p) != 3 or not all(isfinite(float(v)) for v in p[:2]) or p[1] < 0:
                    raise ValueError(('invalid stage', r['id'], h, p))
                temperature, duration, atmosphere = float(p[0]), float(p[1]), str(p[2])
                block = (duration, atmosphere, h)
                stages.append((block, temperature))
                canonical.append((temperature, duration, atmosphere))
            self.stages.append(stages)

            self.signatures.append((tuple(r['program']), r['H']) if profiles is None else tuple(canonical))
        if not self.routes:
            self.u, self.priority, self.log_scale = [], [], None
        elif weights is None:
            lp = []
            for r in self.routes:
                if r['j'] <= 0 or not isfinite(float(r['log_pp_mass'])):
                    raise ValueError(('invalid utility inputs', r['id']))
                lp.append(float(r['log_pp_mass']) - log(r['j']))
            self.log_scale = max(lp)
            self.priority = lp
            self.u = [exp(v - self.log_scale) for v in lp]
        else:
            vv = [float(weights[r['id']]) for r in self.routes]
            if any(not isfinite(v) or v < 0 for v in vv):
                raise ValueError('weights must be finite and nonnegative')
            scale = max(vv)
            self.log_scale = log(scale) if scale > 0 else None
            self.priority = [log(v) if v > 0 else float('-inf') for v in vv]
            self.u = [v / scale if scale > 0 else 0. for v in vv]

    def ordered(self, method='utility'):
        if method == 'ordered':
            return list(range(len(self.routes)))
        def tie(i):
            r = self.routes[i]
            return (r.get('k', 1), r.get('j', 1), str(r['id']))
        if method == 'utility':
            return sorted(range(len(self.routes)), key=lambda i: (-self.priority[i], *tie(i)))
        if method == 'depth':
            return sorted(range(len(self.routes)), key=tie)
        if method == 'breadth':
            return sorted(range(len(self.routes)), key=lambda i: (tie(i)[1], tie(i)[0], tie(i)[2]))
        raise ValueError(('unknown ordering', method))

    def allocation(self, indices):
        groups = defaultdict(list)
        for i in indices:
            for block, temperature in self.stages[i]:
                groups[block].append((temperature, str(self.routes[i]['id']), i))
        runs = []
        for block in sorted(groups, key=lambda b: (b[2], b[0], b[1])):
            duration, atmosphere, wave = block
            records = sorted(groups[block])
            left = 0
            while left < len(records):
                right = left + 1
                while right < min(len(records), left + self.capacity) and records[right][0] - records[left][0] <= self.width:
                    right += 1
                batch = records[left:right]
                low, high = batch[0][0], batch[-1][0]
                temperature = low + (high - low) / 2.
                runs.append({'wave': wave + 1, 'program': [temperature, duration, atmosphere],
                             'members': [self.routes[v[2]]['id'] for v in batch],
                             'hours': self.overhead + duration,
                             'center_min': low, 'center_max': high,
                             'intersection': [high - self.halfwidth, low + self.halfwidth]})
                left = right
        return {'runs': runs, 'totals': {'trials': len(indices), 'runs': len(runs),
                                         'hours': sum(r['hours'] for r in runs)}}

    def candidate_addition(self, groups, totals, add):
        changed = {}
        for i in add:
            for block, temperature in self.stages[i]:
                if block not in changed:
                    changed[block] = list(groups.get(block, ()))
                insort(changed[block], (temperature, str(self.routes[i]['id']), i))
        new = dict(totals)
        new['trials'] += len(add)
        for block, records in changed.items():
            delta = _nrun(records, self.width, self.capacity) - _nrun(groups.get(block, ()), self.width, self.capacity)
            if delta < 0:
                raise AssertionError('adding a stage cannot reduce optimal fixed-set run count')
            new['runs'] += delta
            new['hours'] += delta * (self.overhead + block[0])
        return changed, new

    def greedy(self, method, limits):
        chosen, groups = [], {}
        totals = {'trials': 0, 'runs': 0, 'hours': 0.}
        for i in self.ordered(method):
            changed, new = self.candidate_addition(groups, totals, [i])
            if _fits(new, limits):
                chosen.append(i)
                groups.update(changed)
                totals = new
        return chosen

    def bundle(self, limits):
        """Same-profile prefix proposals, priced by exact range packing.

        This does not pretend that interval compatibility is an equivalence
        class. Candidate bundles retain identical complete predicted profiles;
        their incremental cost can benefit from already selected nearby ones.
        """
        classes = defaultdict(list)
        for i in range(len(self.routes)):
            classes[self.signatures[i]].append(i)
        order = {i: j for j, i in enumerate(self.ordered('utility'))}
        for rr in classes.values():
            rr.sort(key=order.__getitem__)
        cursor = {key: 0 for key in classes}
        chosen, groups = [], {}
        totals = {'trials': 0, 'runs': 0, 'hours': 0.}
        resource = 'hours' if limits['hours'] is not None else ('runs' if limits['runs'] is not None else 'trials')
        while True:
            best = None
            for key, rr in classes.items():
                start = cursor[key]
                utility = 0.
                if start == len(rr):
                    continue
                affected = dict.fromkeys(block for block, _ in self.stages[rr[start]])
                tentative_groups = {block: list(groups.get(block, ())) for block in affected}
                original_counts = {block: _nrun(records, self.width, self.capacity)
                                   for block, records in tentative_groups.items()}
                for n, i in enumerate(rr[start:], 1):
                    if limits['trials'] is not None and len(chosen) + n > limits['trials']:
                        break
                    utility += self.u[i]
                    for block, temperature in self.stages[i]:
                        insort(tentative_groups[block], (temperature, str(self.routes[i]['id']), i))


                    new = dict(totals)
                    new['trials'] += n
                    incremental_by_duration = defaultdict(int)
                    for block in affected:
                        delta_runs = (_nrun(tentative_groups[block], self.width, self.capacity)
                                      - original_counts[block])
                        new['runs'] += delta_runs
                        incremental_by_duration[block[0]] += delta_runs
                    delta_hours = sum(count * (self.overhead + duration)
                                      for duration, count in incremental_by_duration.items())
                    new['hours'] += delta_hours
                    if not _fits(new, limits):
                        break


                    delta = {'trials': n, 'runs': new['runs']-totals['runs'],
                             'hours': delta_hours}[resource]
                    r = self.routes[i]
                    score = (delta == 0, utility if delta == 0 else utility / delta,
                             utility, -n, -r.get('k', 1), -r.get('j', 1))
                    if best is None or score > best[0]:
                        best = (score, key, n, rr[start:start+n],
                                {block: list(tentative_groups[block]) for block in affected}, new)
            if best is None:
                return chosen
            _, key, n, add, changed, totals = best
            chosen.extend(add)
            groups.update(changed)
            cursor[key] += n


def fixed_allocation(selected, halfwidth=0., profiles=None, capacity=8, overhead=2.):
    """Deterministic exact minimum-run allocation for a fixed route set.

    Returns {'runs': [...], 'totals': {'trials': int, 'runs': int, 'hours': float}}.
    It uses no reference data. Run count and hours are simultaneously minimal
    because each independent (duration, atmosphere, wave) block has fixed cost.
    """
    context = _Context(selected, halfwidth, profiles, capacity, overhead)
    return context.allocation(list(range(len(context.routes))))


def _milp(context, limits, time_limit):
    import warnings
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    start = monotonic()
    n = len(context.routes)
    baseline = context.greedy('utility', limits)
    baseline_value = sum(context.u[i] for i in baseline)
    if n == 0 or (limits['runs'] is None and limits['hours'] is None):
        return baseline, {'status': 0, 'message': 'exact trial-only ordering or empty pool',
                          'certified': True, 'gap': 0., 'solver_gap': 0.,
                          'upper_bound': baseline_value, 'raw_incumbent': baseline_value,
                          'final_objective': baseline_value, 'selected_from': 'utility',
                          'fallback': False, 'seconds': monotonic()-start,
                          'objective_gain_over_utility': 0., 'variables': n, 'nodes': 0}
    bundle = context.bundle(limits)
    candidates = [(baseline_value, 'utility', baseline),
                  (sum(context.u[i] for i in bundle), 'bundle', bundle)]
    grouped = defaultdict(lambda: defaultdict(list))
    for i, stages in enumerate(context.stages):
        for block, temperature in stages:
            grouped[block][temperature].append(i)


    ub = [1.] * n
    integer = [1] * n
    run_variables = []
    rows, cols, values, lower, upper = [], [], [], [], []
    neighborhoods = assignment_variables = 0
    def variable(bound, integral=True):
        index = len(ub)
        ub.append(float(bound))
        integer.append(int(integral))
        return index
    def constraint(entries, lo=-np.inf, hi=0.):
        row = len(lower)
        lower.append(lo); upper.append(hi)
        for col, value in entries:
            rows.append(row); cols.append(col); values.append(value)
    for block, by_temperature in sorted(grouped.items()):
        centers = sorted(by_temperature)
        windows = []
        right = 0
        previous_right = -1
        for left, temperature in enumerate(centers):
            right = max(right, left)
            while right + 1 < len(centers) and centers[right+1] - temperature <= context.width:
                right += 1
            if right > previous_right:
                windows.append((left, right))
                previous_right = right
        neighborhoods += len(windows)
        if len(windows) == 1:


            members = [i for temperature in centers for i in by_temperature[temperature]]
            y = variable(ceil(len(members) / context.capacity))
            run_variables.append((y, context.overhead + block[0]))
            constraint([(i, 1.) for i in members] + [(y, -float(context.capacity))])
            continue
        demand_terms = [[] for _ in centers]
        for left, right in windows:
            maximum = sum(len(by_temperature[centers[j]]) for j in range(left, right+1))
            y = variable(ceil(maximum / context.capacity))
            run_variables.append((y, context.overhead + block[0]))
            capacity_terms = [(y, -float(context.capacity))]
            for j in range(left, right+1):


                z = variable(len(by_temperature[centers[j]]), integral=False)
                assignment_variables += 1
                demand_terms[j].append((z, 1.))
                capacity_terms.append((z, 1.))
            constraint(capacity_terms)
        for j, temperature in enumerate(centers):
            constraint(demand_terms[j] + [(i, -1.) for i in by_temperature[temperature]], lo=0., hi=0.)
    identical = defaultdict(list)
    for i, signature in enumerate(context.signatures):
        identical[signature].append(i)
    utility_order = {i: j for j, i in enumerate(context.ordered('utility'))}
    for rr in identical.values():
        rr.sort(key=utility_order.__getitem__)
        for a, b in zip(rr, rr[1:]):
            constraint([(b, 1.), (a, -1.)])
    if limits['trials'] is not None:
        constraint([(i, 1.) for i in range(n)], hi=float(limits['trials']))
    if limits['runs'] is not None:
        constraint([(y, 1.) for y, _ in run_variables], hi=float(limits['runs']))
    if limits['hours'] is not None:
        constraint(run_variables, hi=float(limits['hours']))
    nv = len(ub)
    matrix = csc_matrix((np.array(values, dtype=float),
                         (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
                        shape=(len(lower), nv))
    scale = 10000.
    objective = np.r_[-scale * np.asarray(context.u), np.zeros(nv-n)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        result = milp(objective, integrality=np.asarray(integer),
                      bounds=Bounds(np.zeros(nv), np.asarray(ub)),
                      constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
                      options={'time_limit': float(time_limit), 'mip_rel_gap': 1e-9,
                               'presolve': False, 'threads': 1, 'random_seed': 0,
                               'mip_feasibility_tolerance': 1e-8})
    raw_value = None
    if result.x is not None:
        indices = np.flatnonzero(result.x[:n] > .5).tolist()
        reconstructed = context.allocation(indices)
        if not _fits(reconstructed['totals'], limits):
            raise AssertionError(('infeasible reconstructed MILP route set', reconstructed['totals'], limits))
        raw_value = sum(context.u[i] for i in indices)
        candidates.append((raw_value, 'milp', indices))
    best = max(candidates, key=lambda item: item[0])
    bound = getattr(result, 'mip_dual_bound', None)
    bound = None if bound is None or not isfinite(float(bound)) else float(-bound / scale)
    raw_gap = getattr(result, 'mip_gap', None)
    raw_gap = None if raw_gap is None or not isfinite(float(raw_gap)) else float(raw_gap)
    tolerance = max(1e-7, abs(bound or 0.) * 1e-8)
    certified = bound is not None and best[0] >= bound - tolerance
    if bound is not None and best[0] > bound + max(1e-6, abs(bound)*1e-7):
        raise AssertionError(('incumbent exceeds solver upper bound', best[0], bound))
    gap = None if bound is None else max(0., bound - best[0]) / max(abs(best[0]), 1e-12)
    return best[2], {'status': int(result.status), 'message': str(result.message),
                     'certified': bool(certified), 'gap': gap, 'solver_gap': raw_gap,
                     'upper_bound': bound, 'raw_incumbent': raw_value,
                     'final_objective': best[0], 'selected_from': best[1],
                     'fallback': best[1] != 'milp', 'seconds': monotonic()-start,
                     'objective_gain_over_utility': best[0]-baseline_value,
                     'variables': nv, 'route_variables': n,
                     'integer_variables': sum(integer),
                     'assignment_variables': assignment_variables,
                     'run_variables': len(run_variables), 'neighborhoods': neighborhoods,
                     'constraints': len(lower),
                     'nodes': int(getattr(result, 'mip_node_count', 0) or 0)}


def plan(routes, method='milp', halfwidth=0., profiles=None, resource=None,
         budget=None, limits=None, capacity=8, overhead=2., time_limit=2., weights=None):
    """Select complete routes and return their executable common-point schedule.

    ``limits`` accepts any subset of trials/runs/hours, with None meaning free.
    ``resource,budget`` is a convenient single-budget alternative. ``profiles``
    maps route IDs to predicted stage [T,t,a] lists; None repeats r['program'].
    Methods: utility/depth/breadth/ordered, bundle (alias bundle_utility), milp.
    ``weights`` optionally overrides pi/j and is normalized per input pool.

    MILP certificates concern additive surrogate utility, never recovery or
    physical synthesis success. All solver timeouts and fallback are exposed.
    """
    started = monotonic()
    limits = _limits(resource, budget, limits)
    context = _Context(routes, halfwidth, profiles, capacity, overhead, weights)
    if method == 'milp':
        if not isfinite(float(time_limit)) or time_limit <= 0:
            raise ValueError('time_limit must be positive')
        chosen, solver = _milp(context, limits, time_limit)
    else:
        chosen = context.bundle(limits) if method in ('bundle', 'bundle_utility') else context.greedy(method, limits)
        solver = {'status': 'heuristic', 'certified': False, 'gap': None,
                  'solver_gap': None, 'upper_bound': None, 'fallback': False,
                  'selected_from': method, 'seconds': monotonic()-started}
    allocation = context.allocation(chosen)
    if not _fits(allocation['totals'], limits):
        raise AssertionError(('budget violation', allocation['totals'], limits))
    return {'selected': [context.routes[i] for i in chosen],
            'selected_ids': [context.routes[i]['id'] for i in chosen],
            **allocation, 'objective': sum(context.u[i] for i in chosen),
            'objective_log_scale': context.log_scale,
            'solver': solver, 'method': method, 'halfwidth': float(halfwidth),
            'limits': limits, 'capacity': capacity, 'overhead': float(overhead),
            'version': VERSION, 'seconds': monotonic()-started}
