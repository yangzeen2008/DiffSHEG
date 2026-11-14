"""Bounded finite SO(3) decoder family for synthetic geometry research only.

F_tj(s,q)=Exp(q*v_j) A_j Exp(s*U_tj). Common left rotations preserve
within-free-block pairwise geodesic energy. History is immutable. The family
does not span all rotations, bracket discovery is not global feasibility, and
there is no model, GT reader, optimizer, AD or rollout integration here.
"""
import math
import time

READBACK_ATOL = 1e-11
MAX_EVALUATIONS = 350


class GeometryReject(ValueError):
    def __init__(self, code, evidence=None):
        super().__init__(code)
        self.code = code
        self.evidence = evidence or {}


def multiply(a, b):
    w,x,y,z = a
    v,i,j,k = b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def exp(vector):
    norm = math.sqrt(math.fsum(v*v for v in vector))
    f = math.sin(norm/2)/norm if norm else .5
    return (math.cos(norm/2), *(f*v for v in vector))


def distance(a, b):
    relative = multiply((a[0],-a[1],-a[2],-a[3]), b)
    return 2*math.atan2(math.sqrt(math.fsum(v*v for v in relative[1:])), abs(relative[0]))


def energy(rotations):
    count, joints = len(rotations), len(rotations[0])
    return math.fsum(2*distance(rotations[i][j],rotations[k][j])**2
                     for i in range(count) for k in range(i+1,count)
                     for j in range(joints))/(count**2*joints)


def entries(history, free):
    return tuple(distance(h,f) for h,f in zip(history[-1],free[0]))


def displacement(reference, candidate):
    return math.sqrt(math.fsum(distance(a,b)**2 for r,c in zip(reference,candidate)
                               for a,b in zip(r,c))/(len(reference)*len(reference[0])))


def _rotations(value):
    rows = tuple(tuple(tuple(float(v) for v in q) for q in row) for row in value)
    if not rows or not 1 <= len(rows[0]) <= 4 or len(rows) > 60:
        raise ValueError('Finite small geometry arrays required')
    if any(len(row)!=len(rows[0]) for row in rows):
        raise ValueError('Consistent joint count required')
    for row in rows:
        for q in row:
            if len(q)!=4 or not all(math.isfinite(v) for v in q) or abs(math.fsum(v*v for v in q)-1)>1e-10:
                raise ValueError('Unit scalar-first quaternions required')
    return rows


def decode(history, tangent_template, shift_axes, *, block_energy, cumulative_energy,
           deadline_monotonic):
    history = _rotations(history)
    template = tuple(tuple(tuple(float(v) for v in u) for u in row) for row in tangent_template)
    n, m, joints = len(history), len(template), len(history[0])
    if not 2 <= m <= 30 or n+m>60 or any(len(row)!=joints for row in template):
        raise ValueError('Continuation geometry with at most60 unique frames required')
    if any(len(u)!=3 or not all(math.isfinite(v) for v in u) for row in template for u in row):
        raise ValueError('Finite3D tangent template required')
    axes = tuple(tuple(float(v) for v in axis) for axis in shift_axes)
    if len(axes)!=joints or any(len(a)!=3 or not all(math.isfinite(v) for v in a)
        or abs(math.fsum(v*v for v in a)-1)>1e-10 for a in axes):
        raise ValueError('One fixed unit shift axis per joint required')
    if not all(math.isfinite(v) and v>=0 for v in (block_energy,cumulative_energy)):
        raise ValueError('Finite nonnegative physical target energies required')
    anchor = history[-1]
    counts = {'block':0, 'cumulative':0}

    def tick(kind):
        if time.monotonic()>=deadline_monotonic:
            raise GeometryReject('GEOMETRY_DEADLINE',dict(counts))
        if sum(counts.values())>=MAX_EVALUATIONS:
            raise GeometryReject('GEOMETRY_EVALUATION_CAP',dict(counts))
        counts[kind] += 1

    def block(scale):
        return tuple(tuple(multiply(a,exp(tuple(scale*v for v in u)))
                           for a,u in zip(anchor,row)) for row in template)

    raw = block(1.)
    baseline_entries = entries(history, raw)
    maximum_norm = max(math.sqrt(math.fsum(v*v for v in u)) for row in template for u in row)
    if maximum_norm == 0:
        if block_energy>0:
            raise GeometryReject('STATIC_TEMPLATE_NONZERO_BLOCK_TARGET')
        scale, free = 0., block(0.)
    else:
        maximum_scale = math.pi/(2*maximum_norm)
        def block_value(scale):
            tick('block')
            return energy(block(scale))
        cap = block_value(maximum_scale)
        if block_energy > cap:
            raise GeometryReject('BLOCK_TARGET_OUTSIDE_SAFE_FAMILY',dict(cap=cap,target=block_energy))
        if block_energy==0:
            scale = 0.
        else:
            low, high = 0., maximum_scale
            for _ in range(64):
                mid = (low+high)/2
                if block_value(mid)<block_energy:
                    low = mid
                else:
                    high = mid
            scale = (low+high)/2
        free = block(scale)
    measured_block = energy(free)
    if abs(measured_block-block_energy)>READBACK_ATOL:
        raise GeometryReject('BLOCK_READBACK_FAILED')
    history_energy = energy(history)
    pair_floor = (n*n*history_energy+m*m*measured_block)/(n+m)**2
    if cumulative_energy < pair_floor:
        raise GeometryReject('CUMULATIVE_TARGET_BELOW_KNOWN_PAIR_FLOOR',dict(floor=pair_floor,target=cumulative_energy))
    cross_max = max(distance(h[j],f[j]) for h in history for f in free for j in range(joints))
    gap = math.pi-cross_max
    if gap<=0:
        raise GeometryReject('CROSS_DISTANCE_AT_PRINCIPAL_CUT')
    qmax = gap/2

    def shifted(q):
        rotations = tuple(exp(tuple(q*v for v in axis)) for axis in axes)
        return tuple(tuple(multiply(r,f) for r,f in zip(rotations,row)) for row in free)

    observations = {}
    def value(q):
        if q not in observations:
            tick('cumulative')
            moved = shifted(q)
            cross_sum = math.fsum(distance(h[j],f[j])**2 for h in history for f in moved for j in range(joints))/joints
            observations[q] = (n*n*history_energy+m*m*measured_block+2*cross_sum)/(n+m)**2
        return observations[q]
    # Bounded bracket discovery only. No convexity or global-minimum claim.
    ratio = (math.sqrt(5)-1)/2
    left, right = -qmax, qmax
    a, b = right-ratio*(right-left), left+ratio*(right-left)
    va, vb = value(a), value(b)
    for _ in range(48):
        if va < vb:
            right,b,vb = b,a,va
            a = right-ratio*(right-left)
            va = value(a)
        else:
            left,a,va = a,b,vb
            b = left+ratio*(right-left)
            vb = value(b)
    for q in (-qmax,0.,qmax):
        value(q)
    best = min(observations, key=lambda q:(observations[q],abs(q),q))
    points = (-qmax,best,qmax)
    roots = []
    for low,high in zip(points,points[1:]):
        fl,fh = value(low)-cumulative_energy, value(high)-cumulative_energy
        if abs(fl)<=READBACK_ATOL:
            roots.append(low)
            continue
        if abs(fh)<=READBACK_ATOL:
            roots.append(high)
            continue
        if fl*fh>0:
            continue
        for _ in range(64):
            mid = (low+high)/2
            fm = value(mid)-cumulative_energy
            if abs(fm)<=READBACK_ATOL:
                low=high=mid
                break
            if fl*fm<=0:
                high=mid
            else:
                low,fl=mid,fm
        roots.append((low+high)/2)
    if not roots:
        raise GeometryReject('NO_CERTIFIED_BRACKET_IN_FIXED_FAMILY',dict(minimum_observed=observations[best],target=cumulative_energy,not_global_infeasibility=True))
    candidates = []
    for q in dict.fromkeys(roots):
        moved = shifted(q)
        entry = entries(history,moved)
        observed_block = energy(moved)
        cumulative = energy(history+moved)
        if max(abs(observed_block-block_energy),abs(cumulative-cumulative_energy))>READBACK_ATOL:
            raise GeometryReject('FINITE_SO3_READBACK_FAILED')
        changed = displacement(raw,moved)
        candidates.append(dict(shift=q,free_rotations=moved,entry_radians=entry,
            baseline_entry_radians=baseline_entries,entry_nonincrease_each_joint=all(a<=b for a,b in zip(entry,baseline_entries)),
            pose_displacement_RMS_radians=changed,finite_block_energy=observed_block,
            finite_cumulative_energy=cumulative))
    accepted = [r for r in candidates if r['entry_nonincrease_each_joint']]
    if not accepted:
        raise GeometryReject('NO_ENTRY_ADMISSIBLE_ROOT',dict(roots=candidates,counts=counts))
    chosen = min(accepted,key=lambda r:(r['pose_displacement_RMS_radians'],abs(r['shift']),r['shift']))
    return dict(status='FINITE_NONCOMMUTATIVE_GEOMETRY_WITH_ENTRY_GUARD',scale=scale,
        chosen=chosen,roots=candidates,counts=counts,shift_bracket=(-qmax,qmax),
        maximum_cross_distance_before_shift=cross_max,known_pair_energy_floor=pair_floor,
        pose_GT_error='NOT_EVALUATED',general_feasibility_proven=False,
        differentiable_implementation=False,cold_start_supported=False)
