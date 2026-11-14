# coding: utf-8
"""Durable accepted-point journal and cooperative solver deadline; no solve on import."""
import json,math,os,time


class SoftDeadline(RuntimeError):
    pass


class SolverClock:
    def __init__(self, seconds, check_resources):
        self.started = time.monotonic()
        self.seconds = seconds
        self.check_resources = check_resources

    def check(self):
        self.check_resources()
        if time.monotonic() - self.started >= self.seconds:
            raise SoftDeadline('One CPU solver soft deadline; retain last accepted point')


class AcceptedJournal:
    def __init__(self, directory, prefix, require):
        self.require = require
        self.trace_path = directory / (prefix + 'solver_trace_v1.jsonl')
        self.checkpoint_path = directory / (prefix + 'accepted_checkpoint_v1.json')
        require(not self.trace_path.exists() and not self.checkpoint_path.exists(),
                'Fresh owned journal, never overwrite a previous phase')
        self.stream = self.trace_path.open('xb')
        self.started = time.monotonic()
        self.sequence = self.evaluations = self.iterations = 0

    def __enter__(self):return self
    def __exit__(self, *unused):self.stream.close()

    def record(self, kind, z, phi, gradient, state):
        self.require(kind in ('initial', 'evaluation', 'accepted_iteration'), 'Known real record kind')
        zs = [float(v) for v in z]
        gs = [float(v) for v in gradient]
        self.require(len(zs) == len(gs) == 23 and all(math.isfinite(v) for v in zs + gs)
                     and math.isfinite(phi) and phi >= 0, 'Finite genuine phase state')
        if kind == 'initial':self.require(self.sequence == 0, 'One initial seed')
        elif kind == 'evaluation':self.evaluations += 1
        else:self.iterations += 1
        self.sequence += 1
        slacks = state[2]
        entry = dict(sequence=self.sequence, kind=kind, evaluations=self.evaluations,
                     accepted_iterations=self.iterations, seconds=time.monotonic()-self.started,
                     z=zs, Phi=float(phi), gradient=gs,
                     gradient_norm=math.sqrt(math.fsum(v*v for v in gs)),
                     distance_diagnostic_only=float(state[0]),
                     scaled_Linf=max(0., max(-float(v) for v in slacks)),
                     numeric_failed_slacks=sum(float(v)<0 for v in slacks), OR_records=state[6])
        payload=(json.dumps(entry,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
        self.stream.write(payload);self.stream.flush();os.fsync(self.stream.fileno())
        if kind in ('initial', 'accepted_iteration'):
            checkpoint=dict(status='DURABLE_LAST_ACCEPTED_OR_INITIAL_NOT_CONVERGENCE',
                            trace_file=self.trace_path.name, trace_end=self.stream.tell(), record=entry)
            temporary=self.checkpoint_path.with_suffix('.tmp')
            with temporary.open('wb') as f:
                f.write((json.dumps(checkpoint,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8'))
                f.flush();os.fsync(f.fileno())
            os.replace(temporary,self.checkpoint_path)
        return entry

    def recover(self):
        checkpoint=json.loads(self.checkpoint_path.read_bytes())
        self.require(checkpoint['trace_file']==self.trace_path.name and
                     checkpoint['record']['kind'] in ('initial','accepted_iteration'),
                     'Recover accepted checkpoint, never select a trial or best point')
        with self.trace_path.open('rb') as f:prefix=f.read(checkpoint['trace_end'])
        self.require(prefix.endswith(b'\n') and json.loads(prefix.splitlines()[-1])==checkpoint['record'],
                     'Checkpoint matches durable trace prefix exactly')
        return checkpoint['record']


def solve_once(phase, initial_z, options, clock, journal, require):
    """Future execution only. Soft expiry is an outcome, not a new solve/restart."""
    from scipy.optimize import minimize

    def objective(z):
        clock.check()
        phi,g,state=phase.evaluate(z)
        journal.record('evaluation',z,phi,g,state)
        clock.check()
        return phi,g

    def accepted(z):
        phi,g,state=phase.evaluate(z)
        journal.record('accepted_iteration',z,phi,g,state)
        clock.check()

    try:
        result=minimize(objective,initial_z.copy(),jac=True,method='L-BFGS-B',
                        bounds=None,options=options,callback=accepted)
    except SoftDeadline as exc:
        chosen=journal.recover()
        return dict(termination='SOFT_DEADLINE',normal_solver_return=False,
                    solver_success=None,solver_status=None,message=str(exc),
                    selected_z=chosen['z'],selected_checkpoint_sequence=chosen['sequence'],
                    accepted_iterations=journal.iterations,function_evaluations=journal.evaluations,
                    convergence_established=False)
    chosen=journal.recover()
    require([float(v) for v in result.x]==chosen['z'],
            'Normal solver return equals latest accepted/initial checkpoint; no post-selection')
    return dict(termination='NORMAL_NUMERICAL_RETURN',normal_solver_return=True,
                solver_success=bool(result.success),solver_status=int(result.status),message=str(result.message),
                selected_z=chosen['z'],selected_checkpoint_sequence=chosen['sequence'],
                accepted_iterations=journal.iterations,function_evaluations=journal.evaluations,
                library_iterations=int(result.nit),library_function_evaluations=int(result.nfev),
                convergence_established=False,numerical_success_is_not_exact_or_real_admission=True)
