"""Original owned lifecycle; dispatch repaired receipt workers only."""
from pathlib import Path
import os,subprocess,time
from assets import run_e580_matched_recipe_pilot_v1 as p
ROOT=p.ROOT
c=p.c
require=p.require
clock=p.clock
save=p.save
bank_export=p.bank_export
SELF='assets/run_e580_matched_recipe_pilot_v3.py'
def owned(folder, phase, token, env, guard=None):
    qpc, unused, closer, support = c.helpers()
    jobs = qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job = proc = cleanup = construction = None
    errors = []; peak = 0; triggered = False
    began = time.monotonic()
    def budget():
        nonlocal peak, triggered
        clock(token, folder / 'STOP.json')
        require(time.monotonic() - began < (5 if guard else 1500 if phase == 'GPU' else 180), 'Phase deadline')
        if job is not None:
            members = job.members()
            peak = max(peak, sum(row['rss_bytes'] for row in members.values()))
            require(len(members) <= 1 and peak < (256 << 20 if guard else 8 << 30), 'One owned worker/RSS cap')
        if guard == 'STOP' and not triggered and (folder / 'guard_ready_v1.json').exists():
            save(folder, 'STOP.json', dict(reason='Actual original paired-owner STOP guard'))
            triggered = True
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as exc:
            construction = exc; raise
        environment = dict(os.environ, **env['expected_GPU' if phase == 'GPU' and not guard else 'expected_CPU'],
            E580_PILOT_NONCE=token['nonce'], OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        source = SELF if guard else 'assets/e580_paired_recipe_' + ('gpu' if phase == 'GPU' else 'score') + '_worker_v2.py'
        args = ['--guard-worker', str(folder.relative_to(ROOT)), guard] if guard else []
        with (folder / (phase + '_stdout.txt')).open('xb') as stdout, (folder / (phase + '_stderr.txt')).open('xb') as stderr:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT / source)] + args,
                cwd=ROOT, env=environment, stdout=stdout, stderr=stderr, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                # STOP/deadline guards certify worker detection as well as owner cleanup.
                if guard:
                    require(time.monotonic() - began < 5, 'Actual guard watchdog')
                    if guard == 'STOP' and not triggered and (folder / 'guard_ready_v1.json').exists():
                        save(folder, 'STOP.json', dict(reason='Actual production STOP guard')); triggered = True
                else:
                    budget()
                time.sleep(.01 if guard else .1)
        require(proc.returncode == 0, 'Actual worker returned zero')
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__, message=str(exc)))
    finally:
        if construction is not None:
            try: job = jobs.recover_failed_job(construction)
            except BaseException as exc: errors.append(dict(stage='recover', message=str(exc)))
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, exc: errors.append(dict(stage=stage, message=str(exc))))
    result = dict(errors=errors, owned_cleanup=cleanup, resources_closed=bool(cleanup and bank_export.closed(cleanup)),
        peak_RSS_bytes=peak, seconds=time.monotonic()-began)
    save(folder, phase + '_owned_outcome_v1.json', result)
    return result
