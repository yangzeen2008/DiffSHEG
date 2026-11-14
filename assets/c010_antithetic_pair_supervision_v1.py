"""Default-closed monitor for newly registered pair-stage workers.

Reuses pinned creation-identity/discovery/termination functions, not old grants
or the old observation monitor's 12 GiB/zero-update completion assumptions.
No process launch and no real OS control in CPU fixture mode.
"""
from pathlib import Path
import time
import types

from assets.c010_antithetic_learning_backend_v1 import require


def original_process_controls():
    from assets.c010_antithetic_supervisor_v1 import control_functions
    return types.SimpleNamespace(synthetic_only=False, **control_functions())


def owned_bytes(root):
    root = Path(root).resolve()
    total = 0
    for path in root.rglob('*'):
        require(path.resolve().is_relative_to(root), 'Owned output path escaped through a link')
        if path.is_file():
            total += path.stat().st_size
    return total


class StageSupervisor:
    def watch(self, *args, **kwargs):
        raise RuntimeError('PAIR_STAGE_SUPERVISOR_DISABLED_NO_NEW_OWNER')

    def exercise_cpu_fixture(self, job, controls, **kwargs):
        require(job.synthetic_only is True and controls.synthetic_only is True, 'Only synthetic process controls')
        return self._watch_body(job, controls, **kwargs)

    def _watch_body(self, job, controls, *, expected, limits, owner_started,
                    clock=time.monotonic, sleep=time.sleep):
        known, failure, cleanup_errors = {}, None, []
        accepted, handoff, reason = False, None, None
        total_deadline = owner_started+limits.total_seconds
        seconds = limits.evaluation_seconds if expected['stage'] == 'EVALUATE' else limits.arm_seconds
        stage_deadline = min(total_deadline-limits.cleanup_seconds, clock()+seconds)
        max_rss, last_sequence, last_received = 0, -1, clock()
        try:
            require(expected['stage'] in ('TRAIN_I', 'TRAIN_AT', 'EVALUATE'), 'Named pair stage')
            owner = controls.current_identity()
            launcher = controls.verify_descendant(job.child, job.launcher_identity)
            require(any(p.pid == owner['pid'] and p.create_time() == owner['create_time'] for p in launcher.parents()),
                    'Launcher must belong to current owner before registration')
            known[launcher.pid] = launcher.create_time()
            packet = job.registration
            require({k: packet[k] for k in ('stage', 'nonce', 'contract_sha256')} == expected,
                    'Current stage/nonce/contract, never an old worker packet')
            worker = controls.verify_descendant(job.child, packet)
            ancestry = worker.parents()
            require(any(p.pid == owner['pid'] and p.create_time() == owner['create_time'] for p in ancestry),
                    'Registered worker must descend from current owner identity')
            known[worker.pid] = worker.create_time()
            for p in ancestry:
                if p.pid == owner['pid']:
                    break
                known[p.pid] = p.create_time()
            require(job.child.pid in known, 'Current launcher must be registered in the parent chain')
            while True:
                now = clock()
                rss = controls.observe_tree(job.child, known, enforce=False)
                max_rss = max(max_rss, rss)
                require(rss <= limits.host_rss_bytes, 'New pair whole-tree RSS cap')
                require(owned_bytes(job.root) <= limits.output_bytes, 'New pair shared output cap')
                require(not job.stop_requested(), 'Owner/user STOP requested')
                now = clock()  # Discovery/output scans cannot extend the stage silently.
                require(now < stage_deadline and now < total_deadline-limits.cleanup_seconds,
                        'Fixed pair stage/total deadline')
                telemetry = job.read_telemetry()
                if telemetry is not None:
                    require({k: telemetry[k] for k in expected} == expected,
                            'Telemetry must bind the current stage identity')
                    require(type(telemetry['sequence']) is int and telemetry['sequence'] >= last_sequence,
                            'Monotone telemetry sequence')
                    if telemetry['sequence'] > last_sequence:
                        last_sequence, last_received = telemetry['sequence'], now
                    for key in ('cuda_allocated_bytes', 'cuda_reserved_bytes'):
                        require(type(telemetry[key]) is int and 0 <= telemetry[key] <= getattr(limits, key),
                                'Current worker peak CUDA cap: '+key)
                code = job.child.poll()
                if code is not None:
                    require(code == 0 and last_sequence >= 0, 'Worker exit and current measured telemetry required')
                    handoff = job.validate_completion(expected)
                    require(handoff['worker'] == dict(pid=worker.pid, create_time=worker.create_time()),
                            'Completion must bind the actual registered worker identity')
                    require(clock() < stage_deadline and clock() < total_deadline-limits.cleanup_seconds,
                            'Completion validation exceeded fixed deadline')
                    exits = controls._owned_exit_observation(known)
                    require(exits['all_recorded_owned_identities_exited'], 'No surviving worker/scorer before handoff')
                    accepted = True
                    break
                require(now-last_received < 60, 'Current worker resource telemetry stale')
                sleep(.05)
        except BaseException as exc:
            failure = dict(type=type(exc).__name__, message=str(exc))
            reason = 'STAGE_CHECK_STOP'
        finally:
            deadline = min(total_deadline, clock()+limits.cleanup_seconds)
            if not accepted:
                try:
                    job.request_stop(reason or 'STAGE_NOT_ACCEPTED')
                except BaseException as exc:
                    cleanup_errors.append(dict(stage='request_stop', message=str(exc)))
            # Never discover an unregistered tree after a failed identity check.
            if known:
                for label, action in (
                    ('discover', lambda: controls.observe_tree(job.child, known, enforce=False)),
                    ('terminate_recorded', lambda: controls.stop_known(known, deadline)),
                    ('wait_launcher', lambda: job.child.wait(timeout=max(.01, min(5, deadline-clock()))))):
                    try:
                        action()
                    except BaseException as exc:
                        cleanup_errors.append(dict(stage=label, message=str(exc)))
            exits = controls._owned_exit_observation(known)
        return dict(status='PASS_STAGE_HANDOFF_ONLY' if accepted and not cleanup_errors and
                    exits['all_recorded_owned_identities_exited'] else 'STOP',
            expected=expected, failure=failure, stop_reason=reason, cleanup_errors=cleanup_errors,
            exits=exits, handoff=handoff, maximum_tree_RSS_bytes=max_rss,
            forced_or_failed_stage_not_upgraded_to_PASS=not accepted,
            actual_research_updates=0 if job.synthetic_only else None,
            automatic_retry=False, queue=[])


class WorkerResourceProbe:
    """Dormant actual child sampler; parent separately accounts for its tree."""
    def __init__(self):
        self.torch = self.device = None

    def attach(self, torch_module, device):
        self.torch, self.device = torch_module, device

    def sample(self):
        import psutil
        values = dict(host_rss_bytes=psutil.Process().memory_info().rss,
                      cuda_allocated_bytes=0, cuda_reserved_bytes=0)
        if self.torch is not None and self.torch.cuda.is_initialized():
            values.update(cuda_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
                          cuda_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device))
        return values
