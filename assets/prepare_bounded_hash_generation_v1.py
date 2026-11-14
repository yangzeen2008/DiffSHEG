"""Create an additive generation for cheap inner checks and shared cleanup wait."""
from pathlib import Path
import ast, hashlib, json
ROOT = Path(__file__).absolute().parents[1]

def assign(text, name, value):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    lines = text.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [name+' = '+value+'\n']
    return ''.join(lines)

def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)

def main():
    old_preparer = ast.parse((ROOT/'assets/prepare_parent_cli_generation_v1.py').read_bytes())
    old_mapping = ast.literal_eval(next(n.value for n in old_preparer.body if isinstance(n, ast.Assign)
                                      and any(isinstance(t, ast.Name) and t.id == 'MAPPING' for t in n.targets)))
    mapping = {}
    import re
    for current in old_mapping.values():
        mapping[current] = re.sub(r'_v(\d+)(?=(?:_checks)?\.py$)', lambda m: '_v'+str(int(m[1])+1), current)
    mapping['assets/development_sampling_native_reference_support_v2.py'] = 'assets/development_sampling_native_reference_support_v3.py'
    before, candidates = {}, {}
    for old, new in mapping.items():
        raw = (ROOT/old).read_bytes(); st = (ROOT/old).stat()
        before[old] = (hashlib.sha256(raw).hexdigest(), st.st_mtime_ns, st.st_ctime_ns)
        text = raw.decode('utf8')
        for a,b in sorted(mapping.items(), key=lambda p: -len(p[0])):
            text = text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.'))
            text = text.replace(a.rsplit('/',1)[-1][:-3], b.rsplit('/',1)[-1][:-3])
        text = text.replace('logs/e241_parent_cli_cpu_20261013','logs/e243_bounded_hash_cpu_20261013')
        text = text.replace('logs/e241_native_entry_candidate_20261013','logs/e243_native_entry_candidate_20261013')
        text = text.replace('e241_', 'e243_')
        if old.endswith('native_model_init_bootstrap_v21.py'):
            needle = '\n\nclass NativeWorkerObservation:'
            code = '''

def _budget_check(r, label):
    """Inner-loop safety on the same registered worker; full identity at action gates.

    No new deadline, callback authority, input hash or admission is introduced.
    Original QPC, typed STOP, Job membership, RSS and export caps remain live.
    """
    require(type(label) is str and 0 < len(label) <= 160, 'Bounded inner observation label')
    try:
        gate = sys.modules[GATE_MODULE]
        gate.verify_entry_token(_BOOT['activation_token'], role='worker', root=ROOT)
        _sample(r, label+'_budget_before')
        require(not _stop(r), 'OWNED_STOP')
        native, api = r['native'], r['api']
        c, w, k = api
        native._in_job(api, int(k.GetCurrentProcess()), r['query'])
        rss = int(r['psutil'].Process(r['pid']).memory_info().rss)
        require(rss <= DIAGNOSTIC_CAPS['host_rss_bytes'], 'Original worker RSS budget')
        r['peak_rss_bytes'] = max(r['peak_rss_bytes'], rss)
        require(export_bytes()+r['support'].SEAL_RESERVE <= CAPS['raw_export_bytes'], 'Original export budget')
        _sample(r, label+'_budget_after')
        r['inner_budget_checks'] = r.get('inner_budget_checks', 0)+1
        return max(0., (min(r['context']['descriptor']['owner_deadline_tick'],
            r['context']['descriptor']['owner_start_tick']+240*r['last_sample']['frequency_hz'])
            -r['last_sample']['tick'])/r['last_sample']['frequency_hz'])
    except BaseException as error:
        if r['failure'] is None:
            r['failure'] = dict(type=type(error).__name__, message=str(error), stage=label)
        raise
'''
            text = replace(text, needle, code+needle)
            needle = "    def check(self,label): return _check(_record(self,live=True),label)"
            text = replace(text, needle, needle+'''
    def budget_check(self,label): return _budget_check(_record(self,live=True),label)
    def budget_sample(self):
        self.budget_check('fixed_inner_qpc_reader'); return copy.deepcopy(_record(self)['last_sample'])
    def budget_host_rss(self):
        self.budget_check('fixed_inner_rss_reader'); return _record(self)['peak_rss_bytes']''')
            text = replace(text, "            singleton_barrier_calls=r.get('singleton_barrier_calls',0),",
                "            inner_budget_checks=r.get('inner_budget_checks',0),\n            inner_budget_scope='QPC_STOP_JOB_RSS_EXPORT_FULL_IDENTITY_AT_ACTION_BOUNDARIES',\n            singleton_barrier_calls=r.get('singleton_barrier_calls',0),")
        if old.endswith('actual_model_monitor_v21.py'):
            text = text.replace('sample_reader=entry.sample,', 'sample_reader=entry.budget_sample,')
            text = replace(text, '        self.entry.check(label)', '        self.entry.budget_check(label)')
            text = replace(text, '    def _observe_resources(self):', '    def _observe_resources(self, *, inner=False):')
            text = replace(text, '        rss = self._native.host_rss()', '        rss = self._native.budget_host_rss() if inner else self._native.host_rss()')
            start = text.index('    def tensor_hash_check('); end = text.index('    def remaining_seconds(',start)
            text = text[:start]+'''    def tensor_hash_check(self, label):
        """Live original safety checks within an unchanged tensor hash algorithm."""
        _pure_record(self)
        if self._primary_failure is not None:
            raise self._primary_failure
        try:
            require(type(label) is str and label in
                ('checkpoint_tensor_hash_entry', 'model_tensor_hash_entry'), 'Exact tensor hash label')
            require(not self._cleanup_started and not self._cleanup_finished, 'Hash before cleanup')
            remaining = self._native.budget_check(label)
            self._observe_resources(inner=True)
            return remaining
        except BaseException as error:
            self.failure_facts(error)
            raise self._primary_failure

'''+text[end:]
        if old.endswith('model_init_admission_v21.py'):
            for label in ('init_material_capture','init_entry_raw_material_recheck','init_terminal_original_material_recheck'):
                text = text.replace(".check('"+label+"')", ".budget_check('"+label+"')")
        if old.endswith('source_bound_model_init_backend_v22.py'):
            text = replace(text, "check=lambda: native.check('model_init_material:before')", "check=lambda: native.budget_check('model_init_material:before')")
        if old.endswith('native_reference_support_v2.py'):
            needle = '\ndef cleanup_original(process, job, closer, ledger):'
            text = replace(text, needle, '''
def wait_original_process_signal(process, deadline):
    """Wait for the exact Popen handle within its caller's shared two-second horizon.

    Popen.returncode can be populated before the kernel handle becomes signaled.
    It must not bypass the final independent termination observation.
    """
    import subprocess, time, ctypes as c
    from ctypes import wintypes as w
    require(os.name == 'nt' and type(process) is subprocess.Popen,
            'Exact original Windows Popen for signal wait')
    handle = process._handle
    require(type(handle) is subprocess.Handle and not handle.closed, 'Same original open handle')
    k = c.WinDLL('kernel32', use_last_error=True)
    k.WaitForSingleObject.argtypes = [w.HANDLE,w.DWORD]
    k.WaitForSingleObject.restype = w.DWORD
    remaining = max(0., deadline-time.monotonic())
    milliseconds = min(2000, int(remaining*1000))
    c.set_last_error(0)
    result = int(k.WaitForSingleObject(w.HANDLE(int(handle)),milliseconds))
    last_error = int(c.get_last_error())
    require(result == 0, 'Original process signal wait failed or shared cleanup horizon exhausted: '+str((result,last_error)))
    return dict(return_value=result, last_error=last_error, timeout_milliseconds=milliseconds,
                same_original_handle=True, deadline_renewed=False)

def cleanup_original(process, job, closer, ledger):''')
            text = replace(text, "        facts['popen_close'] = attempt('popen_physical_close', lambda: closer(process)) or facts['popen_close']",
                "        facts['process_signal_wait'] = attempt('original_process_signal_wait', lambda: wait_original_process_signal(process, cleanup_wait_deadline))\n        facts['popen_close'] = attempt('popen_physical_close', lambda: closer(process)) or facts['popen_close']")
        if old.endswith('native_model_init_parent_v21.py'):
            needle = "        facts['popen_close']=attempt('popen_physical_close',close) or facts['popen_close']"
            text = replace(text, needle, "        from assets import development_sampling_native_reference_support_v3 as support\n        facts['process_signal_wait']=attempt('original_process_signal_wait',lambda:support.wait_original_process_signal(process,deadline))\n"+needle)
        if old.endswith('probe_development_sampling_native_entry_wiring_v4.py'):
            text = assign(text,'PREVIOUS',repr('logs/e241_parent_cli_cpu_20261013'))
            text = assign(text,'PREVIOUS_FINAL',"dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=31393,sha256='f32da80559c4a192e1da09cf1e40f04862d42a1e89aabcf5f3e1bd8f211fd98a')")
            text = assign(text,'OLD_RECORD',repr('paper-workbench/records/2026-10-13-parent-cli-handshake.md'))
            text = assign(text,'RECORD',repr('paper-workbench/records/2026-10-13-bounded-hash-budget.md'))
            fn = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='_source_names')
            node = next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='replacements' for t in n.targets))
            lines = text.splitlines(keepends=True); lines[node.lineno-1:node.end_lineno] = ['    replacements='+repr(mapping)+'\n'];text=''.join(lines)
        compile(text,str(ROOT/new),'exec',dont_inherit=True)
        assert not (ROOT/new).exists(), new
        candidates[new] = text.encode('utf8')
    for path,raw in candidates.items():
        with (ROOT/path).open('xb') as f:f.write(raw)
    for path,held in before.items():
        raw=(ROOT/path).read_bytes();st=(ROOT/path).stat()
        assert (hashlib.sha256(raw).hexdigest(),st.st_mtime_ns,st.st_ctime_ns)==held
    manifest = dict(mapping=mapping, old_sources_unchanged=True,
        sources=[dict(path=p,bytes=len(r),sha256=hashlib.sha256(r).hexdigest()) for p,r in candidates.items()],
        scope='inner safety checks and shared-deadline termination wait; hashes and budgets unchanged')
    with (ROOT/'logs/e243_source_preparation_20261013.json').open('xb') as f:
        f.write((json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(generated=len(candidates),old_sources_unchanged=True)))

if __name__=='__main__':main()
