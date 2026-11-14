"""Evaluation continuation over the completed LAN v4 pair; no training role.

The old family, STOP and checkpoints remain immutable inputs. The new output
family has its own identities and nonce, but shares the original byte budget.
"""
import ast
import copy
from pathlib import Path

from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets import c010_windows_pathlib_single_open_v1 as W

ROOT = Path(__file__).resolve().parents[1]
TRAINING_FAMILY = ROOT / 'logs/c010_antithetic_full_pair_real_LAN_20261107_once_v4'


def _single_open_prefix():
    """Reuse precisely the old compatibility prefix, without its install tail.

    Evaluation's isolated-parent install bypasses this inherited prefix. Calling
    it explicitly before that install restores one audited open on Windows 3.9;
    every create-once lease and all remaining IO checks are unchanged.
    """
    tree = ast.parse(Path(W.__file__).read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WindowsPathlibSingleOpen')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'install'))
    V.require(isinstance(method.body[-1], ast.Return)
              and ast.unparse(method.body[-1].value) == 'super().install(attestation)',
              'Exact existing compatibility prefix and inherited install tail')
    method.body = method.body[:-1]
    namespace = dict(vars(W))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 '<existing-windows-single-open-prefix>', 'exec'), namespace)
    return namespace['install']


_apply_single_open = _single_open_prefix()


class EvaluationIO(V.PairEvaluationIO):
    def install(self, attestation):
        _apply_single_open(self, attestation)
        return super().install(attestation)


def completed_training_manifest(protocol, writer_pid):
    origin = protocol['completed_training_origin']
    source = TRAINING_FAMILY.resolve()
    V.require(origin['family'] == str(source)
              and Path(origin['closure']['path']).resolve() == source / 'training_closure.json'
              and Path(origin['owner_result']['path']).resolve() == source / 'owner_result.json',
              'Only the exact completed v4 training provenance')
    # The unchanged original admission checks endpoint source-arm, e014,
    # update count, source family and subtree against the *training* family.
    # Output ownership, current nonce/hash and all30 barrier use the new family.
    source_protocol = copy.deepcopy(protocol)
    source_protocol.update(family=str(source), family_root=str(source))
    manifest = E.current_manifest(source_protocol, writer_pid)
    manifest.update(family=protocol['family'], family_root=protocol['family_root'],
                    protocol_sha256=E.digest(protocol))
    V.require(manifest['output_root'] == protocol['root']
              and all(Path(row['path']).resolve() != source / 'STOP_REQUESTED'
                      for row in manifest['read_only_files']), 'Old STOP is never a new authorization')
    return manifest


class EvaluationContext(V.PairEvaluationContext):
    authorize = E.clone(E.EvaluationContext.authorize, current_manifest=completed_training_manifest)
    install_io = E.clone(E.EvaluationContext.install_io, EvaluationIO=EvaluationIO)


class EvaluationServices(V.PairEvaluationServices):
    def _initialize_owned(self, grant, *, identity=None):
        self.context = EvaluationContext(grant, identity=identity)
        self.context.install_io()
        a = grant['attestation']
        self.current_worker_identity = dict(pid=a['subject_pid'], create_time=a['subject_create_time'])
        self.helper_bindings = copy.deepcopy(self.context.protocol['helper_bindings'])
        return self
