"""Dormant C7 loss selection, after construction of all original weighted terms.

This is not a training backend or an admission mechanism. It never constructs
models/optimizers, calls backward, or changes the existing A/B registries.
"""
from utils import c010_auxiliary_bundle_prepare_v1 as original


EXCLUDED_TERMS = ('loss_temporal_tail', 'loss_x0_rec')
C7_TERMS = tuple(name for name in original.ORIGINAL_TERMS
                 if name not in EXCLUDED_TERMS)
assert len(C7_TERMS) == 7


def disabled_contract():
    return dict(schema='c010_C7_loss_component_v1', arm='C7_group',
        backward_terms=list(C7_TERMS), excluded_backward_terms=list(EXCLUDED_TERMS),
        required_constructed_terms=list(original.ORIGINAL_TERMS),
        terms_already_weighted=True, original_sum_order_preserved=True,
        original_nine_terms_still_logged=True,
        execution_enabled=False, training_authorized=False, execution_ready=False,
        real_backend_implemented=False, real_state_authenticated=False,
        real_loss_graph_verified=False, actual_training_or_quality_evaluated=False,
        activation_identity=None, owner_budget=None, queue=[])


def select_backward_scalar(terms, original_total):
    """Select seven live terms; retain the existing nine-term input validation.

The A branch only validates/returns the original total. No A or B training is
performed. Excluded terms must still exist and be finite, including when they
do not participate in the selected backward scalar.
"""
    original.select_backward_scalar(terms, original_total, 'A_nine')
    selected = terms[C7_TERMS[0]]
    for name in C7_TERMS[1:]:
        selected = selected + terms[name]
    return selected


def apply_after_original_losses(trainer, original_logs):
    """Instance-level integration seam; caller must first compute all nine terms.

Does not invoke the trainer, patch its methods, or perform an update. All
validation finishes before assigning this instance's final_loss. Returns the
original numeric log fields plus original/selected totals, like the A/B hook.
"""
    original.require(type(original_logs) is dict, 'Original numeric loss log required')
    total = trainer.final_loss
    chosen = select_backward_scalar(trainer.loss_terms, total)
    logs = dict(original_logs)
    logs.update(original_final_loss=float(total.detach()), final_loss=float(chosen.detach()))
    trainer.final_loss = chosen
    return logs


def run(*args, **kwargs):
    raise RuntimeError('C7_COMPONENT_ONLY: no backend, activation, or training admission')
