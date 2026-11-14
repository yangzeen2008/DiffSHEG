"""Split exact existing bindings without changing any scientific data or cap."""


def partition(plan):
    denied=set(plan['GPU_forbidden_scoring_and_old_outputs'])
    direct=list(plan['GPU_input_bindings'])
    if any(b['path'] in denied for b in direct):
        raise ValueError('Declared generation bindings conflict with GPU denied paths')
    worker=[b for b in plan['worker_bindings'] if b['path'] not in denied]
    small=[r for r in plan['small_inputs'] if r['binding']['path'] not in denied]
    for category in ('sources','protected'):
        if any(r['binding']['path'] in denied for r in plan[category]):
            raise ValueError('Scientific source/protection file conflicts with GPU read policy')
    parent=list(plan['worker_bindings'])+[r['binding'] for category in ('sources','protected','small_inputs') for r in plan[category]]
    parent=list({b['path']:b for b in parent}.values())
    excluded=[b for b in parent if b['path'] in denied]
    return dict(GPU_startup_binding_checks=worker,GPU_post_small_input_checks=small,
        CPU_parent_before_after_integrity_bindings=parent,CPU_only_bindings=excluded,
        installation_order='Read only owner token and execution plan; install GPU denied-open audit immediately; then verify allowed startup bindings. Keep all denied input integrity checks in CPU parent before and after each GPU phase.',
        scientific_sources_or_bounds_dropped=False,GPU_denied_paths_preserved=sorted(denied))
