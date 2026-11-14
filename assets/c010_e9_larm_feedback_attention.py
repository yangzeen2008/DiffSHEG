"""Measure the bound left-arm feedback in the first learned attention contraction."""
import json
import math
import os
import sys
import time

from assets import c010_e9_first_attention_prefix_transport as attention
from assets import c010_e9_larm_feedback_cpu_isolation as fixture


pair, med, joint, warm = fixture.pair, fixture.med, fixture.joint, fixture.warm
ROOT, CURRENT = fixture.ROOT, fixture.CURRENT
SOURCE = fixture.OUT / 'final_state.json'
SOURCE_SHA = '08410b3254ffe664a9d300fededa5d681a17c4d0ff8679bda67f42de35758cfa'
FIRST_ATTEMPT = ROOT / 'logs/c010_fm_e9_larm_feedback_attention_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_attention_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_FIRST_ATTENTION_RESPONSE'
TIMES = (1., .5, 0.)
LIMIT = 60


def analyze(prefixes, slots, weights, background, torch):
    f = torch.nn.functional
    block, sa = attention.BLOCK, attention.SA.rstrip('.')
    phase, scale = background

    def linear(x, key):
        return f.linear(x, weights[key + '.weight'], weights[key + '.bias'])

    def norm(x, key):
        return f.layer_norm(x, (x.shape[-1],), weights[key + '.weight'], weights[key + '.bias'], 1e-5)

    pos = torch.arange(34, dtype=torch.float64)[:, None]
    axes = torch.arange(141, dtype=torch.float64)[None, :]
    cond_axes = torch.arange(attention.INPUT_DIM-attention.D, dtype=torch.float64)[None, :]
    state = scale*(torch.sin(.23*pos+.11*axes+phase)+.3*torch.cos(.17*pos-.07*axes))
    cond = scale*(torch.cos(.19*pos+.13*cond_axes+phase)+.2*torch.sin(.41*pos+.05*cond_axes))
    pe = weights['PE.pe'][0, :34]
    known = tuple(torch.from_numpy(p[:, :141].copy()).double() for p in prefixes)
    encoded = []
    for history in known:
        clean = state.new_zeros((34, 142))
        clean[:20, :141] = history
        clean[:20, 141] = 1
        encoded.append(linear(f.silu(linear(clean, 'prefix_context_embed.0')), 'prefix_context_embed.2'))

    def projections(hard_index, explicit_index, t):
        hard = state.clone()
        hard[:20] = (1-t)*known[hard_index]+t*state[:20]
        h = linear(hard, 'joint_embed')+encoded[explicit_index]+pe
        x = norm(torch.cat((h, cond), dim=-1), block+'feat_proj.0')
        x = linear(f.silu(linear(x, block+'feat_proj.1')), block+'feat_proj.3')+h
        x = norm(x, sa+'.norm')
        return tuple(linear(x, sa+'.'+key).reshape(34, attention.HEADS, -1) for key in ('query', 'key', 'value'))

    def readout(q, k, v):
        return torch.einsum('qhd,hdl->qhl', q, torch.einsum('thd,thl->hdl', k, v))

    def energy(x):
        return float(x.square().sum((1, 2)).mean())

    rows = {}
    kept = [i for i in range(34) if i not in slots]
    for t in TIMES:
        controls = {(i, j): projections(i, j, t) for i in (0, 1) for j in (0, 1)}
        q0, k0, v0 = controls[0, 0]
        q = f.softmax(q0[20:], dim=-1)
        k_base = f.softmax(k0, dim=0)
        baseline = readout(q, k_base, v0)
        excluded_base = readout(q, f.softmax(k0[kept], dim=0), v0[kept])
        delta, changes = {}, {}
        for cell, (q1, k1, v1) in controls.items():
            pair.require(torch.equal(q1[20:], q0[20:]) and torch.equal(k1[kept], k0[kept])
                         and torch.equal(v1[kept], v0[kept]), 'Unchanged free query and unedited temporal support')
            k = f.softmax(k1, dim=0)
            total = readout(q, k, v1)-baseline
            key = readout(q, k, v0)-baseline
            value = readout(q, k_base, v1)-baseline
            interaction = readout(q, k-k_base, v1-v0)
            pair.require(torch.allclose(total, key+value+interaction, rtol=1e-9, atol=1e-12)
                         and torch.equal(readout(q, f.softmax(k1[kept], dim=0), v1[kept]), excluded_base),
                         'Exact attention exclusion and key/value closure')
            delta[cell] = total
            changes[f'{cell[0]}{cell[1]}'] = dict(commit_energy=energy(total[:10]), lookahead_energy=energy(total[10:]),
                key_commit_energy=energy(key[:10]), value_commit_energy=energy(value[:10]),
                per_token_squared_norm=total.square().sum((1, 2)).tolist(), max_abs=float(total.abs().max()))
        explicit, hard = delta[0, 1][:10], delta[1, 0][:10]
        a, b = energy(explicit), energy(hard)
        cross = float(2*(explicit*hard).sum((1, 2)).mean())
        rows[str(t)] = dict(cells=changes, path_cosine=cross/(2*math.sqrt(a*b)) if a and b else None,
                            path_cross=cross, path_interaction_energy=energy((delta[1, 1]-delta[0, 1]-delta[1, 0])[:10]))
    return rows


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v906')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    first_stop = joint.read(FIRST_ATTEMPT/'STOP.json')
    pair.require(first_stop['reason'] == "'temporal_decoder_blocks.0.sa_block..query.weight'"
                 and not (FIRST_ATTEMPT/'result.json').exists(), 'Read back pre-measurement naming failure')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, window=2, times=TIMES, backgrounds=attention.BACKGROUNDS,
        hypothesis='All backgrounds have explicit commit energy >1e-12 at t=1, hard energy zero there and >1e-12 at t=0.5. At t=0 the two path changes align positively in every background.',
        controls='Fixed synthetic unknown states and conditioning; explicit by hard history factorial; remove only changed slots from attention contraction.',
        costs=['commit and lookahead response, token support, key/value and path interaction', 'previous physical costs carried'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        prior_stop_sha256=pair.file_hash(FIRST_ATTEMPT/'STOP.json'),
        stop='Binding, numerical closure, exclusion or time failure. Preserve STOP.'))
    try:
        for key in fixture.prior.INHERITED:
            pair.read_bound(state[key])
        states = {906: state}
        for version in range(905, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        before = torch.get_rng_state()
        info = pair.admission()
        pair.source_check(info)
        cfg = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
        pair.require(cfg['latent_dim'] == 512 and cfg['split_pos'] == 141 and cfg['PE'] == 'pe_sinu'
                     and cfg['model_base'] == 'transformer_encoder' and cfg['cond_projection'] == 'mlp_includeX'
                     and cfg['cond_residual'] and not cfg['classifier_free'], 'Bound original projection')
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        plan = med.bound_json(states[905]['result'])['design']
        pair.require(plan['draws'] == receipt['draws'][1], 'Bound draw provenance')
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        native, changed, _ = fixture.prefixes(factual, baseline, med.bound_json(states[845]['partial_target_free'])['stats'], plan, deps)
        hashes = med.bound_json(states[849]['result'])['selected_tensor_sha256']
        ckpt = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu', mmap=True, weights_only=False)
        pair.require((ckpt['ep'], ckpt['total_it']) == (9, 3010), 'Exact E9 parent')
        weights = {}
        for name, shape in attention.SPECS.items():
            value = ckpt['encoder']['encoder_ges.'+name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32 and pair.array_hash(value) == hashes[name],
                         'Bound v849 tensor '+name)
            weights[name] = value.detach().to(dtype=torch.float64, copy=True)
        del value, ckpt
        rows = {str(i): analyze((native, changed), plan['changed_prefix_indices'], weights, bg, torch)
                for i, bg in enumerate(attention.BACKGROUNDS)}
        checks = dict(explicit_at_entry=all(row['1.0']['cells']['01']['commit_energy'] > 1e-12 for row in rows.values()),
            hard_absent_at_entry=all(row['1.0']['cells']['10']['commit_energy'] == 0 for row in rows.values()),
            hard_present_midway=all(row['0.5']['cells']['10']['commit_energy'] > 1e-12 for row in rows.values()),
            positive_alignment_at_zero=all(row['0.0']['path_cosine'] > 0 for row in rows.values()))
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and torch.equal(before, torch.get_rng_state()) and not torch.cuda.is_initialized()
                     and not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules), 'Bounded CPU operator arithmetic')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_FIRST_ATTENTION_RESPONSE', rows=rows, checks=checks,
            hypothesis_supported=all(checks.values()), selected_tensor_bytes=sum(math.prod(s)*4 for s in attention.SPECS.values()),
            selected_tensors=len(weights), seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
