"""Aggregate the five preselected, exact-replay bridge/free audits without sampling."""
import json

import numpy as np
from scipy.stats import spearmanr

from probe_v5_generated_history import BASE


OUT = BASE / 'gesture_only_bridge_free_low_t_full40_summary'
STEPS = (26, 40, 46, 50)
FIELDS = ('bridge_field_target_error_rms_normalized',
          'true_prefix_bridge_field_target_error_rms_normalized',
          'free_to_bridge_state_gap_rms_normalized',
          'free_to_bridge_field_gap_rms_normalized')


def average(values):
    return float(np.mean(values, dtype=np.float64))


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    records = {}
    panels = {}
    for offset in range(1, 6):
        source = BASE / f'gesture_only_bridge_free_low_t_o{offset}_gtprefixcontrol/report.json'
        report = json.loads(source.read_text(encoding='utf-8'))
        assert report['status'] == 'EXACT_REPLAY_READ_ONLY_BRIDGE_FREE_FIELD_AUDIT'
        assert report['true_gt_prefix_control'] and report['training_updates'] == 0
        assert all(row['model_calls'] == 200 and row['archived_max_abs_diff'] == 0
                   for row in report['replays'])
        panel_folder = BASE / ('gesture_only_ode_panel8_diversity' if offset == 1
                               else f'gesture_only_ode_panel8_diversity_o{offset}')
        panel = json.loads((panel_folder / 'report.json').read_text(encoding='utf-8'))
        for row in panel['cases']:
            key = offset, row['seed'], row['chain']
            assert key not in panels
            panels[key] = row
        for row in report['cases']:
            key = offset, row['seed'], row['chain']
            records.setdefault(key, {})[row['step']] = row
    assert len(records) == len(panels) == 40
    assert all(set(stages) == set(STEPS) for stages in records.values())
    cases = []
    for key, stages in sorted(records.items()):
        early, middle, low, late = (stages[step] for step in STEPS)
        final = panels[key]
        cases.append({'offset': key[0], 'seed': key[1], 'chain': key[2],
            'true_bridge_field_rms_t_0_50': early[FIELDS[1]],
            'true_bridge_field_rms_t_0_02': late[FIELDS[1]],
            'true_bridge_field_rise_pct': 100 * (late[FIELDS[1]] / early[FIELDS[1]] - 1),
            'generated_prefix_bridge_field_rms_t_0_50': early[FIELDS[0]],
            'generated_prefix_bridge_field_rms_t_0_02': late[FIELDS[0]],
            'free_clean_jerk_t_0_22': middle['free_clean']['arm_jerk_rms_deg_per_frame3'],
            'free_clean_jerk_t_0_02': late['free_clean']['arm_jerk_rms_deg_per_frame3'],
            'true_bridge_clean_jerk_t_0_22': middle['true_prefix_bridge_clean']['arm_jerk_rms_deg_per_frame3'],
            'true_bridge_clean_jerk_t_0_02': late['true_prefix_bridge_clean']['arm_jerk_rms_deg_per_frame3'],
            'final_jerk_ratio_gt': final['final_jerk_ratio_gt'],
            'final_jerk_rms': final['final']['arm_jerk_rms_deg_per_frame3']})
    by_time = []
    for step in STEPS:
        selected = [stages[step] for stages in records.values()]
        by_time.append({'t': selected[0]['t'],
            'generated_prefix_bridge_field_error': average([r[FIELDS[0]] for r in selected]),
            'true_prefix_bridge_field_error': average([r[FIELDS[1]] for r in selected]),
            'free_to_bridge_state_gap': average([r[FIELDS[2]] for r in selected]),
            'free_to_bridge_field_gap': average([r[FIELDS[3]] for r in selected]),
            'free_clean_arm_jerk': average([
                r['free_clean']['arm_jerk_rms_deg_per_frame3'] for r in selected]),
            'true_bridge_clean_arm_jerk': average([
                r['true_prefix_bridge_clean']['arm_jerk_rms_deg_per_frame3']
                for r in selected])})
    rise = np.asarray([r['true_bridge_field_rise_pct'] for r in cases])
    jerk = np.asarray([r['final_jerk_ratio_gt'] for r in cases])
    relation = spearmanr(rise, jerk)
    by_chain = []
    for chain in range(1, 5):
        rows = [r for r in cases if r['chain'] == chain]
        by_chain.append({'chain': chain, 'n': len(rows),
            'true_bridge_field_rise_count': sum(r['true_bridge_field_rise_pct'] > 0 for r in rows),
            'true_bridge_field_rise_pct_mean': average([
                r['true_bridge_field_rise_pct'] for r in rows]),
            'final_jerk_ratio_gt_mean': average([r['final_jerk_ratio_gt'] for r in rows])})
    summary = {
        'case_count': len(cases),
        'true_bridge_field_rise_count_t_0_50_to_0_02': int(np.count_nonzero(rise > 0)),
        'true_bridge_field_rise_pct_mean': average(rise),
        'true_bridge_field_rise_pct_median': float(np.median(rise)),
        'true_bridge_field_rise_vs_final_jerk_ratio_spearman': float(relation.statistic),
        'true_bridge_field_rise_vs_final_jerk_ratio_spearman_p': float(relation.pvalue),
        'free_clean_jerk_rise_count_t_0_22_to_0_02': sum(
            r['free_clean_jerk_t_0_02'] > r['free_clean_jerk_t_0_22'] for r in cases),
        'true_bridge_clean_jerk_rise_count_t_0_22_to_0_02': sum(
            r['true_bridge_clean_jerk_t_0_02'] > r['true_bridge_clean_jerk_t_0_22'] for r in cases),
    }
    result = {'status': 'OFFLINE_FULL40_BRIDGE_FREE_LOW_T_SUMMARY',
        'scope': 'Same archived 4 chains x 5 offsets x 2 seeds, no training or default changes',
        'summary': summary, 'by_time': by_time, 'by_chain': by_chain, 'cases': cases,
        'limitations': [
            'Forty windows share four source chains and two seeds; p-value is descriptive, not independent-sample inference.',
            'True-prefix GT bridge is teacher-forced and injects unknown future, never deployable.',
            'Field residual is normalized gesture-channel RMS across all 47 joints, not arm-specific SO(3) error.',
            'Free-to-bridge gap may include valid motion diversity; association does not establish causal jitter mechanism.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary': summary, 'by_time': by_time, 'by_chain': by_chain}, indent=2))


if __name__ == '__main__':
    main()
