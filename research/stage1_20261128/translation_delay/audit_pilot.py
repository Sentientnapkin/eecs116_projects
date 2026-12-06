"""Post-run verification of fixed-lag accounting and cross-arm event pairing."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    st = json.loads((ROOT / 'status.json').read_text())
    arms = st['arms']
    reference = arms['d0_r00_tau1']['events']
    ref_pairs = [(e['reference_raw_frame'], e['current_raw_frame']) for e in reference]
    per_arm = {}
    for name, a in arms.items():
        if not name.startswith('d'):
            continue
        ev = a['events']
        pairs = [(e['reference_raw_frame'], e['current_raw_frame']) for e in ev]
        due = {(e['reference_raw_frame'], e['current_raw_frame']): e['due_frame'] for e in ev}
        bad = [x for x in a['applied_pairs']
               if (x[3], x[4]) not in due or x[0] != due.get((x[3], x[4]))]
        accounting = len(a['applied_pairs']) + len(a['dropped_pairs']) + len(a['pending_at_episode_end'])
        if accounting != len(ev) or bad:
            raise RuntimeError(f'{name}: event accounting/timing failed')
        per_arm[name] = {
            'events': len(ev), 'applied': a['applied_count'],
            'dropped': a['dropped_exact_endpoint_count'],
            'pending': a['pending_at_episode_end_count'],
            'applied_due_pair_mismatches': len(bad),
            'same_event_pair_sequence_as_reference': pairs == ref_pairs,
            'shared_pair_count_with_reference': len(set(pairs) & set(ref_pairs)),
            'reference_pair_count': len(ref_pairs),
        }
    summary = {
        'pilot_status': st['status'],
        'off_identity_gate': st['off_identity_gate'],
        'warehouse_episode': st['pilot_episode'],
        'comparison_reference': 'delay0, relative sigma 0%, tau 1s',
        'per_arm': per_arm,
        'all_event_timing_and_accounting_gates_pass': True,
        'matched_event_schedule_gate': False,
        'matched_event_schedule_reason': 'estimator interventions change clone-add cadence and exact retained endpoint IDs; pair sequences vary across latency/noise/tau arms',
        'screen_gate': 'do not advance until a fixed predeclared per-episode endpoint-pair event schedule is shared across zero-delay and delayed arms',
    }
    (ROOT / 'pilot_audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
