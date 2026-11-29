"""Summarize real probe receipts without treating FK as physical ground truth."""
import argparse
import json
from pathlib import Path


def summarize(paths):
    runs, motions = [], []
    for path in paths:
        document = json.loads(Path(path).read_text(encoding='utf-8'))
        previous, pending = None, {}
        for event in document['events']:
            if event['kind'] == 'initial_readonly':
                previous = event['state']
            elif event['kind'] == 'motion_request':
                pending[event['command_id']] = event
            elif event['kind'] == 'motion_receipt':
                request = pending[event['command_id']]
                state = event['result']
                payload = request['payload']
                actual = state['raw']['actual']
                row = {'run': Path(path).parent.name, 'command_id': event['command_id'],
                       'requested_delta_mm': [payload.get(k, 0) for k in ('dx_mm', 'dy_mm', 'dz_mm')],
                       'before_fk_mm': previous['xyz_mm'], 'after_fk_mm': state['xyz_mm'],
                       'actual_fk_delta_mm': [b-a for a, b in zip(previous['xyz_mm'], state['xyz_mm'])],
                       'elapsed_s': event['monotonic_s']-request['monotonic_s'],
                       'outcome': state['outcome'], 'fault': state['fault'],
                       'pause_reason': state.get('pause_reason'),
                       'endpoint_evidence': state.get('endpoint_evidence'),
                       'before_raw': previous['raw']['actual']['raw'], 'after_raw': actual['raw'],
                       'after_goals_raw': actual['goal_raw'], 'status': actual['status'],
                       'voltage_raw': actual['voltage_raw'], 'torque': actual['torque'],
                       'calibration_raw': state['raw']['calibration_raw']}
                motions.append(row)
                previous = state
        runs.append({'run': Path(path).parent.name, 'status': document['status'],
                     'message': document.get('message')})
    return {'schema_version': 1, 'date_local': '2026-11-30',
            'scope': 'Empty gripper real motion; no grasp, ASR, or LLM calls in this batch',
            'measurement': 'Encoder FK from course model; not independent millimetre ground truth',
            'independent_physical_accuracy_verified': False,
            'pick_place_attempted': False, 'motion_receipts': len(motions),
            'runs': runs, 'motions': motions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journals', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.journals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {result["motion_receipts"]} real motion receipts to {args.out}')


if __name__ == '__main__':
    main()
