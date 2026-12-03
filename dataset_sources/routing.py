"""Persistent Chinese/Chinese/other audit rotation; no corpus mutation.

next is read-only. complete is called once at the end of an actual audit run,
including documented refusals, never for an idle/target-reached check.
"""
import argparse
import fcntl
import json
from pathlib import Path

ORDER = ('zh', 'zh', 'other')


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {'schema_version': '1.0', 'completed_runs': []}


def next_route(path):
    state = load(path)
    count = len(state['completed_runs'])
    return {'completed_runs': count, 'cycle_position': count % 3, 'preferred_language': ORDER[count % 3]}


def complete(path, run_id, actual_language, evidence, fallback_reason=None):
    from .worker import atomic_json, utc
    path = Path(path)
    if actual_language not in {'zh', 'other'} or not run_id or not evidence:
        raise ValueError('run_id_language_and_evidence_required')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(path)
        previous = next((r for r in state['completed_runs'] if r['run_id'] == run_id), None)
        if previous:
            if (previous['actual_language'], previous['evidence'], previous.get('fallback_reason')) != (actual_language, evidence, fallback_reason):
                raise ValueError('conflicting_run_completion')
            return previous
        preferred = ORDER[len(state['completed_runs']) % 3]
        if preferred != actual_language and not fallback_reason:
            raise ValueError('documented_fallback_reason_required')
        record = {'run_id': run_id, 'preferred_language': preferred, 'actual_language': actual_language,
                  'evidence': evidence, 'fallback_reason': fallback_reason, 'completed_at': utc()}
        state['completed_runs'].append(record)
        atomic_json(path, state)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['next', 'complete'])
    parser.add_argument('--state', type=Path, default=Path(__file__).resolve().parent / 'work/pipeline/route-state.json')
    parser.add_argument('--run-id'); parser.add_argument('--language', choices=['zh', 'other'])
    parser.add_argument('--evidence'); parser.add_argument('--fallback-reason')
    args = parser.parse_args()
    result = next_route(args.state) if args.command == 'next' else complete(args.state, args.run_id, args.language, args.evidence, args.fallback_reason)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
