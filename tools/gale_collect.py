"""Collect a reproducible sample of public BO3 replays with the Kaggle Python API."""
import gzip
import json
from pathlib import Path
import tempfile
import time

DATA = Path(__file__).resolve().parents[1]/'replays/gale_v3'
PILOTS = [('main', 58957556, 1000), ('extra', 59965914, 120)]


def manifests(api):
    used = set()
    DATA.mkdir(parents=True, exist_ok=True)
    for name, pilot, limit in PILOTS:
        path = DATA/f'{name}.json'
        if not path.exists():
            records = []
            for e in api.competition_list_episodes(pilot):
                if (e.id in used or not e.type.name.endswith('_PUBLIC')
                        or e.state.name != 'COMPLETED' or len(e.agents or []) != 2):
                    continue
                records.append(dict(id=e.id, endTime=e.end_time.isoformat(), agents=[
                    dict(index=a.index, submissionId=a.submission_id, reward=a.reward)
                    for a in e.agents]))
            records.sort(key=lambda e: e['endTime'], reverse=True)
            if not records:
                raise RuntimeError(f'No public games for {pilot}')
            path.write_text(json.dumps(records[:limit]))
        used.update(e['id'] for e in json.loads(path.read_text()))
    return sorted(used)


def collect(api):
    for eid in manifests(api):
        path = DATA/f'{eid}.json.gz'
        if path.exists():
            continue
        with tempfile.TemporaryDirectory() as folder:
            for delay in (20, 60, 120, None):
                try:
                    api.competition_episode_replay(eid, path=folder)
                    break
                except Exception:
                    if delay is None:
                        raise
                    time.sleep(delay)
            data = (Path(folder)/f'episode-{eid}-replay.json').read_bytes()
            tmp = path.with_suffix('.part')
            tmp.write_bytes(gzip.compress(data, 1))
            tmp.replace(path)
        time.sleep(1.6)


if __name__ == '__main__':
    from kaggle import api
    collect(api)
