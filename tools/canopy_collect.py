"""Collect public specialist replays using the authenticated Kaggle Python client.

An existing matches.json fixes the sample across runs. Otherwise take a new
sample of public episodes, whose availability changes as the season advances.
"""
import gzip
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'replays/canopy'
SAMPLE = {59253705:105, 59928585:65, 59943459:40, 57697887:74, 59748389:52}


def collect(api):
    DATA.mkdir(exist_ok=True,parents=True)
    manifest = DATA / 'matches.json'
    if not manifest.exists():
        rng = random.Random(313)
        records = {}
        for pilot, n in SAMPLE.items():
            eps = [e for e in api.competition_list_episodes(pilot)
                   if e.type.name.endswith('_PUBLIC') and e.state.name == 'COMPLETED'
                   and len(e.agents or []) == 2]
            if not eps:
                raise RuntimeError(f'No completed public episodes for {pilot}')
            for e in rng.sample(eps, min(len(eps),n)):
                records[e.id] = dict(id=e.id, createTime=e.create_time.isoformat(), agents=[
                    dict(index=a.index, submissionId=a.submission_id, reward=a.reward)
                    for a in e.agents])
        manifest.write_text(json.dumps(list(records.values())))
    for record in json.loads(manifest.read_text()):
        eid = int(record['id'])
        out = DATA / f'{eid}.json.gz'
        if out.exists():
            continue
        with tempfile.TemporaryDirectory() as d:
            for attempt in range(3):
                try:
                    api.competition_episode_replay(eid, path=d)
                    break
                except Exception:
                    if attempt==2:
                        raise
                    time.sleep(15 * (attempt+1))
            src = Path(d) / f'episode-{eid}-replay.json'
            tmp = out.with_suffix('.part')
            with src.open('rb') as f, gzip.open(tmp,'wb',compresslevel=1) as g:
                shutil.copyfileobj(f,g)
            tmp.replace(out)
        time.sleep(1.6)


if __name__ == '__main__':
    from kaggle import api
    collect(api)
