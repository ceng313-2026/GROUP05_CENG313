"""Restore pinned public PPO assets from our own Kassadin submission archive."""
import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'build/canopy/runtime'
FILES = {
    'model.pt': '7c88c57d42115e1c6ef06a6fc7d0364beaea9dc1047401f7b9343db233efe239',
    'data/embed_pca.npz': '1b550244ca8541f0f7e1681d7b9eadfb40e68bec74c650d8430ea17bcf79dafd',
    'data/lingering_effects.json': '34072c1bf2f25691d7dd6c5e6295f3ef2a90e2fadde0b9b09cec0b1d36038505',
}


def verify(runtime=RUNTIME):
    for name, digest in FILES.items():
        path = runtime/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Missing or incorrect {path}. Restore with tools/canopy_setup.py.')


def prepare(archive=None):
    if archive:
        with tarfile.open(archive, 'r:*') as source:
            for member in source:
                name = member.name.removeprefix('./')
                if name in FILES and member.isfile():
                    data = source.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != FILES[name]:
                        raise ValueError(f'Unexpected {name} in archive')
                    dest = RUNTIME/name
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_bytes(data)
    verify()
    shutil.copytree(ROOT/'bots/ppo_meta/ppo_dragapult/ptcg', RUNTIME/'ptcg',
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path,nargs='?',help='downloaded team submission 58161343')
    prepare(p.parse_args().archive)
    print('Verified runtime assets:', RUNTIME)
