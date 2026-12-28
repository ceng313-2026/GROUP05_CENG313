"""Play three rounds using only the extracted submission and installed dependencies."""
import argparse
import os
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(plain):
    ns = {}
    # Kaggle may exec the source without defining __file__.
    exec(compile(Path('main.py').read_text(), 'main.py', 'exec'), ns)
    assert [key for key, value in ns.items() if callable(value)][-1] == 'agent'
    agent = ns['agent']
    deck = agent({'select': None})
    assert deck == list(map(int, (ROOT/'decks/canopy/petit.csv').read_text().split()))
    assert ns['_BOT'].tactics == (not plain)
    from cg.game import battle_start, battle_select, battle_finish
    from cg.api import to_observation_class
    from canopy_policy import Canopy
    for rd, name in enumerate(['hydrapple', 'double_froslass', 'petit'], 1):
        opponent = Canopy(Path.cwd(), ROOT/'decks/canopy'/f'{name}.csv', tactics=False)
        obs, _ = battle_start(deck, opponent.deck, rd == 2)
        try:
            for step in range(3000):
                c, s = obs['current'], obs.get('select')
                if c['result'] != -1:
                    break
                c['round'] = rd
                obs['remainingOverageTime'] = 540.
                if c['yourIndex'] == 0:
                    answer = agent(to_observation_class(obs) if rd == 2 else obs)
                else:
                    answer = opponent(obs)
                assert s['minCount'] <= len(answer) <= s['maxCount']
                assert len(set(answer)) == len(answer)
                assert all(0 <= j < len(s['option']) for j in answer)
                obs = battle_select(answer)
            assert c['result'] != -1 and not opponent.failures
            print(name, 'winner', c['result'], 'steps', step)
        finally:
            battle_finish()
    policy = ns['_BOT']
    print('inferences', policy.evals, 'events', dict(getattr(policy, 'changes', {})))
    assert policy.evals and not (policy.failures or policy.rescues or policy.search_errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plain', action='store_true', help='check the control archive')
    plain = parser.parse_args().plain
    filename = 'wisp_plain.tar.gz' if plain else 'wisp.tar.gz'
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(ROOT/'submissions'/filename) as bundle:
            assert all(item.isdir() or item.isfile() for item in bundle)
            bundle.extractall(temp, filter='data')
        old = Path.cwd()
        try:
            os.chdir(temp)
            check(plain)
        finally:
            os.chdir(old)
