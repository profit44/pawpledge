
import json, sys, random
import numpy as np
sys.path.insert(0, '/workspace/petfinder-pawpledge/ml')
import antibot as A
cfg = json.load(open('/workspace/petfinder-pawpledge/artifacts/antibot_config.json'))['config']
rng = random.Random(3)
cases = []
for k in range(300):
    n = rng.randint(1, 40)
    t = 0; ev = []
    pool = [rng.getrandbits(64) for _ in range(rng.randint(1, 5))]
    for i in range(n):
        t += rng.choice([rng.uniform(1, 60), rng.uniform(60, 3600), rng.uniform(3600, 30000), 21600 + rng.uniform(-100, 100), 86400 * rng.uniform(0.5, 2)])
        h = rng.choice(pool)
        if rng.random() < 0.3:
            h ^= sum(1 << b for b in rng.sample(range(64), rng.randint(1, 6)))
        ev.append({'t': t, 'dhash': format(h, '016x'), 'session': rng.randint(0, 5)})
    rng.shuffle(ev)
    o = A.score_history([A.Event(e['t'], int(e['dhash'], 16), e['session']) for e in ev], cfg)
    cases.append({'events': ev, 'risk': o['risk'], 'signals_fired': o['signals_fired']})
imgs = []
nr = np.random.default_rng(5)
for (h, w) in [(37, 50), (100, 80), (256, 192), (8, 9), (13, 13), (200, 333)]:
    im = nr.random((h, w)) * 255
    if h > 20: im[5:15, 5:15] += 60
    imgs.append({'h': h, 'w': w, 'gray': im.flatten().round(3).tolist(), 'dhash': format(A.dhash_from_gray(im), '016x')})
json.dump({'note': 'Reference outputs of ml/antibot.py score_history and dhash_from_gray for TS parity tests', 'cases': cases, 'imgs': imgs, 'cfg': cfg}, open('/workspace/petfinder-pawpledge/tests/fixtures/antibot_parity_reference.json', 'w'))
print(len(cases), [i['dhash'] for i in imgs])
