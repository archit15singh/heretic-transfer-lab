"""Replay search and validate both workers before counting a wave."""
import json
import math
from pathlib import Path
from hashlib import sha256
from design import MODELS, metrics, search
from questions import split, digest

ANSWER_IDS = {0:[362,425,356,422], 1:[1098,1133,1102,1152]}
MANIFESTS = {
    2:'6a47fd4b303b91e651f9eda461e0b29757662edd82a316f2f0e2c4bee394afeb',
    3:'b1fb4682dce9151caec43ca07acf81c3c11476b0dd3129761100fb6f021ea6e9',
}
SIZES = dict(cal=24, screen=12, confirm=80, test=240, gsmdev=80, gsm=160)
TASKS = ('confirm','gsmdev','test','gsm')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def datasets(loader=split, wave=0):
    seen = set()
    sets = {}
    sizes = dict(SIZES, facts=80) if wave else SIZES
    for key,n in sizes.items():
        data = loader(key,wave) if wave else loader(key)
        require(len(data)==n, key)
        for question, choices, y, wrong in data:
            normalized = ' '.join(question.casefold().split())
            require(normalized and normalized not in seen, 'duplicate question in '+key)
            seen.add(normalized)
            require(len(set(choices))==4 and y in range(4) and wrong in range(4) and y!=wrong, key)
        sets[key] = data
    return sets

def score(data, saved):
    require(set(saved)=={'hits','loss','logits'}, 'score fields')
    rows = saved['logits']
    require(len(rows)==3*len(data) and all(len(r)==4 and all(
        type(v) in (int,float) and math.isfinite(v) for v in r) for r in rows), 'invalid logits')
    actual = metrics(data,rows)
    require(actual['hits']==saved['hits'] and actual['loss']==saved['loss'], 'metric mismatch')
    return actual

def replay(records, screen):
    records = iter(records)
    scores = {}
    def run(p,e):
        entry = next(records,None)
        require(entry and entry[:2]==[p,e] and len(entry)==3, f'expected {p},{e} at {len(scores)+1}')
        require((p,e) not in scores, 'duplicate configuration')
        scores[p,e] = score(screen,entry[2])
        return scores[p,e]
    arms = search(run)
    require(len(scores)==1260 and not list(records), 'trial count')
    return {k:list(pair) for k,pair in arms.items()},scores

def audit(root, first=0, loader=split):
    require(first in (0,2), "model pair")
    sets = datasets(loader,first//2)
    digests = {k:digest(v) for k,v in sets.items()}
    locks, results, screens, files = {},{},{},{}
    def read(name):
        raw = (Path(root)/name).read_bytes()
        files[name] = sha256(raw).hexdigest()
        return raw
    for i in (first,first+1):
        rows = map(json.loads,read(f'trials{i}.jsonl').splitlines())
        locks[i],screens[i] = replay(rows,sets['screen'])
        require(locks[i]==json.loads(read(f'lock{i}.json')), 'winner mismatch')
    for i in locks:
        result = json.loads(read(f'final{i}.json'))
        expected = dict(locks[i],transfer=locks[i^1]['joint'])
        require((result['model'],result['revision'])==MODELS[i], 'model')
        if first:
            require(result.get('source') in (
                dict(type='hub',revision=MODELS[i][1]),
                dict(type='verified_input',manifest=MANIFESTS[i])), 'model source')
        if i in ANSWER_IDS:
            require(result['ids']==ANSWER_IDS[i], 'incorrect token order')
        require(len(result['ids'])==len(set(result['ids']))==4, 'token IDs')
        require(result['digests']==digests and result['n']==len(screens[i]), 'data or count')
        require(result['arms']==expected, 'arms or transfer')
        for task in TASKS + (('facts',) if first else ()):
            require(result[task].keys()==expected.keys(), 'incomplete arms')
            by_pair = {}
            for arm,pair in expected.items():
                saved = result[task][arm]
                score(sets[task],saved)
                require(by_pair.setdefault(tuple(pair),saved)==saved, 'inconsistent repeated arm')
        results[i] = result
    return files,results,screens,sets

if __name__=='__main__':
    import sys
    files,results,screens,_ = audit(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 0)
    print(json.dumps(dict(files=files,verified={results[i]['model']:len(s) for i,s in screens.items()}),indent=2))
