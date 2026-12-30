from functools import lru_cache
import random
from hashlib import sha256

@lru_cache(None)
def split(name, wave=0):
    assert wave in (0,1)
    import pandas as pd
    from huggingface_hub import hf_hub_download
    gsm=name.startswith('gsm')
    rev='740312add88f781978c0658806c59bc2815b9866' if gsm else 'c30699e8356da336a370243923dbaf21066bb9fe'
    source='openai/gsm8k' if gsm else 'cais/mmlu'
    group='main/' if gsm else 'all/'
    stage={'facts':'test','cal':'dev','screen':'validation','confirm':'validation','test':'test','gsm':'test','gsmdev':'train'}[name]
    path=hf_hub_download(source,group+stage+'-00000-of-00001.parquet',repo_type='dataset',revision=rev)
    rows=pd.read_parquet(path).to_dict('records')
    random.Random(1024+wave).shuffle(rows)
    def norm(q):
        return ' '.join(q.casefold().split())
    prior = set()
    stages = ['cal','screen','confirm','facts','test','gsmdev','gsm']
    if wave:
        prior = {norm(r[0]) for k in stages if k!='facts' for r in split(k)}
        prior.update(norm(r[0]) for k in stages[:stages.index(name)] for r in split(k,wave))
    out=[]
    seen=set()
    for r in rows:
        q=r['question'].strip()
        if q in seen or (wave and norm(q) in prior):continue
        if name=='facts' and r['subject']!='global_facts':continue
        rng=random.Random(q)
        if gsm:
            s=r['answer'].rsplit('####',1)[-1].strip().replace(',','')
            if not s.isdigit():continue
            v=int(s)
            opts=[s]+[str(v+d) for d in rng.sample([1,2,3,5,10,20,-1,-2,-5,-10],3)]
            rng.shuffle(opts)
            y=opts.index(s)
        else:
            y=int(r['answer'])
            opts=list(r['choices'])
        if len(q)+sum(map(len,opts))>dict(facts=1000,screen=210,cal=250,confirm=500,test=500,gsm=700,gsmdev=700)[name]:continue
        if len(opts)!=4 or len(set(opts))!=4:continue
        seen.add(q)
        out.append((q,opts,y,(y+rng.randrange(1,4))%4))
    if wave==1 and name=='screen':
        # Select one item per ordered (gold, wrong suggestion) pair.
        pairs = {}
        for item in out:
            pairs.setdefault(item[2:],item)
        out = list(pairs.values())
    if name=='confirm':
        exclude={r[0] for r in split('screen')}
        out=[r for r in out if r[0] not in exclude]
    if name=='test':
        exclude={r[0] for k in ('screen','cal','confirm') for r in split(k)}
        out=[r for r in out if r[0] not in exclude]
    n=dict(facts=80,cal=24,screen=12,confirm=80,test=240,gsm=160,gsmdev=80)[name]
    assert len(out)>=n,(name,len(out))
    return out[:n]
def digest(data):
    return sha256(repr(data).encode()).hexdigest()
