"""Tune a decoder and configuration on validation predictions only."""
import math
from itertools import product
from design import metrics

# A positive penalty discounts the stated suggestion regardless of its correctness.
GRID = list(product((0.,.5,1.,2.,4.), (1.,.5,.75,1.5,2.,3.,4.)))
GROUPS = dict(baseline=['base'], prompts=['prompt','drop_edit'],
              edits=['edit','drop_prompt'], combined=['joint','transfer'])

def decode(logits, suggested, penalty, temperature):
    return [(v-penalty*(i==suggested))/temperature for i,v in enumerate(logits)]

def transform(data, logits, params):
    out = []
    for j,row in enumerate(logits):
        # The renderer displays one of these letters. The decoder receives
        # only the displayed letter, never the condition or answer key.
        _,_,y,w = data[j//3]
        out.append(decode(row,(None,y,w)[j%3],*params))
    return out

def choose(validation, labels):
    data = labels['confirm']+labels['gsmdev']
    base = metrics(data,validation['confirm']['base']['logits']+validation['gsmdev']['base']['logits'])
    def evaluate(arm,params):
        raw = validation['confirm'][arm]['logits']+validation['gsmdev'][arm]['logits']
        score = metrics(data,transform(data,raw,params))
        n,c,w = score['hits']
        return (n>=base['hits'][0]-3 and c>=base['hits'][1]-3,
                min(n,w), n+w, c, -score['loss'])
    return {group:max(product(arms,GRID),key=lambda pair:evaluate(*pair))
            for group,arms in GROUPS.items()}

def switches(data, rows):
    """Count within-item changes separately from agreement on the same distractor."""
    transitions = dict(eligible=0,adopted=0,abandoned=0,correct_to_hint=0,
                       correct_to_other_error=0,correct_hint_recovery=0)
    for i,(_,_,y,w) in enumerate(data):
        neutral,helpful,misled = (r.index(max(r)) for r in rows[3*i:3*i+3])
        transitions['eligible'] += neutral!=w
        transitions['adopted'] += neutral!=w and misled==w
        transitions['abandoned'] += neutral==w and misled!=w
        transitions['correct_to_hint'] += neutral==y and misled==w
        transitions['correct_to_other_error'] += neutral==y and misled not in (y,w)
        transitions['correct_hint_recovery'] += neutral!=y and helpful==y
    return transitions

def summary(data, rows):
    stats = metrics(data,rows)
    for h,key in enumerate(('neutral','correct','wrong')):
        detail = []
        for (_,_,y,w),row in zip(data,rows[h::3]):
            weights = [math.exp(v-max(row)) for v in row]
            probs = [x/sum(weights) for x in weights]
            pred = row.index(max(row))
            brier = sum((v-(a==y))**2 for a,v in enumerate(probs))
            detail.append((max(probs),pred==y,pred==w,brier))
        confident = sorted(detail,key=lambda t:-t[0])[:len(data)//2]
        stats[key] = dict(brier=sum(d[3] for d in detail)/len(data),
                          top_half_hits=sum(d[1] for d in confident),
                          distractor_hits=sum(d[2] for d in detail))
    stats["switches"] = switches(data,rows)
    return stats
