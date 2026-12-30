"""Build machine-readable comparisons from complete, audited worker exports."""
import json
import math
from collections import defaultdict
from statistics import mean
from audit import audit, require
from decoding import choose, summary, transform
from design import EDITS

def paired(data, a, b):
    """Compare a to b for each condition with a paired exact sign test."""
    result = {}
    for h,condition in enumerate(('neutral','correct','wrong')):
        wins = losses = 0
        for (_,_,y,_),x,z in zip(data,a[h::3],b[h::3]):
            delta = (x.index(max(x))==y)-(z.index(max(z))==y)
            wins += delta>0
            losses += delta<0
        n = wins+losses
        p = min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        result[condition] = dict(wins=wins,losses=losses,
            delta_pp=100*(wins-losses)/len(data),unadjusted_p=p)
    result['neutral_regression'] = result['neutral']['delta_pp'] < -2
    return result

def layers(scores):
    # Balanced single-factor contrasts. The adaptive joint grid is unbalanced.
    output = {}
    for j,key in enumerate(('center','width','strength','projection')):
        groups = defaultdict(list)
        for e,edit in enumerate(EDITS,1):
            groups[edit[j]].append(scores[0,e]['hits'])
        require(sum(map(len,groups.values()))==270,'incomplete edit sweep')
        output[key] = {str(v):dict(n=len(rows),mean_hit_change=[
            mean(column)-base for column,base in zip(zip(*rows),scores[0,0]['hits'])])
            for v,rows in groups.items()}
    return output

def report(root, first=0, **options):
    files,results,screens,sets = audit(root,first,**options)
    models = {}
    for i,result in results.items():
        valid = ('confirm','gsmdev')
        params = choose({k:result[k] for k in valid},{k:sets[k] for k in valid})
        record = dict(verified=len(screens[i]),revision=result['revision'],
                      arms=result['arms'],decoder=params,screen_effects=layers(screens[i]))
        for task in ('test','gsm') + (('facts',) if first else ()):
            data = sets[task]
            raw = {arm:s['logits'] for arm,s in result[task].items()}
            for group,(arm,setting) in params.items():
                raw['tuned_'+group] = transform(data,raw[arm],setting)
            pairs = [('joint','prompt'),('joint','drop_edit'),('joint','drop_prompt'),
                     ('transfer','joint'),('edit','prompt'),('tuned_combined','tuned_prompts')]
            pairs.extend((a,'base') for a in raw if a!='base')
            record[task] = dict(n=len(data),metrics={k:summary(data,v) for k,v in raw.items()},
                comparisons={a+'_vs_'+b:paired(data,raw[a],raw[b]) for a,b in pairs})
        models[result['model']] = record
    return dict(files=files,models=models)

if __name__=='__main__':
    import sys
    print(json.dumps(report(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0),indent=2,allow_nan=False))
