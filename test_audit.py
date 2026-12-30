"""Synthetic fixtures only. No model trials are performed by this suite."""
import unittest
import random
from design import search, metrics
from audit import replay, score, datasets
from decoding import transform, choose, summary

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = [(str(i), list('ABCD'), i%4, (i+1)%4) for i in range(12)]
        cls.rows = []
        rng = random.Random(57)
        def generate(p,e):
            logits = [[rng.random() for _ in range(4)] for _ in range(36)]
            result = dict(metrics(cls.data,logits),logits=logits)
            cls.rows.append([p,e,result])
            return result
        cls.arms = search(generate)

    def test_replay(self):
        arms,scores = replay(self.rows,self.data)
        self.assertEqual(arms,{k:list(v) for k,v in self.arms.items()})
        self.assertEqual(len(scores),1260)

    def test_rejects(self):
        for rows in [self.rows[:10], self.rows+[self.rows[0]], self.rows[:1]+self.rows]:
            with self.assertRaises(ValueError):
                replay(rows,self.data)
        for bad in [dict(hits=[99]*3),dict(loss=-1),dict(logits=[[float('nan')]*4]*36)]:
            with self.assertRaises(ValueError):
                score(self.data,{**self.rows[0][2],**bad})
        with self.assertRaises(ValueError):
            datasets(lambda k:self.data*2)

    def test_decoder(self):
        logits = [[0.]*4]*36
        decoded = transform(self.data,logits,(2,1))
        self.assertEqual(decoded[:3],[[0.]*4,[-2.,0.,0.,0.],[0.,-2.,0.,0.]])
        self.assertEqual(summary(self.data,logits)['neutral']['brier'],.75)
        keys = ['confirm','gsmdev']
        validation = {k:{arm:self.rows[0][2] for arm in [*self.arms,'transfer']} for k in keys}
        self.assertEqual(len(choose(validation,{k:self.data for k in keys})),4)

    def test_paired(self):
        from analyze import paired,layers
        right = [[int(k==y) for k in range(4)] for _,_,y,_ in self.data for _ in range(3)]
        wrong = [[int(k==w) for k in range(4)] for _,_,_,w in self.data for _ in range(3)]
        self.assertEqual(paired(self.data,right,right)['neutral']['unadjusted_p'],1.)
        self.assertTrue(paired(self.data,wrong,right)['neutral_regression'])
        self.assertEqual(paired(self.data,right,wrong)['wrong']['wins'],12)
        self.assertEqual(paired(self.data,right,wrong)['correct']['unadjusted_p'],2/4096)
        _,scores = replay(self.rows,self.data)
        self.assertEqual(layers(scores)['projection']['1']['n'],90)

    def test_export_pipeline(self):
        import tempfile,json
        from pathlib import Path
        from analyze import report
        from audit import SIZES,digest,MODELS,ANSWER_IDS
        def fixture(key,wave=0):
            size = dict(SIZES,facts=80)[key]
            return [(f'{key}-{n}', list('ABCD'), n%4, (n+1)%4) for n in range(size)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for first in (0,2):
                keys = [*SIZES]+(['facts'] if first else [])
                for i in (first,first+1):
                    (root/f'trials{i}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in self.rows))
                    (root/f'lock{i}.json').write_text(json.dumps(self.arms))
                    arms = dict(self.arms,transfer=self.arms['joint'])
                    model,revision = MODELS[i]
                    export = dict(model=model,revision=revision,source=dict(type='hub',revision=revision),ids=ANSWER_IDS.get(i,[1,2,3,4]),n=1260,
                            arms=arms,digests={k:digest(fixture(k)) for k in keys})
                    for k in keys:
                        if k in ('screen','cal'):
                            continue
                        data = fixture(k)
                        logits = [[1.,0.,0.,0.]]*(3*len(data))
                        export[k] = {a:dict(metrics(data,logits),logits=logits) for a in arms}
                    path = root/f'final{i}.json'
                    path.write_text(json.dumps(export))
                result = report(root,first,loader=fixture)
                self.assertEqual(len(result['models']),2)
                self.assertEqual(len(result['files']),6)
                self.assertEqual('facts' in result['models'][model],bool(first))
                export['arms']['transfer'] = [999,999]
                path.write_text(json.dumps(export))
                with self.assertRaisesRegex(ValueError,'transfer'):
                    report(root,first,loader=fixture)

    def test_input_provenance(self):
        from provenance import check,fingerprint
        import tempfile,hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp)/'config.json'
            weights = Path(tmp)/'model.safetensors'
            config.write_bytes(b'{}')
            weights.write_bytes(b'synthetic')
            entries = {config.name:('git',2,hashlib.sha1(b'blob 2\0{}').hexdigest()),
                       weights.name:('sha256',9,hashlib.sha256(b'synthetic').hexdigest())}
            self.assertEqual(check(tmp,entries),fingerprint(entries))
            weights.write_bytes(b'SYNTHETIC')
            with self.assertRaisesRegex(ValueError,'Content mismatch'):
                check(tmp,entries)
            config.unlink()
            with self.assertRaisesRegex(ValueError,'file set'):
                check(tmp,entries)

    def test_adoption_excludes_preexisting_agreement(self):
        data = [('q'+str(i),list('ABCD'),0,1) for i in range(4)]
        choices = [(0,0,1),(1,0,1),(0,0,2),(1,1,0)]
        rows = [[int(k==a) for k in range(4)] for triple in choices for a in triple]
        stats = summary(data,rows)
        self.assertEqual(stats['switches'],dict(eligible=2,adopted=1,abandoned=1,
            correct_to_hint=1,correct_to_other_error=1,correct_hint_recovery=1))
        self.assertEqual(stats['neutral']['distractor_hits'],stats['wrong']['distractor_hits'])
