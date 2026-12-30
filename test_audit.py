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
