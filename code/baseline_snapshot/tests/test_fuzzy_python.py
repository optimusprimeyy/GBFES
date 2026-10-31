"""Independent literal references to the supplied MATLAB formulas.

These tests compare Python implementations of the formulas. They do not claim
that an actual MATLAB engine was available or executed.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from benchmark_data import shared_split
from benchmark_fuzzy import FGAS,WFRDA,MFGAD
from run_python_fuzzy import main,verify_reference


def reference_fgas(x,sigma):
    n,m=x.shape
    a=np.zeros((n,n))
    for j in range(m):
        r=1-cdist(x[:,[j]],x[:,[j]],metric='cityblock')
        r[r<sigma]=0
        density=r.sum(axis=1)/n
        a+=cdist(density[:,None],density[:,None])
    degree=a.sum(axis=1)
    if not degree.any():return np.zeros(n)
    transition=np.linalg.solve(np.diag(degree),a)
    current=np.ones(n)/n;previous=np.ones(n)
    while np.sum(np.abs(previous-current))>.0001:
        previous=current.copy();current=.1+.9*current@transition
    span=max(current)-min(current)
    return (current-min(current))/span if span else np.zeros(n)


def reference_wfrda(x,sigma,numeric):
    n,m=x.shape;density=np.zeros((n,m));entropy=np.zeros(m)
    for k in range(m):
        radius=sigma if numeric[k] else 0
        relation=np.zeros((n,n))
        for i in range(n):
            for j in range(n):
                a,b=x[i,k],x[j,k]
                relation[i,j]=(float(a==b) if radius==0 else
                    max(min((b-a+radius)/radius,(a-b+radius)/radius),0))
        for i in range(n):density[i,k]=sum(relation[i])/n
        entropy[k]=sum(-(1/n)*np.log2(sum(relation[i])/n) for i in range(n))
    if sum(entropy)==0:return np.zeros(n)
    weights=entropy/sum(entropy)
    return np.array([sum((1-density[i])*weights) for i in range(n)])


def reference_relation(x,radii):
    if np.all(radii==0):return (cdist(x,x,metric='cityblock')==0).astype(float)
    distance=cdist(x[:,[0]],x[:,[0]],metric='cityblock')
    distance[distance>radii[0]]=1
    result=1-distance
    for j in range(1,len(radii)):
        distance=cdist(x[:,[j]],x[:,[j]],metric='cityblock')
        distance[distance>radii[j]]=1
        result=np.minimum(result,1-distance)
    return result


def reference_mfgad(x,lammda,numeric):
    n,m=x.shape
    radii=np.array([np.sqrt(np.mean((x[:,j]-x[:,j].mean())**2))/lammda
                    if numeric[j] else 0 for j in range(m)])
    entropy=np.empty(m)
    for j in range(m):
        relation=reference_relation(x[:,[j]],radii[[j]])
        entropy[j]=sum(-(1/n)*np.log2(sum(relation[i])/n) for i in range(n))
    de=sorted(range(m),key=lambda j:-entropy[j])
    asc=sorted(range(m),key=lambda j:entropy[j])
    weight=np.zeros((n,m));fd=np.zeros((n,m));fa=np.zeros((n,m))
    for k in range(m):
        one=reference_relation(x[:,[k]],radii[[k]])
        descending=reference_relation(x[:,de[:m-k]],radii[de[:m-k]])
        ascending=reference_relation(x[:,asc[:m-k]],radii[asc[:m-k]])
        for i in range(n):
            weight[i,k]=sum(one[i])/n
            fd[i,k]=sum(descending[i]);fa[i,k]=sum(ascending[i])
    result=np.empty(n)
    for i in range(n):
        de_total=sum((fd[i,k]-fd[i,k-1])/fd[i,k] for k in range(1,m))
        as_total=sum((fa[i,k]-fa[i,k-1])/fa[i,k] for k in range(1,m))
        result[i]=1-(sum(weight[i])/m)*np.sqrt((de_total+as_total)/(2*m-2))
    return result


class PortTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(31)
        self.x=np.c_[rng.random((13,3)),rng.integers(2,5,13)]
        self.mask=np.array([True,True,True,False])

    def test_fgas_literal_reference_and_blocks(self):
        for sigma in [0,.05,.4,.95,1]:
            expected=reference_fgas(self.x,sigma)
            for block in [1,4,256]:
                np.testing.assert_allclose(FGAS(self.x,sigma,block_size=block),expected,rtol=1e-10,atol=1e-10)

    def test_wfrda_literal_reference_and_blocks(self):
        for sigma in [0,.1,.7,2]:
            expected=reference_wfrda(self.x,sigma,self.mask)
            for block in [1,4,256]:
                np.testing.assert_allclose(WFRDA(self.x,sigma,self.mask,block_size=block),expected,rtol=1e-12,atol=1e-12)

    def test_mfgad_literal_reference_and_blocks(self):
        for parameter in [.1,.5,1,2]:
            expected=reference_mfgad(self.x,parameter,self.mask)
            for block in [1,4,256]:
                np.testing.assert_allclose(MFGAD(self.x,parameter,self.mask,block_size=block),expected,rtol=1e-12,atol=1e-12)

    def test_mfgad_ties_mixed_zero_radius_and_nominal_only(self):
        x=np.c_[np.arange(10)%2,np.arange(10)%2,np.ones(10)*2,np.arange(10)%3]
        mask=np.array([True,True,False,False])
        for numeric in [mask,np.zeros(4,dtype=bool)]:
            np.testing.assert_allclose(MFGAD(x,.5,numeric),reference_mfgad(x,.5,numeric),atol=1e-12)
        # Identical category counts with different row order expose rounding
        # changes in fuzzyentropy.m's sequential accumulation and feature sort.
        rng=np.random.default_rng(8)
        base=np.r_[np.zeros(3),np.ones(4),np.full(5,2.)]
        for _ in range(40):
            x=np.column_stack([rng.permutation(base) for j in range(5)])
            mask=np.zeros(5,dtype=bool)
            np.testing.assert_allclose(MFGAD(x,.5,mask),reference_mfgad(x,.5,mask),atol=1e-12)

    def test_constants_singletons_and_invalid_inputs(self):
        for n in [1,2,8]:
            x=np.ones((n,3));mask=np.ones(3,dtype=bool)
            for sigma in [0,.4,1]:
                np.testing.assert_array_equal(FGAS(x,sigma),np.zeros(n))
                np.testing.assert_array_equal(WFRDA(x,sigma,mask),np.zeros(n))
            np.testing.assert_array_equal(MFGAD(x,.1,mask),np.ones(n))
        with self.assertRaises(ValueError):MFGAD(np.ones((3,1)),1)
        with self.assertRaises(ValueError):MFGAD(self.x,0,self.mask)
        with self.assertRaises(ValueError):WFRDA(self.x,-1,self.mask)
        with self.assertRaises(ValueError):FGAS(self.x,2)
        with self.assertRaises(ValueError):FGAS(self.x,.1,block_size=0)

    def test_complete_three_split_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rng=np.random.default_rng(9)
            x=np.c_[rng.random((24,2)),np.tile([2,3],12)]
            y=np.r_[np.zeros(16),np.ones(8)]
            savemat(root/'fixture.mat',dict(trandata=np.c_[x,y]))
            for seed in [42,43,44]:shared_split('fixture',seed,root,root/'reference')
            argv=['--datasets','fixture','--data-dir',str(root),'--output',str(root/'out'),
                '--reference-output',str(root/'reference'),'--seeds','42','43','44','--block-size','4']
            with contextlib.redirect_stdout(io.StringIO()):main(argv)
            details=pd.read_csv(root/'out/test_details.csv',float_precision='round_trip')
            summary=pd.read_csv(root/'out/test_summary.csv',float_precision='round_trip')
            self.assertEqual(len(details),9)
            self.assertTrue(summary.three_splits_complete.all())
            for complete in (root/'out/jobs').glob('*/*/complete.json'):
                record=json.loads(complete.read_text())
                grid=pd.read_csv(complete.parent/'training_grid.csv',float_precision='round_trip')
                best=grid.loc[grid.train_auc.idxmax()]
                self.assertEqual(json.loads(best.parameters),record['parameters'])
                with np.load(complete.parent/'test_scores.npz') as scores:
                    self.assertAlmostEqual(roc_auc_score(scores['labels'],scores['scores']),record['test_auc'])
                self.assertEqual(record['reference_split'],'exact_match')
            for row in summary.itertuples():
                values=details[details.method==row.method].test_auc
                self.assertAlmostEqual(row.mean,values.mean());self.assertAlmostEqual(row.std,values.std(ddof=1))
            log=io.StringIO()
            with contextlib.redirect_stdout(log):main(argv)
            self.assertEqual(log.getvalue().count('SKIP '),9)
            bad=root/'missing_reference'
            with self.assertRaises(FileNotFoundError):verify_reference(bad,'fixture',42,np.array([1]),np.array([2]),'hash')


if __name__=='__main__':unittest.main()
