"""Meaningful protocol checks; no long training or paper-result generation."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.io import savemat,loadmat
from benchmark_data import shared_split,preprocess
from benchmark_shallow import prepare_scorer,load_file,ROOT,candidates
from run_benchmark import select_parameters,execute_job


class ProtocolTests(unittest.TestCase):
    def test_pyod_lof_preserves_batch_scores(self):
        from sklearn.neighbors import LocalOutlierFactor
        x=np.random.default_rng(7).normal(size=(30,4))
        x[-1]+=8
        expected=-LocalOutlierFactor(n_neighbors=5,n_jobs=1).fit(x).negative_outlier_factor_
        actual=prepare_scorer('LOF',x,42)(dict(k=5))
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)

    def test_stratification_and_source_change_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            x=np.arange(63,dtype=float).reshape(21,3)
            y=np.r_[np.zeros(15),np.ones(6)]
            savemat(path/'example.mat',dict(trandata=np.c_[x,y]))
            result=shared_split('example',42,path,path/'output')
            train,test=result[4],result[5]
            self.assertEqual(len(train),10);self.assertEqual(len(test),11)
            self.assertEqual(len(np.intersect1d(train,test)),0)
            self.assertEqual(int(result[1].sum()),3);self.assertEqual(int(result[3].sum()),3)
            repeated=shared_split('example',42,path,path/'output')
            np.testing.assert_array_equal(train,repeated[4])
            savemat(path/'example.mat',dict(trandata=np.c_[x+1,y]))
            with self.assertRaises(ValueError):shared_split('example',42,path,path/'output')

    def test_scaling_does_not_fit_test_and_nominal_values_preserved(self):
        train=np.array([[0.,2.],[2.,3.]])
        test=np.array([[200.,9.]])
        a,b,meta=preprocess(train,test,numeric_mask=np.array([True,False]))
        np.testing.assert_array_equal(a[:,0],[0,1])
        self.assertEqual(b[0,0],100);self.assertEqual(b[0,1],9)
        self.assertEqual(meta['fit_max'],[2.])
        _,clipped,_=preprocess(train,test,numeric_mask=np.array([True,False]),clip=True)
        self.assertEqual(clipped[0,0],1)

    def test_selection_uses_train_only_and_first_tie(self):
        y=np.array([0,0,1,1])
        first=dict(k=2);second=dict(k=3)
        chosen,auc,_=select_parameters(lambda p:np.array([0,0,1,1]),[first,second],y)
        self.assertEqual(chosen,first);self.assertEqual(auc,1.)

    def test_gbfes_singleton_duplicates_and_unmerged_fusion(self):
        sys.path.insert(0,str(ROOT/'GBFES'))
        module=load_file('gbfes_boundary_test',ROOT/'GBFES/GBFES.py')
        for size in [1,2,8]:
            prepared=module.prepare_components(np.zeros((size,3)))
            for merge in [True,False]:
                values=module.score_components(prepared,.4,.5,merge=merge)
                self.assertTrue(np.isfinite(values).all())
                self.assertEqual(len(values),size)
        prepared=dict(distance=np.array([[0.,1.],[1.,0.]]),membership=np.array([0,1]),
            local=np.array([.1,.9]),raw_local=np.array([.2,.8]))
        expected=.5*module.score_components(prepared,.4,1,merge=False)+.5*prepared['raw_local']
        np.testing.assert_allclose(module.score_components(prepared,.4,.5,merge=False),expected)

    def test_same_partition_candidates_reproducible(self):
        x=np.random.default_rng(3).random((30,3))
        a=prepare_scorer('GBFES',x,42)
        params=dict(sigma=.4,alpha=.5,L=8)
        reference=a(params)
        a(dict(sigma=.8,alpha=.9,L=8))
        np.testing.assert_array_equal(reference,a(params))
        np.testing.assert_array_equal(reference,prepare_scorer('GBFES',x,42)(params))

    def test_fgas_matlab_adapter_with_mocked_engine(self):
        # Tests Python staging and routing, not execution of the MATLAB algorithm.
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            x=np.c_[np.linspace(0,1,20),np.tile([2.,3.],10)]
            y=np.r_[np.zeros(14),np.ones(6)]
            savemat(path/'example.mat',dict(trandata=np.c_[x,y]))
            args=SimpleNamespace(data_dir=path,output=path/'output',smoke_test=True,
                device='auto',gbfes_ablation=False,matlab_executable='mock-matlab')
            folder=args.output/'jobs/FGAS/example__42'
            def fake_matlab(command,check):
                self.assertIn('FGAS',command[-1])
                data=loadmat(folder/'matlab_input.mat')
                self.assertNotIn('y_test',data)
                self.assertEqual(data['candidate_values'].size,21)
                self.assertEqual(data['candidate_values'].reshape(-1)[-1],1.)
                self.assertTrue(np.isin(data['x_test'][:,1],[2,3]).all())
                training_aucs=np.full(21,.5);training_aucs[5]=.7
                savemat(folder/'matlab_output.mat',dict(selected_parameter=.25,
                    train_auc=.7,training_aucs=training_aucs,test_scores=data['x_test'][:,0]))
            with patch('run_benchmark.subprocess.run',side_effect=fake_matlab):
                execute_job('FGAS','example',42,args)
            import json
            result=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
            self.assertEqual(result['parameters'],dict(sigma=.25))
            self.assertEqual(result['train_auc'],.7)
            self.assertEqual(len(candidates('FGAS')),21)


if __name__=='__main__':unittest.main()
