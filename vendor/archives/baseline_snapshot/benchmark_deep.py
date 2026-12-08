"""Fit supplied neural architectures using normal training samples only.

No test data, test labels or test AUC enter fit_model. Fixed epochs/configurations
replace the old scripts' test-driven selection and best-run score saving.
"""
import copy
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from benchmark_data import ROOT, seed_all


def file_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_config(method,dim,device):
    if method=='MCM':
        return dict(data_dim=dim,epochs=200,learning_rate=.05,sche_gamma=.98,
            mask_num=15,**{'lambda':5},device=device,batch_size=512,en_nlayers=3,
            de_nlayers=3,hidden_dim=256,z_dim=128,mask_nlayers=3)
    if method=='DRL':
        sys.path.insert(0,str(ROOT/'DRL'))
        config=file_module('drl_fixed_config',ROOT/'DRL/configs.py').model_config_PN.copy()
        config.update(data_dim=dim,device=device,epochs=200,diversity=True,plearn=False,
            input_info=True,input_info_ratio=.1,cl=True,cl_ratio=.06,prototype_num=5)
        return {k:v for k,v in config.items() if k not in ['data_dir','dataset_name','runs']}
    if method=='Disent':
        return dict(epochs=200,learning_rate=.0001,batch_size=512,hidden_dim=512,
            n_attr=min(18,dim),overlap=min(9,min(18,dim)-1),norm='none',device=device)
    if method=='NeuTraL':
        import yaml
        path=ROOT/'NeuTraL-AD_novel/config_files/config_arrhy.yml'
        raw=yaml.safe_load(path.read_text(encoding='utf-8'))
        keys=['batch_size','learning_rate','training_epochs','latent_dim','enc_hdim',
            'enc_nlayers','num_trans','trans_nlayers','trans_hdim','trans_type','enc_bias',
            'batch_norm','loss_temp','l2']
        config={k:raw[k][0] for k in keys}
        config.update(device=device,epochs=config['training_epochs'])
        return config
    raise ValueError(method)


def build_model(method,config):
    if method=='MCM':
        sys.path.insert(0,str(ROOT/'MCM_novel'))
        from Model.Model import MCM
        from Model.Loss import LossFunction
        from Model.Score import ScoreFunction
        model=MCM(config).to(config['device'])
        loss_fn=LossFunction(config).to(config['device'])
        score_fn=ScoreFunction(config).to(config['device'])
        return model,lambda x:loss_fn(x,*_mcm_loss_inputs(model,x))[0],lambda x:score_fn(x,model(x)[0])
    if method=='DRL':
        sys.path.insert(0,str(ROOT/'DRL'))
        from PrototypeNet.Model import PN
        model=PN(config).to(config['device'])
        def loss(x):
            result=model(x).mean()
            h=model.encoder(x)
            result=result+config['input_info_ratio']*(1-F.cosine_similarity(model.decoder(h),x,dim=-1,eps=1e-8)).mean()
            weights=model.phi(x)
            n=max(1,int(len(weights)*.8))
            selected=np.random.choice(len(weights),n,replace=False)
            weights=weights[selected]
            lengths=weights.norm(dim=-1,keepdim=True)
            similarities=(weights@weights.T)/(lengths@lengths.T).clamp_min(1e-12)
            off_diag=1-torch.eye(n,device=x.device)
            return result+config['cl_ratio']*(off_diag*similarities).sum()/n/n
        def score(x):
            h=model.encoder(x); estimate=model.phi(x)@model.prototype
            return F.mse_loss(h,estimate,reduction='none').mean(dim=-1)
        return model,loss,score
    if method=='Disent':
        folder=ROOT/'Disent_AD'
        net=file_module('disent_network',folder/'network/dis_net.py')
        model=net.DisNet(dim=config['hidden_dim'],att_dim=config['n_attr']).to(config['device'])
        def patch(x):
            return x.unfold(1,config['n_attr'],config['n_attr']-config['overlap'])
        def loss(x):
            reconstruction,disentanglement=model(patch(x))
            return reconstruction+disentanglement
        return model,loss,lambda x:model(patch(x))
    folder=ROOT/'NeuTraL-AD_novel/models'
    nets=file_module('neutral_tabnets',folder/'TabNets.py')
    architecture=file_module('neutral_architecture',folder/'NeutralAD.py')
    losses=file_module('neutral_losses',folder/'Losses.py')
    model=architecture.TabNeutralAD(nets.TabNets(),config['data_dim'],config).to(config['device'])
    criterion=losses.DCL(config['loss_temp'])
    return model,lambda x:criterion(model(x)).mean(),lambda x:criterion(model(x),eval=True)


def _mcm_loss_inputs(model,x):
    predictions,_,masks=model(x)
    return predictions,masks


def fit_model(method,normal_train,seed,device='auto',epochs=None):
    seed_all(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if device=='auto':device='cuda:0' if torch.cuda.is_available() else 'cpu'
    config=fixed_config(method,normal_train.shape[1],device)
    config['data_dim']=normal_train.shape[1]
    if epochs is not None:config['epochs']=epochs
    config['random_seed']=seed
    model,loss_fn,score_fn=build_model(method,config)
    if len(normal_train)<2:raise ValueError('Neural training requires at least two normal samples')
    batch=min(config['batch_size'],len(normal_train))
    loader=DataLoader(TensorDataset(torch.tensor(normal_train,dtype=torch.float32)),
        batch_size=batch,shuffle=True,drop_last=(len(normal_train)%batch==1))
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],
        weight_decay=config.get('l2',1e-5 if method in ['MCM','DRL'] else 0))
    scheduler=(torch.optim.lr_scheduler.StepLR(optimizer,step_size=100,gamma=.5)
        if method=='NeuTraL' else torch.optim.lr_scheduler.ExponentialLR(optimizer,
        gamma=config['sche_gamma']) if method in ['MCM','DRL'] else None)
    for epoch in range(config['epochs']):
        model.train();loss_total=0
        for (features,) in loader:
            optimizer.zero_grad();loss=loss_fn(features.to(device))
            if not torch.isfinite(loss):raise FloatingPointError(f'{method}: nonfinite training loss')
            loss.backward();optimizer.step();loss_total+=float(loss.detach())
        if scheduler is not None:scheduler.step()
        if (epoch+1)%40==0:print(f'{method} epoch {epoch+1}: loss={loss_total/len(loader):.6f}',flush=True)
    # Fixed final epoch, never a model selected by test AUC.
    model.eval()
    def score(features):
        batches=DataLoader(TensorDataset(torch.tensor(features,dtype=torch.float32)),
            batch_size=batch,shuffle=False)
        output=[]
        with torch.no_grad():
            for (x,) in batches:output.append(score_fn(x.to(device)).detach().cpu().numpy().reshape(-1))
        return np.concatenate(output)
    return model,score,config
