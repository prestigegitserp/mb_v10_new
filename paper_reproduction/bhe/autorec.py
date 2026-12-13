from dataclasses import dataclass
import torch
from torch import nn
@dataclass
class AutoRecConfig:
    hidden_dim:int=500
    lambda_l2:float=1e-3
    max_epochs:int=200
    eval_every:int=5
    val_patience:int=10
    optimizer:str='rprop'
    lr:float=1e-3
class ItemAutoRec(nn.Module):
    def __init__(self,data,cfg,device):
        super().__init__();self.cfg=cfg
        self.encoder=nn.Linear(data.num_users,cfg.hidden_dim)
        self.decoder=nn.Linear(cfg.hidden_dim,data.num_users)
        self.to(device)
    def item_hidden(self,data):
        return torch.sigmoid(self.encoder(data.train_values_centered.T+data.midpoint*data.train_mask.T))
    def predict_raw_pairs(self,data,u,i):
        h=self.item_hidden(data)
        return torch.sum(h[i]*self.decoder.weight[u],dim=1)+self.decoder.bias[u]
