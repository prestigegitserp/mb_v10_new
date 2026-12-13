"""Self-contained smoke test without external files or credentials."""
from pathlib import Path
import sys,tempfile,copy,hashlib
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import run_fresh as rf
import lean_round2 as lean
import round2_prob as op
from dataclasses import replace

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=replace(rf.cfg_for('ml-100k'),max_epochs=3,spectral_rank=8,kernel_history_landmarks=12,
                factor_history_rank=4,factor_history_iterations=2)
    rng=np.random.default_rng(22)
    with tempfile.TemporaryDirectory() as td:
        T=Path(td);p=T/'datasets/ml-100k/u.data';p.parent.mkdir(parents=True)
        pair=rng.choice(100*90,6500,replace=False)
        uu=pair//90;ii=pair%90;y=np.clip(np.round(3+rng.normal(0,.7,len(pair))+.4*np.sin(uu)+.4*np.cos(ii)),1,5).astype(int)
        pd.DataFrame(dict(u=uu,i=ii,r=y,t=np.arange(len(pair)))).to_csv(p,sep='\t',index=False,header=False)
        original_data=rf.DATA;rf.DATA=T/'datasets'
        d,truth,_=rf.make_data('ml-100k',1,'primary');refit,truth2,_=rf.make_data('ml-100k',1,'refit')
        rf.DATA=original_data
        assert torch.equal(truth,truth2)
        assert d.study_protocol['data_signature']['calibration_fit_sha256']==refit.study_protocol['data_signature']['calibration_fit_sha256']
        assert d.study_protocol['data_signature']['calibration_hold_sha256']==refit.study_protocol['data_signature']['calibration_hold_sha256']
        roles=rf.slices(d)
        bank=rf.bank_cache(d,cfg,roles,T/'bank.pt');ridge=rf.train_ridge(bank,d,cfg)
        # Exact complete architecture, tiny smoke training budget.
        p0,r0,_=rf.neural_train(bank,d,cfg,roles,'full',11,3)
        assert torch.isfinite(p0['test']).all()
        lean.S=dict(lean.S,width=8,epoch_cap=5,patience_checks=2)
        pack=lean.lean_train(bank,d,roles,ridge,T/'lean.pt',11)
        pr,detail,_=lean.risk_and_stack(pack,bank,d,roles,ridge)
        assert detail['candidates'][detail['selected']]['admissible']
        for p1 in [p0['test'],pack['pred']['test'],pr['risk']['test']]:
            assert torch.all((p1>=1)&(p1<=5))
        p2,records=rf.shared_views(d,bank,roles,{'lean':pack['pred']},ridge,'bank_shared',all_roles=True)
        assert torch.isfinite(p2['lean']['test']).all()
        m=pack['pred']['test'].numpy().astype(float);levels=np.arange(1.,6.)
        q=op.tilt(np.zeros((len(m),5)),m,levels);assert np.max(abs(q@levels-m))<1e-6
        # Both independent reconstruction estimators use only TRAIN + selection.
        for name in ['autorec','aemc']:
            point,_=rf.baseline_train('ml-100k',d,roles,name,11,fixed_epoch=2)
            assert torch.isfinite(point['test']).all()
    print('PASS: synthetic split roles, bank, complete/lean training, risk, Shared-Full, hard mean, AutoRec and AEMC-NE.')
if __name__=='__main__':main()
