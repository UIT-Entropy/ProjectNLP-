"""Tiny synthetic forward/backward checks inside the SAME Slurm allocation."""
from pathlib import Path
from scope_ensemble.core import save


def check(run):
    import torch
    from .logic import supervised_contrastive
    x=torch.randn(4,16,device='cuda',requires_grad=True)
    labels=torch.tensor([0,0,1,1],device='cuda')
    loss=supervised_contrastive(x,labels)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    unique=torch.tensor([0,1],device='cuda')
    singleton=torch.randn(2,16,device='cuda',requires_grad=True)
    zero=supervised_contrastive(singleton,unique)
    zero.backward();assert zero.item()==0
    # Auxiliary evidence masking and pair margin gradients, no real annotations.
    logits=torch.randn(2,3,2,device='cuda',requires_grad=True)
    target=torch.tensor([[0,1,-100],[-100,-100,-100]],device='cuda')
    aux=torch.nn.functional.cross_entropy(logits.reshape(-1,2),target.reshape(-1),ignore_index=-100)
    aux.backward();assert torch.isfinite(aux) and torch.isfinite(logits.grad).all()
    pair_logits=torch.randn(2,2,device='cuda',requires_grad=True)
    z=pair_logits[:,1]-pair_logits[:,0]
    margin=torch.nn.functional.softplus(1.-(z[1]-z[0]));margin.backward()
    assert torch.isfinite(pair_logits.grad).all()
    save(Path(run)/'gpu_smoke.json',{'status':'PASS','checks':['SupCon finite gradients','no-positive anchor handling','evidence masking gradients','pair-margin gradients'],'note':'Synthetic tensor checks, not model accuracy or complete end-to-end engine validation'})
