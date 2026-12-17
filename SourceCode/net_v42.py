"""Per-snapshot graph networks, no cross-date hidden state or node identifiers."""
import math
import torch
from torch import nn
import torch.nn.functional as F

# kind, aggregator, market head, graph permutation, depth, loss
VARIANTS = {
    "A":("none","direct",-1,1,"bce"),
    "B":("mean","direct",-1,1,"bce"),
    "C":("flat","direct",-1,1,"bce"),
    "D":("rgcn","direct",-1,1,"bce"),
    "E":("multi","direct",-1,1,"bce"),
    "F":("multi","market",-1,1,"bce"),
    "G":("multi","scale",-1,1,"bce"),
    "H":("multi","direct",0,1,"bce"),
    "E_random":("multi","direct",1,1,"bce"),
    "F_null":("multi","market",0,1,"bce"),
    "G_null":("multi","scale",0,1,"bce"),
    "F_self":("none","market",-1,1,"bce"),
    "G_self":("none","scale",-1,1,"bce"),
    "E_deep":("multi","direct",-1,2,"bce"),
    "G_pair":("multi","scale",-1,1,"pair"),
    "G_joint":("multi","scale",-1,1,"joint"),
}
EXTRA = ["G_constant","G_no_industry","G_no_holder","G_no_analyst","G_random","G_daily"]
DIM, MSG = 32,8


def pick(x,idx):
    return torch.index_select(x,0,idx.reshape(-1)).view(*idx.shape,x.shape[-1])


def combine(value,valid,coefs,flat):
    """Masked local normalization; isolated nodes receive exactly zero."""
    if flat:
        value = value.flatten(1,2).unsqueeze(1)
        valid = valid.flatten(1,2).unsqueeze(1)
        if coefs is not None:
            coefs = coefs.flatten(1,2).unsqueeze(1)
    if coefs is None:
        alpha = valid.float()/valid.sum(-1,keepdim=True).clamp_min(1)
    else:
        alpha = coefs.masked_fill(~valid,-1e4).softmax(-1)*valid
    return (alpha.unsqueeze(-1)*value).sum(-2),valid.any(-1)


class Message(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.typed = kind in ("multi","rgcn")
        self.attend = kind in ("multi","flat")
        self.value = nn.Linear(DIM,MSG,bias=False)
        self.mix = nn.Linear(MSG*(3 if self.typed else 1),DIM,bias=False)
        if self.attend:
            self.key = nn.Linear(DIM,MSG,bias=False)
            self.query = nn.Linear(DIM,MSG*(3 if self.typed else 1))
            self.beta = nn.Parameter(torch.full((3 if self.typed else 1,),.25))
        if kind=="multi":
            self.select = nn.Linear(DIM+3*MSG,4)
        self.norm = nn.LayerNorm(DIM)
        self.local = nn.Linear(DIM,DIM)

    def forward(self,h,index,valid,weight,full=None):
        v = self.value(h)
        q = self.query(h).view(len(h),-1,MSG) if self.attend else None
        k = self.key(h) if self.attend else None
        if full is not None:
            msg,seen = full(self,v,q,k)
        else:
            if self.attend:
                logits = (q.unsqueeze(2)*pick(k,index)).sum(-1)/math.sqrt(MSG)
                logits = logits+self.beta[None,:,None]*weight
            else:
                logits = None
            msg,seen = combine(pick(v,index),valid,logits,not self.typed)
        gate = None
        own = self.local(h)
        if self.kind=="multi":
            available = torch.cat([torch.ones_like(seen[:,:1]),seen],dim=1)
            logits = self.select(torch.cat([h,msg.flatten(1)],dim=-1))
            gate = logits.masked_fill(~available,-1e4).softmax(1)
            msg = msg*gate[:,1:,None]*3
            own = own*gate[:,:1]*2
        return self.norm(h+F.silu(own+self.mix(msg.flatten(1)))),gate


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name = name
        kind,self.head,self.shuffle,depth,self.loss_type = VARIANTS["G" if name in EXTRA else name]
        if name=="G_random":
            self.shuffle = 1
        # A separate daily branch prevents 328 slow columns drowning out 24 current inputs.
        self.fast = nn.Linear(24,DIM//2)
        self.slow = nn.Linear(328,DIM//2)
        self.encoder = nn.Sequential(nn.SiLU(),nn.Linear(DIM,DIM),nn.LayerNorm(DIM))
        self.readout = nn.Sequential(nn.Linear(DIM,16),nn.SiLU(),nn.Dropout(.15),nn.Linear(16,1))
        self.steps = nn.ModuleList([Message(kind) for _ in range(depth)] if kind!="none" else [])
        if kind=="none":
            self.individual = nn.Sequential(nn.Linear(DIM,DIM),nn.SiLU())
            self.norm = nn.LayerNorm(DIM)
        if self.head!="direct":
            self.score = nn.Linear(DIM,1)
            self.global_state = nn.Sequential(nn.Linear(3*DIM,DIM),nn.SiLU(),nn.Linear(DIM,DIM))
            self.feedback = nn.Linear(DIM,DIM)
            self.context = nn.Linear(DIM,DIM)
            self.level = nn.Linear(DIM,1)
            if self.head=="scale":
                self.width = nn.Linear(DIM,1)
                nn.init.constant_(self.width.bias,-2.5)

    def forward(self,x,mask,edge,weight,perm,full=None):
        b,n = mask.shape
        if self.name=="G_daily":
            x = x.clone()
            x[:,:,14:342] = 0.
        if self.name.startswith("G_no_"):
            assert full is None
            edge = edge.clone()
            edge[:,:,EXTRA.index(self.name)-1] = -1
        h = self.encoder(torch.cat([self.fast(torch.cat([x[:,:,:14],x[:,:,342:]],-1)),
                                    self.slow(x[:,:,14:342])],-1)).reshape(b*n,DIM)
        offset = torch.arange(b,device=x.device)*n
        gate = None
        if not self.steps:
            h = self.norm(h+self.individual(h))
        else:
            if self.shuffle>=0:
                order = (perm[:,self.shuffle].int()+offset[:,None]).reshape(-1)
                h = h.index_select(0,order)
            if full is None:
                valid = (edge>=0).flatten(0,1)
                index = (edge.int().clamp_min(0)+offset[:,None,None,None]).flatten(0,1)
                weight = weight.flatten(0,1).float()
            else:
                valid = index = None
            for step in self.steps:
                h,gate = step(h,index,valid,weight,full)
            if self.shuffle>=0:
                inverse = order.argsort()
                h = h.index_select(0,inverse)
                gate = gate.index_select(0,inverse)
        h = h.view(b,n,DIM)
        size = mask.sum(1,keepdim=True).clamp_min(1)
        if self.head!="direct":
            alpha = self.score(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)
            visible = h*mask.unsqueeze(-1)
            pooled = torch.cat([visible.sum(1)/size,visible.square().sum(1)/size,
                                (h*alpha.unsqueeze(-1)).sum(1)],1)
            state = self.global_state(pooled)
            h = h+self.feedback(state)[:,None,:]*torch.sigmoid(self.context(h))
        out = self.readout(h).squeeze(-1)
        if self.head=="market":
            out = out+self.level(state)
        if self.head=="scale":
            centered = (out-(out*mask).sum(1,keepdim=True)/size)*mask
            sd = ((centered**2).sum(1,keepdim=True)/size).clamp_min(1e-8).sqrt()
            width = self.width.bias if self.name=="G_constant" else self.width(state)
            out = self.level(state)+F.softplus(width)*centered/sd
        return out.masked_fill(~mask,0),gate


def loss(logits,targets,mode):
    valid = targets>=0
    y = targets.clamp_min(0).float()
    point = F.binary_cross_entropy_with_logits(logits,y,reduction="none")
    bce = (point*valid).sum()/valid.sum()
    if mode=="bce":
        return bce

    def pair(dim):
        # Adjacent rows of the shuffled day batch are distinct dates.
        index = torch.randperm(logits.shape[1],device=logits.device)
        def other(z):
            return (z.roll(1,0) if dim==0 else z).index_select(1,index)
        use = valid & other(valid) & (y!=other(y))
        gap = (2*y-1)*(logits-other(logits))
        return (F.softplus(-gap)*use).sum()/use.sum().clamp_min(1)
    across = pair(0) if len(y)>1 else bce
    if mode=="pair":
        return across
    return .5*bce+.25*across+.25*pair(1)
