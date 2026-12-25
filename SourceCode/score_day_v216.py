"""Single-date ranking score for V205 and V216. No file or network access."""
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtr

def rank01(v):
    return (rankdata(v)-.5)/len(v)-.5

def market_stats(change,turnover):
    c,t=np.asarray(change,float),np.asarray(turnover,float)
    if c.ndim!=1 or c.shape!=t.shape or len(c)<2 or not np.isfinite(c+t).all():
        raise ValueError('aligned finite single-day arrays required')
    ranks2=(2*rankdata(c)-1).astype(np.int64)
    r=ranks2/(2*len(c))-.5;v=rank01(t)
    _,ix,n=np.unique(c,return_inverse=True,return_counts=True)
    w=1./n[ix]
    bucket=20*ranks2//(2*len(c))
    e=w-(np.bincount(bucket,weights=w)/np.maximum(1,np.bincount(bucket)))[bucket]
    s=np.sign(v);s-=s.mean()
    if not np.std(r*r) or not np.std(v):raise ValueError('degenerate daily ranks')
    return np.array([-np.corrcoef(r*r,v)[0,1],w.mean()+s@w/len(c),s@e/len(c),v@e/len(c)])

def score_day(change,turnover,raw122,history,method='smooth_X',normal=False):
    """Higher scores rank earlier. raw122 must be the uncalibrated stock score.
    history is a matrix of prior market_stats rows in X,H,A,continuous A order.
    """
    z=market_stats(change,turnover)
    y=np.asarray(raw122,float);h=np.asarray(history,float)
    if y.shape!=np.shape(change) or not np.isfinite(y).all():raise ValueError('misaligned stock scores')
    if h.ndim!=2 or h.shape[1]!=4 or len(h)<2 or not np.isfinite(h).all():raise ValueError('invalid history')
    if normal:
        if not (h.std(0,ddof=1)>0).all():raise ValueError('constant reference')
        x,a,b,c=2*ndtr((z-h.mean(0))/h.std(0,ddof=1))-1
    else:
        x,a,b,c=np.sign(z-h).sum(0)/(len(h)+1)
    add={'V205':0.,'smooth_X':(c-x)/4,'weaker_X':-x/2,'smooth':c/2}[method]
    return z[0]+(2*rank01(y)+np.tanh(2*y.mean())+(a+b)/4+add)/np.sqrt(len(y)-1)
