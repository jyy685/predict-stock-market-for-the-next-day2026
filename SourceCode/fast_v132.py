"""Equivalent sums without a dense draw x date matrix for long periods."""
import numpy as np

def subset_auc(t,indices):
    assert np.all(np.diff(np.sort(indices,axis=1),axis=1)>0)
    a,b=indices[:,:,None],indices[:,None,:]
    def count(u):
        return u[a,b].sum(axis=(1,2))
    den=count(t.den)
    return np.column_stack([count(w)/den for w in t.wins])

