"""Independent cross-check via reduced state, three-valued differences, and backward DP."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itertools import product
import numpy as np
from f20_downstream import load, joint_tables, read_data, contexts

def from_phases(fields, angles):
    n = len(fields)
    bits = np.array(list(product([0,1], repeat=5)))
    signs = 1.-2*bits
    left, right = np.triu_indices(32,1)
    half_dual = ((signs[left]-signs[right])/2).astype(int)
    orientation, inverse = np.unique(half_dual,axis=0,return_inverse=True)
    hadamard = 1-2*(bits@bits.T % 2)
    products = hadamard[:,left]*hadamard[:,right]
    result = np.empty((n-4, 32, 2))
    for i in range(n-4):
        A = np.arange(i,i+5)
        interaction = angles[np.ix_(A,A)]
        external = np.delete(angles[A], A, axis=1)
        phase = np.einsum('si,i->s',signs,fields[A])
        energy = phase + 0.5*np.einsum('si,ij,sj->s',signs,interaction,signs)
        q = np.cos(energy[left]-energy[right])
        c = np.cos(phase[left]-phase[right])
        common = np.cos(2*np.einsum('si,ij->sj',orientation,external)).prod(axis=1)
        internal = np.cos(2*np.einsum('si,ij->sj',orientation,interaction)).prod(axis=1)
        pairs = np.column_stack((q*common[inverse], c*(common*internal)[inverse]))
        result[i] = (32+2*np.einsum('ij,jm->im',products,pairs))/1024
    return result

def extrema(score):
    lo = np.zeros(16)
    hi = lo.copy()
    for cost in score[::-1]:
        lo = (cost + np.tile(lo,2)).reshape(16,2).min(axis=1)
        hi = (cost + np.tile(hi,2)).reshape(16,2).max(axis=1)
    return lo.min()/len(score),hi.max()/len(score)

def main():
    n=805
    th=load('IqpSimulator_genomic-805')
    matrix=np.zeros((n,n))
    matrix[np.triu_indices(n,1)]=th[n:]
    matrix=matrix+matrix.T
    alt=from_phases(th[:n],matrix)
    orig=joint_tables(2*th[:n],2*matrix).reshape(n-4,4,4,2,2).transpose(0,1,3,2,4).reshape(alt.shape)
    print('Maximum absolute joint difference',np.max(abs(orig-alt)))
    assert np.max(abs(orig-alt))<1e-12
    _,test,ids=read_data()
    words = np.lib.stride_tricks.sliding_window_view(test,5,axis=1) @ np.array([16,8,4,2,1])
    prob=alt/(alt+alt[:,np.arange(32)^4])
    cost=np.log2(prob[:,:,0]/prob[:,:,1])
    acc=(prob>.5).astype(float)
    print('minimum decision margin',abs(prob-.5).min())
    print('NLL range',extrema(cost))
    print('accuracy range',extrema(acc[:,:,1]-acc[:,:,0]))
    for i in range(2):
        print('accuracy, NLL',acc[np.arange(n-4),words,i].mean(),-np.log2(prob[np.arange(n-4),words,i]).mean())
    print('Number of test decisions changed',np.sum(acc[np.arange(n-4),words,0]!=acc[np.arange(n-4),words,1]))

if __name__=='__main__':
    main()
