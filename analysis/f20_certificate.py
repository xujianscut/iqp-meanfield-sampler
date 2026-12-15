"""Worst-case, uniformly masked site. Uses parameters only."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from f20_downstream import joint_tables, load

def maximize_sum(scores):
    # DP state equals the trailing four bits of the current prefix.
    value = np.zeros(16)
    predecessors = []
    for lookup in scores:
        choices = (np.repeat(value,2)+lookup).reshape(2,16)
        predecessors.append(np.argmax(choices,axis=0))
        value = choices.max(axis=0)
    state = np.argmax(value)
    windows = []
    for row in reversed(predecessors):
        word = int(row[state])*16 + state
        windows.append(word)
        state = word//2
    windows = windows[::-1]
    assert all((x & 15) == y//2 for x,y in zip(windows,windows[1:]))
    assert np.isclose(scores[np.arange(len(windows)),windows].sum(),value.max(),atol=1e-13)
    return value.max()/len(scores)

def main():
    n = 805
    theta=2*load('IqpSimulator_genomic-805')
    pair=np.zeros((n,n))
    pair[np.triu_indices(n,1)]=theta[n:]
    joint=joint_tables(theta[:n],pair+pair.T)
    conditional=joint/joint.sum(axis=2,keepdims=True)
    scores=np.log2(conditional[:,:,:,0]/conditional[:,:,:,1])
    pred=conditional[:,:,1,:]>=.5
    accuracy_delta=(pred[:,:,None,1]==np.arange(2)).astype(float)-(pred[:,:,None,0]==np.arange(2)).astype(float)
    for name,array in [('NLL_C-NLL_Q bits',scores),('accuracy_C-accuracy_Q',accuracy_delta)]:
        costs=array.reshape(n-4,4,4,2).transpose(0,1,3,2).reshape(n-4,32)
        print(name,'min',-maximize_sum(-costs),'max',maximize_sum(costs),'per-site max abs (averaged)',abs(costs).max(1).mean())
    print('decision changes over all conditional tables',np.sum(pred[:,:,0]!=pred[:,:,1]),'of',pred.shape[0]*pred.shape[1])
    print('min joint probability',joint.min())
    print('maximum per-event log ratio',np.max(abs(scores)))
    print('maximum conditional gap',np.max(abs(conditional[:,:,:,0]-conditional[:,:,:,1])))
    print('within-site maximum conditional gap (average)',np.max(abs(conditional[:,:,1,0]-conditional[:,:,1,1]),axis=1).mean())

if __name__=='__main__':
    main()
