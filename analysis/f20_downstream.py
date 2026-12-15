"""Data and parameters as in the README. Exact population predictions on the five-site joint distributions."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import sys
import itertools
import csv
import numpy as np
sys.path.insert(0, str(Path(ROOT) / 'analysis'))
from iqp_io import load

def joint_tables(field, coupling):
    n = len(field)
    bits = np.array(list(itertools.product([0,1],repeat=5)))
    w = 1 - 2 * (bits @ bits.T % 2)
    windows = np.arange(n-4)[:,None] + np.arange(5)
    moments = np.ones((n-4,len(bits),2))
    cache = {}
    for j, mask in enumerate(bits[1:],1):
        z = 1.-2*bits[:2**(mask.sum()-1),-mask.sum():]
        for i,subset in enumerate(windows[:,mask.astype(bool)]):
            key = tuple(subset)
            if key not in cache:
                c = np.cos(np.einsum('si,ij->sj',z,coupling[subset]))
                a = np.cos(np.einsum('si,i->s',z,field[subset]))
                classic = np.mean(a*c.prod(axis=1))
                c[:,subset] = 1
                quantum = np.mean(a*c.prod(axis=1))
                cache[key]=(quantum,classic)
            moments[i,j] = cache[key]
    tables = np.einsum('ij,wjm->wim',w,moments)/32.
    assert tables.min()>0 and np.allclose(tables.sum(1),1.)
    return tables.reshape(n-4,4,2,4,2).transpose(0,1,3,2,4).reshape(n-4,16,2,2)

def read_data():
    src = Path(ROOT) / 'data/genomic'
    with (src/'real805.hapt').open() as f:
        raw = [line.split() for line in f]
    ids = np.array([r[1].rsplit('_',1)[0] for r in raw])
    data = np.array([r[2:] for r in raw],int)
    te,tr = np.split(np.random.RandomState(666).permutation(len(raw)),[1670])
    for filename,ix in [('train',tr),('test',te)]:
        assert np.array_equal(data[ix],np.loadtxt(src/(filename+'.csv'),delimiter=',',dtype=int))
    fresh = te[~np.isin(ids[te],ids[tr])]
    people,index,counts = np.unique(ids[fresh],return_inverse=True,return_counts=True)
    assert np.all(counts==2)
    return data[tr],data[fresh],index

def contexts(data):
    return (data[:,:-4]*8+data[:,1:-3]*4+data[:,3:-1]*2+data[:,4:]),data[:,2:-2]

def main():
    n=805
    theta=2*load('IqpSimulator_genomic-805')
    pair=np.zeros((n,n))
    pair[np.triu_indices(n,1)]=theta[n:]
    probs=joint_tables(theta[:n],pair+pair.T)
    train,test,donor = read_data()
    ix=np.arange(n-4)
    train_ctx, train_y = contexts(train)
    ctx, y = contexts(test)
    rates=(probs[:,:,1,:]/probs.sum(2))
    tv = .5*np.abs(probs[:,:,:,0]-probs[:,:,:,1]).sum((1,2))
    train_counts = np.zeros((n-4,16,2))
    np.add.at(train_counts,(ix,train_ctx,train_y),1)
    train_predict = (train_counts[:,:,1]+1)/(train_counts.sum(2)+2)
    baseline = (train_y.sum(0)+1)/(len(train_y)+2)
    models = {'IQP':rates[ix,ctx,0], 'meanfield':rates[ix,ctx,1],
              'train_local_Laplace':train_predict[ix,ctx], 'train_site_Laplace':np.broadcast_to(baseline,y.shape)}
    def per_person(arr):
        return np.bincount(donor,weights=arr.mean(axis=1))/2
    def report(tag,values):
        mu = values.mean()
        radius = 1.96*values.std(ddof=1)/np.sqrt(len(values))
        print(tag,mu,mu-radius,mu+radius)
    print('individuals',len(np.unique(donor)),'test rows',len(y),'windows',len(ix),'avg TV',tv.mean(),'max TV',tv.max())
    metrics = {}
    for name,p in models.items():
        acc = per_person((p>=.5)==y)
        nll = per_person(-np.log2(np.where(y,p,1-p)))
        metrics[name] = acc,nll
        report(name+' accuracy',acc)
        report(name+' NLL bits',nll)
    report('disagreement',per_person((models['IQP']>=.5)!=(models['meanfield']>=.5)))
    report('meanfield - IQP accuracy',metrics['meanfield'][0]-metrics['IQP'][0])
    report('meanfield - IQP NLL bits',metrics['meanfield'][1]-metrics['IQP'][1])
    for m in ['IQP','meanfield']:
        report(m+' accuracy gain over site',metrics[m][0]-metrics['train_site_Laplace'][0])
    pred = rates>=.5
    q=probs[:,:,:,0]
    diff=np.abs(q[:,:,1]-q[:,:,0])*(pred[:,:,0]!=pred[:,:,1])
    print('under IQP excess risk',diff.sum(1).mean(),'bound from 2TV',2*tv.mean())
    assert np.all(diff.sum(1)<=2*tv+1e-10)
    with (Path(__file__).parent/'f20_downstream.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','accuracy','NLL_bits_per_masked_site'])
        for name,(acc,nll) in metrics.items():
            writer.writerow([name,acc.mean(),nll.mean()])
if __name__=='__main__':
    main()
