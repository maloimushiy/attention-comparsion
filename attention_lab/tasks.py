"""Детерминированные синтетические задачи. Только answer positions supervised."""
import hashlib, io, json, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
TASKS=('mqar','kv_overwrite','state_tracking','selective_count')
UPSTREAM='30922c4100992a245a23103a790ad737ea8ede4c'

@lru_cache(maxsize=1)
def archived_mqar():
    data={}
    with zipfile.ZipFile(ROOT/'datasets/mqar-v1.zip') as z:
        manifest=json.loads(z.read('data/mqar-v1/manifest.json'))
        if manifest['generator_commit']!=UPSTREAM: raise ValueError('Wrong generator revision')
        for row in manifest['shards']:
            raw=z.read('data/mqar-v1/'+row['file'])
            if hashlib.sha256(raw).hexdigest()!=row['sha256']: raise ValueError('Invalid MQAR shard')
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                data[row['split'],row['length'],row['keys']]=tuple(a[k].astype(np.int64) for k in ('tokens','positions','targets'))
    return data


def generate(task,batch,length,difficulty,rng):
    """Возвращает tokens, positions, targets. Новый MQAR соответствует формату upstream,
    но RNG не заявлен побитово идентичным оригиналу. Другие задачи — локальные определения.
    """
    if task not in TASKS or min(batch,length,difficulty)<1: raise ValueError('Invalid task geometry')
    x=np.zeros((batch,length),np.int64); pp=[]; yy=[]
    for i in range(batch):
        if task in ('mqar','kv_overwrite'):
            n=difficulty
            if n>384 or 4*n>length or length%2: raise ValueError('Need even length >= 4*K, K<=384')
            keys=rng.choice(np.arange(1,512),n,replace=False); values=rng.choice(np.arange(512,1024),n,replace=False)
            if task=='mqar':
                x[i]=rng.integers(0,1024,length); x[i,:2*n:2]=keys; x[i,1:2*n:2]=values
                gaps=np.arange(1,(length-2*n)//2+1,dtype=float)**(-.99); gaps/=gaps.sum()
                pos=2*n+2*rng.choice(len(gaps),n,replace=False,p=gaps)
                x[i,pos]=keys; target=values; order=pos.argsort(); pos,target=pos[order],target[order]
            else:
                # 0 padding; keys 1..511, values 512..1023, query markers use odd positions after writes.
                writes=(length-n)//2
                if writes<n: raise ValueError('Not enough writes')
                order=np.r_[np.arange(n),rng.integers(0,n,writes-n)]; rng.shuffle(order)
                # гарантируем минимум одну запись каждого ключа; перезапись отличным значением
                latest={}
                for j,kid in enumerate(order):
                    k=int(keys[kid]); v=int(rng.integers(512,1024))
                    if latest.get(k)==v: v=512+(v-511)%512
                    x[i,2*j:2*j+2]=[k,v]; latest[k]=v
                pos=np.arange(2*writes,2*writes+n); x[i,pos]=keys; target=np.array([latest[int(k)] for k in keys])
        elif task=='state_tracking':
            # Композиция перестановок: исходное состояние 0..n-1 и последовательность swaps.
            n=difficulty
            if not 2<=n<=16 or length<2*n+1: raise ValueError('Need 2..16 symbols and sufficient length')
            state=rng.permutation(n); x[i,:n]=32+state
            end=length-n; steps=(end-n)//2
            for j in range(steps):
                a,b=rng.choice(n,2,replace=False); x[i,n+2*j:n+2*j+2]=[64+a,80+b]; state[a],state[b]=state[b],state[a]
            pos=np.arange(end,length); x[i,pos]=96+np.arange(n); target=32+state
        else:
            # Счётчик для каждого из n символов, маркер запроса в конце; target 256+count.
            n=difficulty
            if not 1<=n<=64 or length<=n or length-n>767: raise ValueError('Invalid selective count geometry')
            seq=rng.integers(0,n+1,length-n); x[i,:length-n]=1+seq
            pos=np.arange(length-n,length); x[i,pos]=128+np.arange(n); target=256+np.bincount(seq,minlength=n+1)[:n]
        pp.append(pos); yy.append(target)
    return x,np.stack(pp),np.stack(yy)


def get_batch(task,split,batch,length,difficulty,seed,step=0,archive=True):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,{'train':1,'val':2,'test':3,'long':4}[split]]))
    key=split,length,difficulty
    if task=='mqar' and archive and key in archived_mqar():
        a=archived_mqar()[key]
        if split=='train':
            # Один зафиксированный поток архивных данных; seed определяет перестановку.
            order=np.arange(len(a[0])) if seed==73 else np.random.default_rng(seed+difficulty).permutation(len(a[0])); idx=order[(np.arange(batch)+step*batch)%len(order)]
        else: idx=(np.arange(batch)+step*batch)%len(a[0])
        return tuple(v[idx] for v in a)
    return generate(task,batch,length,difficulty,rng)


@lru_cache(maxsize=1)
def verify_upstream():
    import subprocess
    folder=ROOT/'upstream'
    try:
        rev=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError) as e:
        raise RuntimeError('Run python setup_upstream.py first') from e
    if rev!=UPSTREAM: raise RuntimeError(f'Unexpected upstream commit: {rev}')
    for args in (['diff','--quiet'],['diff','--cached','--quiet']):
        subprocess.run(['git','-C',str(folder),*args],check=True)
    return rev


class UpstreamMQAR:
    """Оригинальные потоки генератора. Независимый объект для каждой формы и split."""
    def __init__(self):
        verify_upstream();self.streams={}
    def sample(self,split,batch,length,keys,seed):
        from upstream.tasks.kv_retrieval import KVRetrievalTask
        k=(split,length,keys,seed)
        if k not in self.streams:
            rng_seed=100000+seed+keys if split=='train' else (801301 if split=='val' else 905771)+length+keys
            task=KVRetrievalTask(max(1024,length+2),length,keys,seed=rng_seed)
            if length>=1024:
                # То же расширение длины при фиксированном алфавите, что в regimes_recall.py.
                alphabet=KVRetrievalTask(1024,512,128)
                task.n_vocab=alphabet.vocab_size;task.key_choices=alphabet.key_choices;task.value_choices=alphabet.value_choices
            task.generate_val(0);self.streams[k]=task
        items=self.streams[k].sample_train(batch);x=np.stack([a.prompt for a in items]);labels=np.stack([a.labels for a in items]);pos=np.nonzero(labels>=0)[1].reshape(batch,-1)
        return x,pos,np.take_along_axis(labels,pos,axis=1)
