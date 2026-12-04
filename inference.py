from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel

class MLP(nn.Module):
    def __init__(self,d,k):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,k))
    def forward(self,x): return self.net(x)

def load_bundle(folder):
    folder=Path(folder); cfg=json.loads((folder/'model.json').read_text()); weights=np.load(folder/'weights.npz',allow_pickle=False)
    torch.set_num_threads(min(4,max(1,__import__('os').cpu_count() or 1)))
    tokenizer=AutoTokenizer.from_pretrained(cfg['encoder'],revision=cfg['revision']); encoder=AutoModel.from_pretrained(cfg['encoder'],revision=cfg['revision']).eval()
    classifier=None
    if cfg['kind']=='mlp':
        classifier=MLP(len(weights['mean']),len(cfg['classes'])); classifier.load_state_dict({k[6:]:torch.from_numpy(weights[k]) for k in weights.files if k.startswith('state_')}); classifier.eval()
    return cfg,weights,tokenizer,encoder,classifier

def validate_csv(frame):
    missing={'start_s','transcript'}-set(frame.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    if frame.empty: raise ValueError('CSV is empty')
    start=pd.to_numeric(frame.start_s,errors='coerce')
    if start.isna().any() or not np.isfinite(start).all() or start.lt(0).any(): raise ValueError('start_s must contain finite nonnegative seconds')
    texts=frame.transcript.astype('string').str.strip()
    if texts.isna().any() or texts.eq('').any(): raise ValueError('transcript contains blank values')
    return start,texts

def predict(frame,bundle,progress=None,batch_size=16):
    start,texts=validate_csv(frame); cfg,w,tok,enc,clf=bundle; probs=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch_size):
            t=tok(texts.iloc[i:i+batch_size].tolist(),padding=True,truncation=True,max_length=cfg['max_length'],return_tensors='pt'); h=enc(**t).last_hidden_state.float(); mask=t['attention_mask'].unsqueeze(-1).float(); z=(h*mask).sum(1)/mask.sum(1).clamp_min(1); x=(z-torch.from_numpy(w['mean']))/torch.from_numpy(w['scale'])
            if clf is not None: p=clf(x).softmax(1).numpy()
            else:
                logits=x.numpy()@w['coef'].T+w['intercept']; logits=logits-logits.max(1,keepdims=True); pp=np.exp(logits); pp/=pp.sum(1,keepdims=True); p=np.zeros((len(x),len(cfg['classes']))); p[:,w['class_indices']]=pp
            probs.append(p)
            if progress: progress(min(1,(i+len(p))/len(texts)))
    p=np.concatenate(probs); result=frame.copy(); result['start_s']=start; result['predicted_emotion']=np.array(cfg['classes'])[p.argmax(1)]; result['confidence']=p.max(1); return result

def trends(result):
    b=(result.start_s//300).astype(int)*5; table=pd.crosstab(b,result.predicted_emotion,normalize='index'); table.index.name='minute'; return table
