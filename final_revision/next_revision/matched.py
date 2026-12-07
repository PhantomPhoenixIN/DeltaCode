"""Minimal matched token/role and representative-encoder experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import OUT, index_and_folds
from deltacode.extension_v1.design import matrices
from deltacode.pbs import file_digest, atomic_json
from lexical import CACHE, vectorizer
from encoder import endpoints
from prediction import join, predict_arm, scaled

def run(seed,mode="all"):
    idx, features = matrices()
    data = index_and_folds(seed, idx)
    train = data[-3]
    documents = []
    with CACHE.open() as stream:
        for i,line in enumerate(stream):
            sample,label,document,*_ = json.loads(line)
            if sample != idx['sample_id'][i] or label != idx['label_value'][i]:
                raise ValueError('Lexical membership mismatch')
            documents.append(document)
    if len(documents) != len(idx['sample_id']): raise ValueError('Truncated cache')
    vocab = vectorizer(split_tokens=True).fit(documents[i] for i in train)
    tokens = vocab.transform(documents)
    del documents
    original = scaled(features['legacy_full'],train)
    enriched = scaled(features['legacy_relational'],train)
    l5 = scaled(features['l5'],train)
    folder = OUT/'next_revision'/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    joint = data[2]*len(data[4])+data[5]
    context = np.eye(3*len(data[4]))[joint]
    for name,block in ([('tokens',None),('tokens_original',original),('tokens_original_roles',enriched)] if mode in ['all','known'] else []):
        base = tokens if block is None else join(tokens,block)
        # predict_arm appends the same prior one-hot in every known arm.
        predict_arm(folder,data,'known',name,join(context,base),prepared=True)
    # Reuse the verified edited-token original baseline; fit only the missing role enrichment.
    if mode in ['all','code']:
        predict_arm(folder,data,'code','tokens_original_roles',join(tokens,enriched),prepared=True)
    if seed == 42 and mode in ['all','encoder','encoder_l5']:
        before,after,digest,cache = endpoints('graphcodebert',idx)
        embedding = scaled(after-before,train)
        for name,blocks in [('encoder_tokens',(embedding,tokens)),
                            ('encoder_tokens_l5',(embedding,tokens,l5))]:
            if mode=='encoder_l5' and name!='encoder_tokens_l5':continue
            predict_arm(folder,data,'code',name,join(*blocks),prepared=True)
        atomic_json(folder/'encoder_input.json',{'cache':cache,'sha256':digest,'tokens':256})
    atomic_json(folder/'input_manifest.json',{'new_protocol_sha256':file_digest(Path(__file__).with_name('protocol.json')),
               'lexical_cache_sha256':file_digest(CACHE),'vocabulary_size':len(vocab.vocabulary_),
               'vocabulary_sha256':__import__('hashlib').sha256(json.dumps({k:int(v) for k,v in vocab.vocabulary_.items()},sort_keys=True).encode()).hexdigest(),
               'train':len(train),'validation':len(data[-2]),'test':len(data[-1])})

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('seed',type=int);parser.add_argument('--mode',choices=['all','known','code','encoder','encoder_l5'],default='all')
    args=parser.parse_args(); run(args.seed,args.mode)
