"""按原始彩深内容与算法版本复用帧对核验，负匹配也保留，追加图片只算新帧对。"""
import hashlib
import json
import os
import uuid
from collections import Counter
from pathlib import Path

import numpy as np


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def valid_edge(edge):
    if not isinstance(edge,dict):return False
    try:
        matrix=np.asarray(edge['M'],dtype=float);inliers=edge['inliers']
        return (matrix.shape==(4,4) and np.isfinite(matrix).all()
            and type(inliers) is int and 35<=inliers<=100000
            and np.allclose(matrix[3],[0,0,0,1],rtol=0,atol=1e-12)
            and np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),rtol=0,atol=1e-6)
            and abs(np.linalg.det(matrix[:3,:3])-1)<1e-6)
    except (ValueError,KeyError,TypeError,OverflowError):return False


class PairCache:
    def __init__(self,folder,signature):
        self.folder=Path(folder)/signature
        self.signature=signature
        self.folder.mkdir(parents=True,exist_ok=True)
        self.count=Counter()

    def path(self,first,second):
        key=hashlib.sha256((first+'|'+second).encode()).hexdigest()
        return self.folder/(key+'.json')

    def read(self,first,second):
        try:
            value=json.loads(self.path(first,second).read_text(encoding='utf8'))
            if not isinstance(value,dict):raise ValueError('缓存格式无效')
            checksum=value.pop('checksum')
            if checksum!=hashlib.sha256(canonical(value)).hexdigest():raise ValueError('缓存校验失败')
            if value.get('schema')!=1 or value.get('algorithm')!=self.signature:raise ValueError('缓存算法不符')
            if value['first']!=first or value['second']!=second:raise ValueError('缓存来源不符')
            edge=value['edge']
            if edge is not None and not valid_edge(edge):raise ValueError('缓存约束无效')
            self.count['hits']+=1
            self.count['positive_hits' if edge is not None else 'negative_hits']+=1
            return True,edge
        except (OSError,ValueError,KeyError,TypeError):
            self.count['misses']+=1
            return False,None

    def write(self,first,second,edge):
        target=self.path(first,second)
        # 临时名不重复包含64位帧对摘要，避免真实采集目录下超过Windows路径上限。
        temporary=self.folder/(uuid.uuid4().hex+'.tmp')
        try:
            value=dict(schema=1,algorithm=self.signature,first=first,second=second,edge=edge)
            value['checksum']=hashlib.sha256(canonical(value)).hexdigest()
            temporary.write_text(json.dumps(value,allow_nan=False),encoding='utf8')
            os.replace(temporary,target)
        finally:
            if temporary.exists():temporary.unlink()
        self.count['writes']+=1
