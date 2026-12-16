"""复用同一对描述子的OpenCV匹配结果，保留双向比率和深度检查。"""
import cv2
import hashlib


class CachedMatcher:
    def __init__(self,norm=cv2.NORM_HAMMING):
        self.matcher=cv2.BFMatcher(norm)
        self.query=None
        self.train=None
        self.k=None
        self.forward=None
        self.reverse=None
        self.signature=None

    def knnMatch(self,query,train,k=2):
        if not hasattr(query,'tobytes') or not hasattr(train,'tobytes'):return self.matcher.knnMatch(query,train,k=k)
        query_hash=hashlib.blake2b(query.tobytes(),digest_size=16).digest()
        train_hash=hashlib.blake2b(train.tobytes(),digest_size=16).digest()
        signature=(query.shape,train.shape,query.dtype.str,train.dtype.str,query_hash,train_hash)
        reversed_signature=(train.shape,query.shape,train.dtype.str,query.dtype.str,train_hash,query_hash)
        if self.k==k:
            if query is self.query and train is self.train and signature==self.signature:return self.forward
            if query is self.train and train is self.query and reversed_signature==self.signature:
                if self.reverse is None:self.reverse=self.matcher.knnMatch(query,train,k=k)
                return self.reverse
        result=self.matcher.knnMatch(query,train,k=k)
        self.query=query;self.train=train;self.k=k;self.forward=result;self.reverse=None;self.signature=signature
        return result
