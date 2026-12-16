"""XFeat 稀疏像素与描述子；对应关系仍须用两张原始深度图核对。"""
from pathlib import Path
import cv2
import numpy as np


def normalized_input(color):
    gray=color.astype(np.float32).mean(2)/255.
    image=cv2.resize(gray,(640,352),interpolation=cv2.INTER_LINEAR)
    # 作者的网络先做全图 InstanceNorm。用双精度累计，避免不同 DNN 后端的归约误差。
    mean=image.mean(dtype=np.float64);variance=image.var(dtype=np.float64)
    return np.ascontiguousarray(((image-mean)/np.sqrt(variance+1e-5)).astype(np.float32)[None,None])


def cubic_weights(delta):
    x=np.abs(delta);a=-.75
    return np.where(x<=1,(a+2)*x**3-(a+3)*x**2+1,
                    np.where(x<2,a*x**3-5*a*x**2+8*a*x-4*a,0.)).astype(np.float32)


def interpolate(grid,xy,width,height,cubic):
    channels,rows,cols=grid.shape
    u=xy[:,0]/(width-1)*cols-.5;v=xy[:,1]/(height-1)*rows-.5
    floor_x=np.floor(u).astype(int);floor_y=np.floor(v).astype(int)
    result=np.zeros((len(xy),channels),np.float32)
    offsets=(-1,0,1,2) if cubic else (0,1)
    for j in offsets:
        yi=floor_y+j
        wy=cubic_weights(v-yi) if cubic else np.maximum(1.-np.abs(v-yi),0.)
        for i in offsets:
            xi=floor_x+i
            wx=cubic_weights(u-xi) if cubic else np.maximum(1.-np.abs(u-xi),0.)
            ok=(xi>=0)&(xi<cols)&(yi>=0)&(yi<rows)
            result[ok]+=grid[:,yi[ok],xi[ok]].T*(wx[ok]*wy[ok])[:,None]
    return result


class LearnedFeatures:
    def __init__(self,path,limit):
        self.net=cv2.dnn.readNetFromONNX(str(Path(path)))
        self.limit=limit

    def detect(self,color):
        width,height=640,352
        self.net.setInput(normalized_input(color))
        desc,logits,reliability=self.net.forward(['descriptors','logits','reliability'])
        descriptors=desc[0]/np.maximum(np.linalg.norm(desc[0],axis=0),1e-12)
        shifted=logits[0]-logits[0].max(0);exp=np.exp(shifted)
        probs=(exp/exp.sum(0))[:64]
        heat=probs.transpose(1,2,0).reshape(height//8,width//8,8,8).transpose(0,2,1,3).reshape(height,width)
        maxima=cv2.dilate(heat,np.ones((5,5),np.uint8))
        y,x=np.nonzero((heat==maxima)&(heat>.05))
        xy=np.column_stack((x,y)).astype(np.float32)
        reliability=interpolate(reliability[0],xy,width,height,False)[:,0]
        score=heat[y,x]*reliability
        order=np.argsort(-score,kind='stable')[:self.limit];xy=xy[order[score[order]>0]]
        features=interpolate(descriptors,xy,width,height,True)
        features/=np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
        xy*=np.float32([color.shape[1]/width,color.shape[0]/height])
        return xy,np.ascontiguousarray(features)
