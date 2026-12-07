"""Optional metric axial depth, kept separate from query ground-truth poses.

Depth is sampled on RGB pixel-center coordinates. Registered depth can have a
lower resolution; raw, uncalibrated 7-Scenes depth is never assumed registered.
"""
from dataclasses import dataclass
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class DepthMap:
    metres: np.ndarray
    rgb_size: tuple
    confidence: np.ndarray | None = None
    source: str = 'registered PNG'
    K: np.ndarray | None = None
    distortion: np.ndarray | None = None

    def __post_init__(self):
        self.metres=np.asarray(self.metres,np.float32)
        if self.metres.ndim!=2 or min(self.metres.shape)<3 or self.metres.size>16_000_000:
            raise ValueError('Depth must be a single-channel image with at most 16 million pixels.')
        w,h=self.rgb_size
        if w<3 or h<3 or abs((self.metres.shape[1]/self.metres.shape[0])/(w/h)-1)>.01:
            raise ValueError('Depth and oriented RGB must have the same aspect ratio and field of view.')
        if self.confidence is not None:
            self.confidence=np.asarray(self.confidence)
            if self.confidence.shape!=self.metres.shape:raise ValueError('Depth/confidence dimensions differ.')
            if self.confidence.ndim!=2:raise ValueError('Confidence must be single-channel.')
            self.minimum_confidence=2 if self.confidence.max(initial=0)<=2 else 127
        else:self.minimum_confidence=None

    def sample(self,pixels):
        uv=np.asarray(pixels,np.float64).reshape(-1,2).copy()
        if self.distortion is not None and np.any(self.distortion):
            if self.K is None:raise ValueError('Depth distortion mapping requires camera intrinsics.')
            rays=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(self.K).T
            uv=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),self.K,self.distortion)[0].reshape(-1,2)
        h,w=self.metres.shape;rw,rh=self.rgb_size
        finite=np.isfinite(uv).all(axis=1)
        dp=(np.where(np.isfinite(uv),uv,0)+.5)*[w/rw,h/rh]-.5
        ij=np.rint(dp).astype(int)
        valid=finite&(ij[:,0]>=1)&(ij[:,0]<w-1)&(ij[:,1]>=1)&(ij[:,1]<h-1)
        x,y=np.clip(ij,[1,1],[w-2,h-2]).T
        patches=np.stack([self.metres[y+dy,x+dx] for dy in [-1,0,1] for dx in [-1,0,1]],axis=1)
        z=self.metres[y,x]
        valid&=np.isfinite(patches).all(1)&(patches.min(1)>.15)&(patches.max(1)<8.)
        valid&=np.ptp(patches,axis=1)<np.maximum(.08,.025*z)
        if self.confidence is not None:valid&=self.confidence[y,x]>=self.minimum_confidence
        return z,valid

    def info(self):
        return dict(source=self.source,depth_size=[int(self.metres.shape[1]),int(self.metres.shape[0])],
                    rgb_size=list(self.rgb_size),has_confidence=self.confidence is not None,
                    units='metres',registration='RGB pixel-center scaling; caller supplies matching field of view')


def _image(source):
    if isinstance(source,(bytes,bytearray)):source=io.BytesIO(source)
    with Image.open(source) as image:
        if image.width*image.height>16_000_000:raise ValueError('Depth/confidence image is too large.')
        if image.format!='PNG':raise ValueError('Depth/confidence must be original PNG files.')
        return np.asarray(image).copy()


def read_depth(input_file,rgb_size,scale=.001,confidence=None,**kwargs):
    if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not np.isfinite(scale) or not 0<scale<=1:
        raise ValueError('Depth scale must be positive and at most one metre per unit.')
    raw=_image(input_file)
    if raw.ndim!=2 or raw.dtype.kind not in 'ui' or raw.dtype.itemsize<2:
        raise ValueError('Depth must be an original 16-bit grayscale PNG, not an 8-bit preview or screenshot.')
    metres=raw.astype(np.float32)*scale
    metres[(raw==0)|(raw==65535)]=np.nan
    return DepthMap(metres,tuple(rgb_size),_image(confidence) if confidence is not None else None,**kwargs)


def reference_depth(capture,frame):
    """Adapter-only file/registration selection; lifting and checks are shared."""
    kind=getattr(capture,'dataset_format','')
    if kind=='polycam':
        if not getattr(frame,'depth',None):return None,'not_provided'
        depth=frame.depth;confidence=frame.confidence if getattr(frame,'confidence',None) and frame.confidence.is_file() else None
        scale=capture.depth_scale;source='Polycam sensor depth'
    elif kind=='7-scenes':
        if not getattr(capture,'meta',{}).get('depth_registered_to_rgb',False):return None,'unregistered_7scenes_depth'
        depth=frame.depth;confidence=None;scale=.001;source='Registered 7-Scenes depth'
    elif kind=='posed-images':
        spec=getattr(capture,'depth_inputs',{}).get(getattr(frame,'id',None))
        if spec is None:return None,'not_provided'
        depth,confidence,scale=spec;source='Registered reference depth'
    else:return None,'not_provided'
    if not Path(depth).is_file():return None,'not_provided'
    try:return read_depth(depth,(frame.width,frame.height),scale,confidence,source=source),None
    except (ValueError,OSError) as error:return None,str(error)


def lift_world(frame,pixels,z):
    rays=np.column_stack([pixels,np.ones(len(pixels))])@np.linalg.inv(frame.K).T
    return (rays*z[:,None])@frame.T_world_cv[:3,:3].T+frame.T_world_cv[:3,3]


def check_views(xyz,frames,observed,visible):
    errors=np.full(visible.shape,np.inf)
    for j,frame in enumerate(frames):
        pc=(xyz-frame.T_world_cv[:3,3])@frame.T_world_cv[:3,:3]
        uv=pc[:,:2]/np.maximum(pc[:,2:3],1e-8)*[frame.K[0,0],frame.K[1,1]]+[frame.K[0,2],frame.K[1,2]]
        errors[:,j]=np.linalg.norm(uv-observed[:,j],axis=1)
        errors[(pc[:,2]<=.15)|~visible[:,j],j]=np.inf
    support=(errors<=2.)&visible
    return support.sum(1),np.max(np.where(visible,errors,0),axis=1)


def fuse_reference_depth(frame,frames,xy,xyz,valid,observed,visible,depth):
    """Depth never admits a landmark without another matched training view."""
    z,usable=depth.sample(xy);sensor=lift_world(frame,xy,np.nan_to_num(z,nan=0.))
    support,error=check_views(sensor,frames,observed,visible)
    verified=usable&(support>=2)&(error<=2.)
    agreement=np.linalg.norm(sensor-xyz,axis=1)<=np.maximum(.08,.03*z)
    # Valid triangulation is the independent guard against a wrong unit or
    # RGB/depth registration. Never replace it with contradictory depth.
    fused=.75*xyz+.25*sensor
    fused_support,fused_error=check_views(fused,frames,observed,visible)
    update=verified&valid&agreement&(fused_support>=2)&(fused_error<=1.75)
    add=verified&~valid
    out=xyz.copy();out[update]=fused[update];out[add]=sensor[add]
    info=dict(sampled=int(usable.sum()),verified=int(verified.sum()),fused=int(update.sum()),added=int(add.sum()),
              rejected=int(usable.sum()-np.count_nonzero(update|add)),source=depth.source)
    return out,valid|add,update|add,info
