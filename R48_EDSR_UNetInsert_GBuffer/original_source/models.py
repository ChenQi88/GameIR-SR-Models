"""Class-bound scratch x2 architectures. See docs/ARCHITECTURE_MODEL_API.md."""
from __future__ import annotations
import ast
import copy
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from typing import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from . import models_legacy as legacy
from .models_generative import (UNetSR, ConditionalDiffusionSR, generative_contract,
                                generative_class_evidence, generative_execution_contract)

EDSR = legacy.EDSR
SwinIR = legacy.SwinIR
count_parameters = legacy.count_parameters
legacy_architecture_contract = legacy.architecture_contract
legacy_build_model = legacy.build_model

class ChannelGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width,width,1), nn.Sigmoid())
    def forward(self, x):
        return x * self.gate(x)

class GenericCNN(nn.Module):
    def __init__(self, c):
        super().__init__()
        w,k=c['width'],c['kernel_size']
        self.topology=c['topology']
        self.head=nn.Conv2d(3,w,3,padding=1)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(w*(i+1) if self.topology=='dense' else w,w,k,padding=k//2),nn.GELU(),nn.Conv2d(w,w,k,padding=k//2),ChannelGate(w) if c['channel_gate'] else nn.Identity()) for i in range(c['blocks'])])
        self.fuse=nn.Conv2d(w*(c['blocks']+1) if self.topology=='dense' else w,w,1)
        self.up=nn.Sequential(nn.Conv2d(w,12,3,padding=1),nn.PixelShuffle(2))
    def forward(self,x):
        legacy._check_rgb(x)
        h=self.head(x)
        if self.topology=='dense':
            features=[h]
            for block in self.blocks:
                features.append(block(torch.cat(features,1)))
            h=torch.cat(features,1)
        else:
            for block in self.blocks:
                h=h+block(h)
        return self.up(self.fuse(h))

class TokenBlock(nn.Module):
    def __init__(self,w,heads,ratio):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.attn=nn.MultiheadAttention(w,heads,batch_first=True)
        self.norm2=nn.LayerNorm(w)
        self.mlp=nn.Sequential(nn.Linear(w,w*ratio),nn.GELU(),nn.Linear(w*ratio,w))
    def forward(self,x):
        z=self.norm(x)
        h=x+self.attn(z,z,z,need_weights=False)[0]
        return h+self.mlp(self.norm2(h))

class GenericTransformer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.window=c['window_size']; self.topology=c['topology']
        self.head=nn.Conv2d(3,c['width'],3,padding=1)
        self.blocks=nn.ModuleList([TokenBlock(c['width'],c['heads'],c['mlp_ratio']) for _ in range(c['blocks'])])
        self.fuse=nn.Linear(c['width']*c['blocks'],c['width']) if self.topology=='parallel' else nn.Identity()
        self.up=nn.Sequential(nn.Conv2d(c['width'],12,3,padding=1),nn.PixelShuffle(2))
    def forward(self,x):
        legacy._check_rgb(x)
        h,w=x.shape[-2:]; s=self.window
        f=self.head(F.pad(x,(0,(-w)%s,0,(-h)%s)))
        ph,pw=f.shape[-2:]
        t=legacy.window_partition(f.permute(0,2,3,1),s)
        if self.topology=='parallel':
            t=self.fuse(torch.cat([b(t) for b in self.blocks],-1))
        else:
            for block in self.blocks: t=block(t)
        f=legacy.window_reverse(t,s,ph,pw).permute(0,3,1,2)
        return self.up(f)[:,:,:h*2,:w*2]

def _integer(spec,key,default):
    return legacy._positive_int(spec.get(key,default),key)

def _contract(spec):
    c=copy.deepcopy(dict(spec)); family=c.get('family'); cls=c.get('architecture_class')
    if cls not in ('cnn','transformer','unet','diffusion'): raise ValueError('explicit architecture_class must be cnn, transformer, unet or diffusion')
    if c.get('scale',2)!=2: raise ValueError('only x2 is supported')
    if family in ('unet','conditional_diffusion'):
        return generative_contract(c)
    if family in ('edsr','swinir'):
        expected='cnn' if family=='edsr' else 'transformer'
        if cls!=expected: raise ValueError('architecture_class conflicts with registered builder')
        old={k:v for k,v in c.items() if k!='architecture_class'}
        result=legacy.architecture_contract(old); result['architecture_class']=expected
        return result
    common={'family','architecture_class','scale','width','blocks','topology'}
    if family=='generic_cnn':
        allowed=common|{'kernel_size','channel_gate'}
        if cls!='cnn': raise ValueError('generic_cnn requires cnn')
        result=dict(family=family,architecture_class=cls,scale=2,width=_integer(c,'width',32),blocks=_integer(c,'blocks',4),topology=c.get('topology','residual'),kernel_size=c.get('kernel_size',3),channel_gate=c.get('channel_gate',False))
        if result['topology'] not in ('residual','dense') or result['kernel_size'] not in (3,5) or type(result['channel_gate']) is not bool: raise ValueError('invalid CNN topology/kernel/gate')
    elif family=='generic_transformer':
        allowed=common|{'heads','window_size','mlp_ratio'}
        if cls!='transformer': raise ValueError('generic_transformer requires transformer')
        result=dict(family=family,architecture_class=cls,scale=2,width=_integer(c,'width',32),blocks=_integer(c,'blocks',2),topology=c.get('topology','serial'),heads=_integer(c,'heads',4),window_size=_integer(c,'window_size',8),mlp_ratio=_integer(c,'mlp_ratio',2))
        if result['window_size']<2: raise ValueError('Transformer window_size must be at least two for token interaction')
        if result['width']%result['heads'] or result['topology'] not in ('serial','parallel'): raise ValueError('invalid transformer width/heads/topology')
    elif family=='custom':
        if cls in ('unet','diffusion'): raise ValueError('custom U-Net/diffusion requires an unsupported structural audit; use a registered generative builder')
        allowed={'family','architecture_class','scale','source_path','source_sha256','builder','config','class_review_path','class_review_sha256'}
        result=dict(c); result.setdefault('scale',2); result.setdefault('builder','build_model'); result.setdefault('config',{})
        if result['builder']!='build_model' or not isinstance(result['config'],dict): raise ValueError('custom builder must be build_model(config)')
    else: raise ValueError('unknown concrete family')
    if set(c)-allowed: raise ValueError('unsupported architecture keys: '+str(sorted(set(c)-allowed)))
    result['pretrained']=False
    return result

# Deliberately small auditable Python subset; this is not a sandbox for hostile code.
_SAFE_ATTRS=set('Module Conv2d ConvTranspose2d BatchNorm2d InstanceNorm2d GroupNorm PReLU SiLU ReLU GELU LeakyReLU Sigmoid Tanh Identity Sequential ModuleList PixelShuffle AdaptiveAvgPool2d AvgPool2d MaxPool2d Linear LayerNorm MultiheadAttention Parameter forward append cat relu gelu sigmoid tanh reshape view permute transpose flatten contiguous softmax matmul bmm mm mean sum size shape ndim unbind chunk split squeeze unsqueeze expand repeat zeros ones tensor arange sin cos sqrt pi functional nn add mul interpolate pad scaled_dot_product_attention batch_norm instance_norm group_norm silu prelu __init__'.split())
_SAFE_NAMES={'super','range','len','int','float','tuple','list','dict','enumerate','zip','min','max','abs'}

def _load_custom(c,base_dir):
    if base_dir is None: raise ValueError('custom source requires explicit base_dir')
    root=Path(base_dir).resolve(); rel=Path(c.get('source_path',''))
    if not str(c.get('source_path','')) or rel.is_absolute() or '..' in rel.parts or rel.suffix!='.py': raise ValueError('source_path must be root-relative single .py')
    path=(root/rel).resolve()
    if not path.is_relative_to(root) or not path.is_file(): raise ValueError('source escapes root or is missing')
    raw=path.read_bytes(); sha=c.get('source_sha256','')
    if len(sha)!=64 or hashlib.sha256(raw).hexdigest()!=sha: raise ValueError('custom source SHA256 mismatch/missing')
    tree=ast.parse(raw,filename=str(rel))
    assigned={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    assigned|={n.name for n in ast.walk(tree) if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    assigned|={n.arg for n in ast.walk(tree) if isinstance(n,ast.arg)}
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            if isinstance(n,ast.Import):
                if any(a.name not in ('torch','math') or a.asname for a in n.names): raise ValueError('only import torch/math is allowed')
            elif n.module!='torch' or any(a.name!='nn' or a.asname for a in n.names): raise ValueError('only from torch import nn is allowed; use torch.nn.functional for functional ops')
        if isinstance(n,(ast.With,ast.AsyncFunctionDef,ast.Await,ast.Global,ast.Nonlocal,ast.Try,ast.Delete,ast.Lambda)): raise ValueError('unsupported custom Python construct')
        if isinstance(n,ast.Attribute):
            if n.attr.startswith('_') and n.attr!='__init__': raise ValueError('private/introspection attribute prohibited')
            # User module member names are permitted only on self.
            if not (isinstance(n.value,ast.Name) and n.value.id=='self') and n.attr not in _SAFE_ATTRS: raise ValueError('unsupported custom attribute '+n.attr)
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id not in assigned|_SAFE_NAMES|{'torch','nn','math','True','False','None'}: raise ValueError('unsupported custom name '+n.id)
    def importer(name,globals=None,locals=None,fromlist=(),level=0):
        if level or name not in ('torch','math'): raise ValueError('import prohibited')
        return torch if name=='torch' else math
    safe={k:__builtins__[k] for k in _SAFE_NAMES} if isinstance(__builtins__,dict) else {k:getattr(__builtins__,k) for k in _SAFE_NAMES}
    safe.update(__import__=importer,__build_class__=__build_class__)
    namespace={'__builtins__':safe,'__name__':'audited_custom_model'}
    exec(compile(tree,str(rel),'exec'),namespace)
    if 'build_model' not in namespace: raise ValueError('missing custom build_model')
    model=namespace['build_model'](copy.deepcopy(c['config']))
    if not isinstance(model,nn.Module): raise ValueError('builder must return nn.Module')
    return model

def _audit_custom_impl(model,cls):
    # FX follows the actual tensor graph, including dead-attention rejection.
    graph=torch.fx.symbolic_trace(model)
    live=set()
    def visit(node):
        if node in live:return
        live.add(node)
        for parent in node.all_input_nodes: visit(parent)
    visit(next(n for n in graph.graph.nodes if n.op=='output'))
    attention=[]; convolutions=[]
    modules=dict(graph.named_modules())
    safe_modules=(nn.Conv2d,nn.ConvTranspose2d,nn.BatchNorm2d,nn.InstanceNorm2d,nn.GroupNorm,nn.PReLU,nn.SiLU,nn.ReLU,nn.GELU,nn.LeakyReLU,nn.Sigmoid,nn.Tanh,nn.Identity,nn.PixelShuffle,nn.AdaptiveAvgPool2d,nn.AvgPool2d,nn.MaxPool2d,nn.Linear,nn.LayerNorm,nn.MultiheadAttention)
    for node in live:
        if node.op=='call_module':
            module=modules[node.target]
            if not isinstance(module,safe_modules): raise ValueError('unknown custom module cannot be classified')
            if isinstance(module,nn.MultiheadAttention): attention.append(str(node.target))
            if isinstance(module,(nn.Conv2d,nn.ConvTranspose2d)): convolutions.append(str(node.target))
        if node.op=='call_method' and node.target in ('matmul','bmm','mm','__matmul__'): raise ValueError('unclassified custom matrix attention; use nn.MultiheadAttention')
        if node.op=='call_function' and ('matmul' in str(node.target) or 'attention' in str(node.target) or 'bmm' in str(node.target)): raise ValueError('unclassified functional attention')
    if cls=='cnn' and (attention or not convolutions): raise ValueError('CNN requires live convolution and no token attention')
    if cls=='transformer' and not attention: raise ValueError('Transformer requires live nn.MultiheadAttention')
    if cls=='transformer':
        x=torch.linspace(0,1,105).reshape(1,3,5,7)
        with torch.no_grad():
            ablation_state=copy.deepcopy(model.state_dict())
            ablation_rng=torch.get_rng_state().clone()
            reference=model(x)
            model.load_state_dict(ablation_state,strict=True)
            torch.set_rng_state(ablation_rng)
            observed=[]
            def suppress(module,args,output):
                if len(args)>=3 and args[0].ndim==3 and (args[0].shape[1] if module.batch_first else args[0].shape[0])>1:
                    observed.append(True)
                return (torch.zeros_like(output[0]),output[1])
            hooks=[m.register_forward_hook(suppress) for m in model.modules() if isinstance(m,nn.MultiheadAttention)]
            try: changed=model(x)
            finally:
                for hook in hooks:hook.remove()
            if not observed or torch.allclose(reference,changed,atol=1e-7,rtol=1e-6):raise ValueError('token attention does not measurably contribute to representative output')
    return {'method':'restricted-source-and-live-FX-graph-v1','live_attention_modules':attention,'live_convolution_modules':convolutions,'scope':'supported computation subset; not proof for arbitrary Python'}

def _construct(c,base_dir):
    f=c['family']
    if f=='edsr':return EDSR(c)
    if f=='swinir':return SwinIR(c)
    if f=='generic_cnn':return GenericCNN(c)
    if f=='generic_transformer':return GenericTransformer(c)
    if f=='unet':return UNetSR(c)
    if f=='conditional_diffusion':return ConditionalDiffusionSR(c)
    model=_load_custom(c,base_dir)
    if 'class_review_path' in c: validate_class_review(c,base_dir)
    try:
        c['class_evidence']=_audit_custom(model,c['architecture_class'])
    except (ValueError, RuntimeError, TypeError, torch.fx.proxy.TraceError) as error:
        if str(error) in ('CNN requires live convolution and no token attention','Transformer requires live nn.MultiheadAttention','token attention does not measurably contribute to representative output'): raise
        if 'class_review_path' not in c: raise ValueError('automatic class audit cannot confirm model; independent class review required: '+str(error)) from error
        review=validate_class_review(c,base_dir)
        c['class_evidence']={'method':'independent-source-class-review-v1','review':review,'automatic_audit_limitation':str(error)}
    return model

@contextmanager
def _observation(model):
    """CPU audit forwards never alter initial learned/buffer state or RNG."""
    saved=copy.deepcopy(model.state_dict())
    modes=[(module,module.training) for module in model.modules()]
    try:
        with torch.random.fork_rng(devices=[]):
            model.eval()
            yield
    finally:
        model.load_state_dict(saved,strict=True)
        for module,training in modes: module.training=training

def _audit_custom(model,cls):
    with _observation(model):
        return _audit_custom_impl(model,cls)

def _probe(model):
    with _observation(model), torch.no_grad():
        for h,w in ((5,7),(8,8)):
            out=model(torch.linspace(0,1,3*h*w).reshape(1,3,h,w))
            if not isinstance(out,torch.Tensor) or out.shape!=(1,3,h*2,w*2) or not torch.isfinite(out).all(): raise ValueError('model must produce finite x2 RGB for odd/even CPU probes')

def architecture_contract(spec:Mapping,base_dir=None)->dict:
    c=_contract(spec)
    # Contract inspection must not consume the caller's initialization RNG.
    with torch.random.fork_rng(devices=[]):
        model=_construct(c,base_dir); _probe(model)
    c['parameter_count']=count_parameters(model)
    if c['family'] in ('unet','conditional_diffusion'):
        c['class_evidence']=generative_class_evidence(c)
    c.setdefault('class_evidence',{'method':'registered-builder-v1','architecture_class':c['architecture_class'],'topology':c.get('topology',c.get('fixed_topology'))})
    return c

def build_model(spec:Mapping,base_dir=None)->nn.Module:
    if 'backbone' in spec:
        from .hybrid_models import build_hybrid
        return build_hybrid(spec)
    c=_contract(spec); model=_construct(c,base_dir)
    if c['family']=='custom': _probe(model)
    model.contract=c
    return model


def _bound_file(base_dir,relative,sha):
    root=Path(base_dir).resolve(); rel=Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not relative: raise ValueError('artifact path must be relative within base_dir')
    path=(root/rel).resolve()
    if not path.is_relative_to(root) or not path.is_file(): raise ValueError('missing/outside-root artifact')
    raw=path.read_bytes()
    if not isinstance(sha,str) or len(sha)!=64 or hashlib.sha256(raw).hexdigest()!=sha: raise ValueError('artifact SHA256 mismatch')
    return raw

def reviewed_model_spec_sha256(spec):
    """Bind complete custom factory input, excluding cyclic review/derived fields."""
    import json
    if spec.get('family')!='custom': raise ValueError('class review requires custom family')
    payload={key:copy.deepcopy(spec[key]) for key in ('family','architecture_class','source_path','source_sha256') if key in spec}
    payload.update(scale=spec.get('scale',2),builder=spec.get('builder','build_model'),config=copy.deepcopy(spec.get('config',{})))
    try:
        encoded=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    except (TypeError,ValueError) as error: raise ValueError('model config must be finite JSON data') from error
    return hashlib.sha256(encoded).hexdigest()

def validate_class_review(spec,base_dir,proposer=None):
    import json
    raw=_bound_file(base_dir,spec.get('class_review_path',''),spec.get('class_review_sha256',''))
    r=json.loads(raw)
    if r.get('model_spec_sha256')!=reviewed_model_spec_sha256(spec): raise ValueError('class review model_spec_sha256 mismatch')
    for key in ('mechanism_evidence','context_sha256','reviewer_id','proposer_id'):
        if not isinstance(r.get(key),str) or not r[key].strip(): raise ValueError('missing class review '+key)
    if r.get('source_sha256')!=spec.get('source_sha256') or r.get('architecture_class')!=spec.get('architecture_class') or r.get('decision')!='approve' or r.get('evidence_verified') is not True: raise ValueError('class review does not approve this source/class')
    if r['reviewer_id']==r['proposer_id'] or proposer is not None and r['proposer_id']!=proposer: raise ValueError('class review must be independent of current proposer')
    for prefix in ('native_artifact','raw_response'):
        _bound_file(base_dir,r.get(prefix+'_path',''),r.get(prefix+'_sha256',''))
    return r

def required_spec_paths(spec,base_dir=None):
    if spec.get('family')!='custom':return []
    paths=[spec['source_path']]
    if 'class_review_path' in spec:
        paths.append(spec['class_review_path'])
        if base_dir is not None:
            r=validate_class_review(spec,base_dir)
            paths.extend([r['native_artifact_path'],r['raw_response_path']])
    return paths
