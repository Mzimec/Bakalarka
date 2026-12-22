"""Experimental schema-5 FP32 batched forward, NumPy or CuPy.

The native engine still generates and validates all actions. Only the numerical
forward is replaced. Multiple search threads share one inference worker/model.
"""
import ctypes as c
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Queue, Empty
from threading import Thread
from time import perf_counter
import traceback
from math import prod

import numpy as np

D = c.POINTER(c.c_double)
I = c.POINTER(c.c_int64)
Z = c.c_size_t
P = c.c_void_p
NAMES = ("states", "actions", "semantics", "entities", "relations", "arguments")


class Rows(c.Structure):
    _fields_ = [("count", Z), ("width", Z), ("values", D)] + [
        (name, I) for name in ("owner", "source", "target", "bundle", "parent")]


class Layer(c.Structure):
    _fields_ = [("weights", D), ("bias", D)]


class Weights(c.Structure):
    _fields_ = [("hidden", Z)] + [(n, Layer) for n in
        ("state", "action", "semantic", "entity", "relation", "argument")] + [
        ("policy_head", D), ("value_head", D), ("value_bias", c.c_double), ("argument_tree", D)]


class Batch(c.Structure):
    _fields_ = [(name, Rows) for name in NAMES] + [("groups", Z), ("bundles", Z)]


Callback = c.CFUNCTYPE(c.c_int, P, P, c.POINTER(Weights), c.POINTER(Batch), D,
                       Z, c.c_int, c.c_int, c.c_int, D, D, D)


def bind(dll):
    dll.cards_native_model_set_external_forward.argtypes = (P, Callback, P)
    dll.cards_native_model_set_external_forward.restype = c.c_int
    dll.cards_native_model_external_reference.argtypes = (P, c.POINTER(Batch), D, D, D)
    dll.cards_native_model_external_reference.restype = c.c_int


def array(ptr, shape, dtype):
    if not prod(shape):
        return np.empty(shape, dtype=dtype)
    if not ptr:
        raise ValueError("Missing feature buffer")
    return np.ctypeslib.as_array(ptr, shape=shape).astype(dtype, copy=True)


@dataclass
class Request:
    rows: dict
    groups: int
    pooling: int
    mean: bool
    context: int

    @classmethod
    def read(cls, b, pooling, mean, context):
        if b.states.count != 1 or b.semantics.count or not b.groups:
            raise ValueError("Unsupported external batch")
        required = {"states": (), "actions": ("owner", "source", "bundle"),
                    "entities": ("owner", "bundle"), "relations": ("owner", "source", "target"),
                    "arguments": ("owner", "source", "target", "bundle", "parent")}
        out = {}
        for name, columns in required.items():
            r = getattr(b, name)
            out[name] = dict(x=array(r.values, (r.count, r.width), np.float32))
            for col in columns:
                out[name][col] = array(getattr(r, col), (r.count,), np.int64)
        return cls(out, b.groups, pooling, bool(mean), context)


class Forward:
    """Static weights and precomputed semantic table stay on the selected device."""
    def __init__(self, xp, w, b, semantic, count):
        self.xp = xp
        self.h = h = w.hidden
        widths = dict(state=b.states.width+(b.groups+1)*(h+1),
                      action=b.actions.width+3*h, entity=b.entities.width+h,
                      relation=b.relations.width+2*h, argument=b.arguments.width+3*h)
        self.layers = {name: (xp.asarray(array(getattr(w, name).weights, (width,h), np.float32)),
                              xp.asarray(array(getattr(w, name).bias, (h,), np.float32)))
                       for name, width in widths.items()}
        self.tree = xp.asarray(array(w.argument_tree,(h,h),np.float32)) if w.argument_tree else None
        self.sem = xp.asarray(array(semantic,(count,h),np.float32))
        self.policy = xp.asarray(array(w.policy_head,(h,),np.float32))
        self.value = xp.asarray(array(w.value_head,(h,),np.float32))
        self.bias = np.float32(w.value_bias)

    def evaluate(self, requests):
        xp,h = self.xp,self.h
        first = requests[0]
        g,n = first.groups,len(requests)
        parts = {name: [] for name in first.rows}
        eoff=aoff=poff=0
        # CPU metadata preparation: disjoint graph indices, forest levels,
        # and stack-source -> spell mapping. No game information is added.
        context_rows,context_entities,depths=[],[],[]
        roff=0
        na=[]
        for i,req in enumerate(requests):
            if (req.groups,req.pooling,req.mean,req.context)!=(g,first.pooling,first.mean,first.context):
                raise ValueError("Mixed model schemas")
            r=req.rows
            e,a,p,rel=(r[k] for k in ("entities","actions","arguments","relations"))
            if req.context==2:
                spell={}
                for j in np.flatnonzero(rel["x"][:,3]):
                    t=int(rel["target"][j])
                    if e["owner"][t]%g in (2,7):
                        spell[int(rel["source"][j])]=t
                for j in np.flatnonzero(rel["x"][:,4]):
                    t=spell.get(int(rel["source"][j]))
                    if t is not None:
                        context_rows.append(roff+j)
                        context_entities.append(eoff+t)
            depth=np.zeros(len(p["x"]),dtype=np.int32)
            for j,parent in enumerate(p["parent"]):
                if parent>=0:
                    if parent>=j or p["owner"][j]!=p["owner"][parent]:
                        raise ValueError("Invalid argument tree")
                    depth[j]=depth[parent]+1
            depths.append(depth)
            for name,rows in r.items():
                dest=dict(rows)
                for col in ("source","target"):
                    if col in dest:
                        v=dest[col]
                        dest[col]=np.where(v>=0,v+eoff,-1)
                if "parent" in dest:
                    v=dest["parent"]
                    dest["parent"]=np.where(v>=0,v+poff,-1)
                if "owner" in dest:
                    offset={"entities":i*g,"arguments":aoff,"relations":i,"actions":i}[name]
                    dest["owner"]=dest["owner"]+offset
                parts[name].append(dest)
            eoff+=len(e["x"]); aoff+=len(a["x"]); poff+=len(p["x"]); roff+=len(rel["x"])
            na.append(len(a["x"]))
        rows={name:{k:xp.asarray(np.concatenate([v[k] for v in group],axis=0))
                    for k in group[0]} for name,group in parts.items()}
        s,a,e,r,p=(rows[k] for k in ("states","actions","entities","relations","arguments"))
        def linear(name,*x):
            w,b=self.layers[name]
            return xp.concatenate(x,axis=1)@w+b
        def pool(x,owner,size):
            out=xp.zeros((size,h),dtype=xp.float32)
            xp.add.at(out,owner,x)
            return out
        def counts(owner,size):
            return xp.bincount(owner,minlength=size).astype(xp.float32)
        def endpoint(idx,entities):
            return entities[xp.where(idx>=0,idx,eoff)]
        entities=xp.concatenate((xp.tanh(linear("entity",e["x"],self.sem[e["bundle"]])),
                                 xp.zeros((1,h),dtype=xp.float32)))
        group=pool(entities[:-1],e["owner"],n*g)
        gc=counts(e["owner"],n*g)
        if first.mean:
            group/=xp.maximum(gc[:,None],1)
        rel=xp.tanh(linear("relation",r["x"],endpoint(r["source"],entities),endpoint(r["target"],entities)))
        rp=pool(rel,r["owner"],n)
        rc=counts(r["owner"],n)
        denom=xp.maximum(rc[:,None],1)
        if first.pooling==1:
            rp/=denom
        elif first.pooling==2:
            rp/=xp.sqrt(denom)
        elif first.pooling==3:
            rp*=xp.log1p(rc[:,None])/denom
        state=xp.tanh(linear("state",s["x"],group.reshape(n,g*h),
                              xp.log1p(gc).reshape(n,g),rp,xp.log1p(rc[:,None])))
        value=xp.tanh(state@self.value+self.bias)
        if context_rows:
            indices=xp.asarray(context_entities,dtype=xp.int64)
            entities[:-1]+=pool(rel[xp.asarray(context_rows,dtype=xp.int64)],indices,eoff)/xp.maximum(
                counts(indices,eoff)[:,None],1)
        if aoff:
            arg=linear("argument",p["x"],endpoint(p["source"],entities),
                       endpoint(p["target"],entities),self.sem[p["bundle"]])
            if self.tree is not None:
                child=xp.zeros_like(arg)
                parent=p["parent"]
                parent_cpu=np.concatenate([q["parent"] for q in parts["arguments"]])
                depth=np.concatenate(depths)
                for d in range(int(depth.max(initial=-1)), -1, -1):
                    ix=np.flatnonzero(depth==d)
                    ids=xp.asarray(ix)
                    arg[ids]=xp.tanh(arg[ids]+child[ids]@self.tree)
                    children=xp.asarray(ix[parent_cpu[ix]>=0])
                    xp.add.at(child,parent[children],arg[children])
                roots=xp.asarray(np.flatnonzero(parent_cpu<0))
                ap=pool(arg[roots],p["owner"][roots],aoff)
            else:
                ap=pool(xp.tanh(arg),p["owner"],aoff)
            action=xp.tanh(linear("action",a["x"],endpoint(a["source"],entities),self.sem[a["bundle"]],ap))
            logits=action@self.policy+xp.sum(action*state[a["owner"]],axis=1)/np.float32(h**.5)
        else:
            logits=xp.empty(0,dtype=xp.float32)
        to_cpu=np.asarray if xp is np else xp.asnumpy
        l,v,hs=map(to_cpu,(logits,value,state))  # includes device synchronization
        return [(l[start:start+size],v[i:i+1],hs[i]) for i,(start,size) in
                enumerate(zip(np.cumsum([0]+na[:-1]),na))]


class Backend:
    """One bounded queue across native search threads. Errors fail closed."""
    def __init__(self,dll,model,xp,max_batch=32,wait_us=100,verify=0):
        self.dll,self.model,self.xp=dll,model,xp
        self.max_batch,self.wait=max_batch,wait_us/1e6
        self.verify=verify
        self.errors=[]
        self.batches=[]
        self.parity=[]
        self.queue=Queue(maxsize=max_batch*4)
        self.forward=None
        self.callback=Callback(self._call)
        self.thread=Thread(target=self._worker,daemon=True)
        self.thread.start()

    def __enter__(self):
        if not self.dll.cards_native_model_set_external_forward(self.model,self.callback,None):
            self.queue.put(None); self.thread.join()
            raise ValueError("External forward requires native schema 5")
        return self

    def __exit__(self,*exc):
        self.dll.cards_native_model_set_external_forward(self.model,Callback(),None)
        self.queue.put(None)
        self.thread.join()

    def _call(self,_,model,w,b,sem,count,pooling,mean,context,l,v,hs):
        try:
            request=Request.read(b.contents,pooling,mean,context)
            future=Future()
            self.queue.put((request,future,w,b,sem,count))
            logits,value,embedding=future.result()
            if self.verify:
                # Validation only, never enabled in the timed benchmark.
                ref_l=np.empty(len(logits),np.float64)
                ref_v=np.empty(1,np.float64)
                ref_h=np.empty(len(embedding),np.float64)
                if not self.dll.cards_native_model_external_reference(model,b,
                        ref_l.ctypes.data_as(D),ref_v.ctypes.data_as(D),ref_h.ctypes.data_as(D)):
                    raise ValueError("Native reference rejected")
                errors=[float(np.max(np.abs(x-y),initial=0)) for x,y in
                        zip((logits,value,embedding),(ref_l,ref_v,ref_h))]
                agreement=not len(logits) or int(np.argmax(logits))==int(np.argmax(ref_l))
                self.parity.append((errors,bool(agreement),len(logits)))
                if max(errors)>self.verify:
                    raise ValueError(f"FP32 divergence: {errors}")
            if len(logits):
                np.ctypeslib.as_array(l,shape=(len(logits),))[:]=logits
            v[0]=value[0]
            np.ctypeslib.as_array(hs,shape=(len(embedding),))[:]=embedding
            return 1
        except Exception:
            self.errors.append(traceback.format_exc())
            return 0

    def _worker(self):
        while True:
            first=self.queue.get()
            if first is None:
                return
            items=[first]
            deadline=perf_counter()+self.wait
            while len(items)<self.max_batch:
                try:
                    more=self.queue.get(timeout=max(0,deadline-perf_counter()))
                except Empty:
                    break
                if more is None:
                    # Caller joins all match threads before shutting down.
                    raise RuntimeError("Shutdown with outstanding requests")
                items.append(more)
            start=perf_counter()
            try:
                if self.forward is None:
                    _,_,w,b,sem,count=first
                    self.forward=Forward(self.xp,w.contents,b.contents,sem,count)
                results=self.forward.evaluate([x[0] for x in items])
                self.batches.append((len(items),perf_counter()-start))
                for item,result in zip(items,results):
                    item[1].set_result(result)
            except Exception as exc:
                for item in items:
                    item[1].set_exception(exc)

    def summary(self):
        batches=self.batches
        p=self.parity
        n=sum(x[0] for x in batches)
        return dict(requests=n,batches=len(batches),mean_batch=n/max(1,len(batches)),
                    max_batch=max((x[0] for x in batches),default=0),
                    worker_seconds=sum(x[1] for x in batches),
                    validation_requests=len(p),
                    max_abs_error=np.max([x[0] for x in p],axis=0).tolist() if p else None,
                    policy_top1_agreement=(sum(x[1] for x in p if x[2]>1)/
                        sum(x[2]>1 for x in p)) if any(x[2]>1 for x in p) else None)
