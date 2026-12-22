"""Pack native sparse replay samples for fixed-workload CPU/GPU inference."""
import ctypes as c
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from batched_inference import D, Z, P, Batch, Weights, array

I = c.c_int32


class Feature(c.Structure):
    _fields_ = [("column", c.c_uint16), ("value", c.c_double)]


class Requirement(c.Structure):
    _fields_ = [("offset", Z), ("source", I), ("target", I), ("count", c.c_uint16)]


class Deck(c.Structure):
    _fields_ = [("entities", D), ("relations", D), ("entity_count", Z), ("relation_count", Z)]


class Sample(c.Structure):
    _fields_ = [("weights", c.POINTER(Weights)), ("batch", c.POINTER(Batch)),
                ("semantics", D), ("semantic_count", Z), ("pooling", I), ("mean_groups", I),
                ("stack_context", I), ("decks", Deck*2),
                ("requirements", c.POINTER(Requirement)), ("requirement_count", Z),
                ("requirement_features", c.POINTER(Feature)), ("requirement_feature_count", Z),
                ("argument_ends", c.POINTER(Z)), ("argument_end_count", Z),
                ("argument_features", c.POINTER(Feature)), ("argument_feature_count", Z),
                ("logits", D), ("value", c.c_double), ("embedding", D),
                ("elapsed_ns", c.c_double*3), ("max_error", (c.c_double*3)*2),
                ("top1_equal", I*2), ("repeats", Z), ("sequence", Z)]


Visitor = c.CFUNCTYPE(I, P, c.POINTER(Sample))
SparseVisitor = c.CFUNCTYPE(I,P,c.POINTER(Sample),D,D,D)


def bind(dll):
    dll.cards_native_model_set_forward_replay.argtypes = (P, Visitor, P, Z, Z)
    dll.cards_native_model_set_forward_replay.restype = I
    dll.cards_native_model_set_sparse_forward.argtypes = (P,SparseVisitor,P,Z,Z)
    dll.cards_native_model_set_sparse_forward.restype = I
    dll.cards_native_model_set_mixed_projection.argtypes = (P, I)
    dll.cards_native_model_set_mixed_projection.restype = I


def structured(ptr, n, typ):
    if not n:
        return np.empty(0, dtype=np.dtype(typ))
    return np.ctypeslib.as_array(ptr, shape=(n,))


def csr_dense(x):
    r,k = np.nonzero(x)
    counts = np.bincount(r,minlength=len(x))
    return dict(ptr=np.r_[0,np.cumsum(counts)].astype(np.int32),
                col=k.astype(np.int32), val=x[r,k].astype(np.float32), width=x.shape[1])


def csr_sparse(ends, features, width):
    ends=np.asarray(ends,dtype=np.int32)
    return dict(ptr=np.r_[0,ends].astype(np.int32), col=features["column"].astype(np.int32),
                val=features["value"].astype(np.float32), width=width)


def append_csr(a,b):
    if a["width"]!=b["width"]:
        raise ValueError("CSR widths differ")
    return dict(ptr=np.r_[a["ptr"],b["ptr"][1:]+a["ptr"][-1]].astype(np.int32),
                col=np.concatenate((a["col"],b["col"])),val=np.concatenate((a["val"],b["val"])),
                width=a["width"])


def matrix(r):
    if not r.count:
        return np.empty((0,r.width),np.float64)
    if not r.values:
        raise ValueError("Expected dense base rows")
    return np.ctypeslib.as_array(r.values,shape=(r.count,r.width))


@dataclass
class Request:
    rows: dict
    groups: int
    pooling: int
    mean: bool
    context: tuple
    deck_group: np.ndarray
    deck_gc: np.ndarray
    deck_relation: np.ndarray
    deck_rc: int
    reference: tuple
    times: list
    errors: list
    top1: list

    @classmethod
    def read(cls,s,reference=True,deck_cache=None):
        b=s.batch.contents
        h=s.weights.contents.hidden
        if b.states.count!=1 or h!=32 or b.semantics.count:
            raise ValueError("Unsupported replay schema")
        columns={"states":(),"entities":("owner","bundle"),"relations":("owner","source","target"),
                 "arguments":("owner","source","target","bundle","parent"),
                 "actions":("owner","source","bundle")}
        rows={}
        for name,cols in columns.items():
            r=getattr(b,name)
            if name=="arguments" and s.argument_end_count:
                if s.argument_end_count!=r.count:
                    raise ValueError("Sparse argument count mismatch")
                ends=array(s.argument_ends,(r.count,),np.int32)
                features=structured(s.argument_features,s.argument_feature_count,Feature)
                csr=csr_sparse(ends,features,r.width)
            else:
                csr=csr_dense(matrix(r))
            rows[name]=dict(csr=csr,**{k:array(getattr(r,k),(r.count,),np.int32) for k in cols})
        rel=rows["relations"]
        # Only the dense public stack prefix may carry source/target context.
        context_rows,context_entities=[],[]
        if s.stack_context==2:
            x=matrix(b.relations); spell={}
            for j in np.flatnonzero(x[:,3]):
                t=int(rel["target"][j])
                if rows["entities"]["owner"][t]%b.groups in (2,7):
                    spell[int(rel["source"][j])]=t
            for j in np.flatnonzero(x[:,4]):
                t=spell.get(int(rel["source"][j]))
                if t is not None:
                    context_rows.append(j); context_entities.append(t)
        if s.requirement_count:
            rr=structured(s.requirements,s.requirement_count,Requirement)
            rf=structured(s.requirement_features,s.requirement_feature_count,Feature)
            ends=rr["offset"]+rr["count"]
            # Requirement storage is contiguous in row order, including empty rows.
            if int(ends[-1])!=len(rf) or not np.array_equal(rr["offset"],np.r_[0,ends[:-1]]):
                raise ValueError("Unexpected requirement storage")
            rel["csr"]=append_csr(rel["csr"],csr_sparse(ends,rf,b.relations.width))
            for k in ("source","target"):
                rel[k]=np.r_[rel[k],rr[k].astype(np.int32)]
            rel["owner"]=np.r_[rel["owner"],np.zeros(s.requirement_count,np.int32)]
        dg=np.zeros((b.groups,h),np.float32); gc=np.zeros(b.groups,np.float32)
        dr=np.zeros(h,np.float32); rc=0
        for i,deck in enumerate(s.decks):
            g=b.groups-2+i
            key=(c.cast(deck.entities,P).value,c.cast(deck.relations,P).value,deck.entity_count,deck.relation_count)
            sums=deck_cache.get(key) if deck_cache is not None else None
            if sums is None:
                sums=(array(deck.entities,(deck.entity_count,h),np.float64).sum(axis=0).astype(np.float32),
                      array(deck.relations,(deck.relation_count,h),np.float64).sum(axis=0).astype(np.float32))
                # Native model owns these immutable cached buffers for its lifetime.
                if deck_cache is not None: deck_cache[key]=sums
            dg[g]=sums[0]; gc[g]=deck.entity_count
            dr+=sums[1]; rc+=deck.relation_count
        reference=(array(s.logits,(b.actions.count,),np.float64),np.array([s.value]),
                   array(s.embedding,(h,),np.float64)) if reference else None
        return cls(rows,b.groups,s.pooling,bool(s.mean_groups),(context_rows,context_entities),
                   dg,gc,dr,rc,reference,list(s.elapsed_ns),[list(x) for x in s.max_error],
                   list(s.top1_equal))


class Model:
    def __init__(self,s):
        w,b=s.weights.contents,s.batch.contents
        h=self.h=w.hidden
        widths=dict(state=b.states.width+(b.groups+1)*(h+1),action=b.actions.width+3*h,
                    entity=b.entities.width+h,relation=b.relations.width+2*h,argument=b.arguments.width+3*h)
        self.layers={k:(array(getattr(w,k).weights,(width,h),np.float32),
                        array(getattr(w,k).bias,(h,),np.float32)) for k,width in widths.items()}
        self.sem=array(s.semantics,(s.semantic_count,h),np.float32)
        self.tree=array(w.argument_tree,(h,h),np.float32)
        self.policy=array(w.policy_head,(h,),np.float32)
        self.value=array(w.value_head,(h,),np.float32)
        self.bias=np.float32(w.value_bias)


class Packed:
    """One host payload and one transfer per batch, compact CSR plus references."""
    def __init__(self,requests):
        first=requests[0]
        self.n,self.g,self.mean,self.pooling=len(requests),first.groups,first.mean,first.pooling
        parts={name:[] for name in first.rows}
        eoff=aoff=poff=roff=0
        contexts,entities,depths,na=[],[],[],[]
        for i,q in enumerate(requests):
            if (q.groups,q.mean,q.pooling)!=(self.g,self.mean,self.pooling):
                raise ValueError("Mixed schema")
            contexts.extend(roff+j for j in q.context[0])
            entities.extend(eoff+j for j in q.context[1])
            args=q.rows["arguments"]
            d=np.zeros(len(args["parent"]),np.int32)
            for j,parent in enumerate(args["parent"]):
                if parent>=0:
                    if parent>=j or args["owner"][parent]!=args["owner"][j]:
                        raise ValueError("Invalid tree")
                    d[j]=d[parent]+1
            depths.append(d)
            for name,r in q.rows.items():
                dest=dict(r)
                for k,offset in (("source",eoff),("target",eoff),("parent",poff)):
                    if k in r:
                        dest[k]=np.where(r[k]>=0,r[k]+offset,-1).astype(np.int32)
                if "owner" in r:
                    dest["owner"]=r["owner"]+{"entities":i*self.g,"relations":i,
                                              "arguments":aoff,"actions":i}[name]
                parts[name].append(dest)
            eoff+=len(q.rows["entities"]["owner"]); aoff+=len(q.rows["actions"]["owner"])
            poff+=len(args["owner"]); roff+=len(q.rows["relations"]["owner"])
            na.append(len(q.rows["actions"]["owner"]))
        self.na,self.eoff,self.aoff=na,eoff,aoff
        rows={}
        for name,group in parts.items():
            matrices=[r["csr"] for r in group]
            offsets=np.cumsum([0]+[int(r["ptr"][-1]) for r in matrices[:-1]])
            csr=dict(ptr=np.r_[0,np.concatenate([r["ptr"][1:]+o for r,o in zip(matrices,offsets)])].astype(np.int32),
                     col=np.concatenate([r["col"] for r in matrices]),val=np.concatenate([r["val"] for r in matrices]),
                     width=matrices[0]["width"])
            rows[name]={k:np.concatenate([r[k] for r in group]) for k in group[0] if k!="csr"}
            rows[name].update({k:csr[k] for k in ("ptr","col","val")})
        self.shapes={name:(len(rows[name]["ptr"])-1,parts[name][0]["csr"]["width"]) for name in rows}
        gc=np.concatenate([q.deck_gc for q in requests])+np.bincount(rows["entities"]["owner"],minlength=self.n*self.g)
        rc=np.array([q.deck_rc for q in requests])+np.bincount(rows["relations"]["owner"],minlength=self.n)
        cc=np.bincount(np.asarray(entities,np.int32),minlength=eoff)
        d=np.concatenate(depths); par=rows["arguments"]["parent"]
        levels=[np.flatnonzero(d==i).astype(np.int32) for i in range(int(d.max(initial=-1))+1)]
        flat={f"{name}/{k}":v for name,r in rows.items() for k,v in r.items()}
        flat.update(dg=np.concatenate([q.deck_group for q in requests]),gc=gc.astype(np.float32),
                    dr=np.stack([q.deck_relation for q in requests]),rc=rc.astype(np.float32),
                    context_rows=np.asarray(contexts,np.int32),context_entities=np.asarray(entities,np.int32),
                    cc=cc.astype(np.float32),roots=np.flatnonzero(par<0).astype(np.int32))
        for i,ix in enumerate(levels):
            flat[f"level/{i}"]=ix
            flat[f"children/{i}"]=ix[par[ix]>=0]
        self.levels=len(levels)
        self.layout={}; chunks=[]; offset=0
        for key,a in flat.items():
            a=np.ascontiguousarray(a)
            if a.dtype not in (np.dtype("int32"),np.dtype("float32")):
                raise ValueError(f"Unexpected dtype {a.dtype}")
            self.layout[key]=(offset,a.nbytes,a.dtype,a.shape)
            chunks.append(a.view(np.uint8).reshape(-1)); offset+=a.nbytes
        self.payload=np.concatenate(chunks)

    def upload(self,xp,sparse):
        buf=xp.asarray(self.payload)
        arrays={k:buf[o:o+n].view(dtype).reshape(shape) for k,(o,n,dtype,shape) in self.layout.items()}
        rows={name:{k.split("/")[1]:v for k,v in arrays.items() if k.startswith(name+"/")}
              for name in self.shapes}
        for name,r in rows.items():
            r["x"]=sparse.csr_matrix((r.pop("val"),r.pop("col"),r.pop("ptr")),shape=self.shapes[name])
        return arrays,rows


class Forward:
    """Sparse matmuls plus cached endpoint/semantic projections; no dense graph transfer."""
    def __init__(self,model,xp):
        self.xp=xp
        if xp is np:
            import scipy.sparse as sparse
        else:
            import cupyx.scipy.sparse as sparse
        self.sparse=sparse
        self.h=h=model.h
        self.w={k:(xp.asarray(w),xp.asarray(b)) for k,(w,b) in model.layers.items()}
        self.sem=xp.asarray(model.sem)
        self.tree=xp.asarray(model.tree); self.policy=xp.asarray(model.policy); self.value=xp.asarray(model.value)
        self.bias=model.bias
        self.semantic={k:self.sem @ self.w[k][0][(-h if k=="entity" or k=="argument" else -2*h):
                                                    (None if k=="entity" or k=="argument" else -h)]
                       for k in ("entity","argument","action")}

    def evaluate(self,batch,prepared=None):
        xp,h=self.xp,self.h
        a,rows=prepared if prepared is not None else batch.upload(xp,self.sparse)
        s,e,r,p,m=(rows[k] for k in ("states","entities","relations","arguments","actions"))
        def base(k,rows):
            w,b=self.w[k]; x=rows["x"]
            if not x.shape[0]:
                return xp.empty((0,h),dtype=xp.float32)
            return x@w[:x.shape[1]]+b
        def pool(x,owner,size):
            out=xp.zeros((size,h),dtype=xp.float32)
            xp.add.at(out,owner,x)
            return out
        def ep(projected,idx):
            return projected[xp.where(idx>=0,idx,batch.eoff)]
        def endpoints(k,rows,ent):
            w,_=self.w[k]; start=rows["x"].shape[1]
            return ep(ent@w[start:start+h],rows["source"])+ep(ent@w[start+h:start+2*h],rows["target"])
        ent=xp.concatenate((xp.tanh(base("entity",e)+self.semantic["entity"][e["bundle"]]),
                            xp.zeros((1,h),dtype=xp.float32)))
        group=pool(ent[:-1],e["owner"],batch.n*batch.g)+a["dg"]
        gc=a["gc"]
        if batch.mean:
            group/=xp.maximum(gc[:,None],1)
        rel=xp.tanh(base("relation",r)+endpoints("relation",r,ent))
        rp=pool(rel,r["owner"],batch.n)+a["dr"]
        rc=a["rc"]; denom=xp.maximum(rc[:,None],1)
        if batch.pooling==1: rp/=denom
        elif batch.pooling==2: rp/=xp.sqrt(denom)
        elif batch.pooling==3: rp*=xp.log1p(rc[:,None])/denom
        # Same ordering as native: global, groups, group counts, relation, count.
        w,_=self.w["state"]; width=s["x"].shape[1]
        rest=xp.concatenate((group.reshape(batch.n,-1),xp.log1p(gc).reshape(batch.n,batch.g),
                             rp,xp.log1p(rc[:,None])),axis=1)
        state=xp.tanh(base("state",s)+rest@w[width:])
        value=xp.tanh(state@self.value+self.bias)
        if a["context_rows"].size:
            ent[:-1]+=pool(rel[a["context_rows"]],a["context_entities"],batch.eoff)/xp.maximum(a["cc"][:,None],1)
        if batch.aoff:
            arg=base("argument",p)+endpoints("argument",p,ent)+self.semantic["argument"][p["bundle"]]
            child=xp.zeros_like(arg)
            for depth in reversed(range(batch.levels)):
                ids=a[f"level/{depth}"]; children=a[f"children/{depth}"]
                arg[ids]=xp.tanh(arg[ids]+child[ids]@self.tree)
                xp.add.at(child,p["parent"][children],arg[children])
            roots=a["roots"]; ap=pool(arg[roots],p["owner"][roots],batch.aoff)
            w,_=self.w["action"]; width=m["x"].shape[1]
            action=xp.tanh(base("action",m)+ep(ent@w[width:width+h],m["source"])
                           +self.semantic["action"][m["bundle"]]+ap@w[-h:])
            logits=action@self.policy+xp.sum(action*state[m["owner"]],axis=1)/np.float32(h**.5)
        else:
            logits=xp.empty(0,dtype=xp.float32)
        # One return transfer, including synchronization; no host/device round trips within the forward.
        out=xp.concatenate((logits,value,state.reshape(-1)))
        out=np.asarray(out) if xp is np else xp.asnumpy(out)
        values=out[batch.aoff:batch.aoff+batch.n]
        states=out[batch.aoff+batch.n:].reshape(batch.n,h)
        return [(out[start:start+size],values[i:i+1],states[i])
                for i,(start,size) in enumerate(zip(np.cumsum([0]+batch.na[:-1]),batch.na))]


class LiveBackend:
    """Optional narrow hybrid lane; native board encoding stays sparse.

    This still uses a Python callback/worker, deliberately disabled until a
    fixed-input CUDA screen is promising. All borrowed C buffers are copied
    before the callback can return.
    """
    def __init__(self,dll,model,weights,xp,min_actions,max_actions,max_batch,wait_us=50):
        from queue import Queue
        from threading import Thread
        self.dll,self.model,self.weights,self.xp=dll,model,weights,xp
        self.min_actions,self.max_actions,self.max_batch=min_actions,max_actions,max_batch
        self.wait=wait_us/1e6
        self.queue=Queue(maxsize=max_batch*2)
        self.callback=SparseVisitor(self._call)
        self.thread=Thread(target=self._worker,daemon=True)
        self.errors=[]; self.batches=[]; self.request_rows=0; self.deck_cache={}

    def __enter__(self):
        if not self.dll.cards_native_model_set_sparse_forward(self.model,self.callback,None,
                self.min_actions,self.max_actions):
            raise RuntimeError("Sparse forward rejected")
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.dll.cards_native_model_set_sparse_forward(self.model,SparseVisitor(),None,0,0)
        self.queue.put(None)
        self.thread.join()

    def _call(self,_,ptr,logits,value,embedding):
        from concurrent.futures import Future
        import traceback
        try:
            q=Request.read(ptr.contents,reference=False,deck_cache=self.deck_cache)
            future=Future()
            self.queue.put((q,future))
            l,v,h=future.result()
            if l.size:
                np.ctypeslib.as_array(logits,shape=l.shape)[:]=l
            value[0]=v[0]
            np.ctypeslib.as_array(embedding,shape=h.shape)[:]=h
            self.request_rows+=len(l)
            return 1
        except Exception:
            self.errors.append(traceback.format_exc()); return 0

    def _worker(self):
        from queue import Empty
        f=None
        while True:
            first=self.queue.get()
            if first is None: return
            items=[first]
            deadline=perf_counter()+self.wait
            while len(items)<self.max_batch:
                try:
                    other=self.queue.get(timeout=max(0,deadline-perf_counter()))
                except Empty:
                    break
                if other is None:
                    raise RuntimeError("Shutdown with outstanding requests")
                items.append(other)
            start=perf_counter()
            try:
                if f is None: f=Forward(self.weights,self.xp)
                packed=Packed([q for q,_ in items])
                out=f.evaluate(packed)
                self.batches.append((len(items),perf_counter()-start,packed.payload.nbytes))
                for (_,future),v in zip(items,out): future.set_result(v)
            except Exception as exc:
                for _,future in items: future.set_exception(exc)

    def summary(self):
        n=sum(x[0] for x in self.batches)
        return dict(requests=n,actions=self.request_rows,batches=len(self.batches),
                    mean_batch=n/max(1,len(self.batches)),max_batch=max((x[0] for x in self.batches),default=0),
                    worker_seconds=sum(x[1] for x in self.batches),packed_bytes=sum(x[2] for x in self.batches))
