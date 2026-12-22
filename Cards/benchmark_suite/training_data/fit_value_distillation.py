"""Fit Schema 5 value heads on paired P34 roots/leaves without changing entity or policy weights."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

from benchmark_fitting import TOOLS, positive_int, write_report
from collect_value_distillation import MODES, KINDS, shard_path


LANES = (("p34a-roots-head", False, False),
         ("p34b-roots-leaves-head", True, False),
         ("p34c-roots-leaves-state", True, True))
PARAMETERS = ("ws","bs","wv","bv")


def load_split(directory, identity, split):
    blocks={key:[] for key in ("inputs","embedding","student_value","target","kind","game","mode")}
    for spec in identity["games"]:
        if spec["split"]!=split:
            continue
        with np.load(shard_path(directory,spec),allow_pickle=False) as archive:
            meta=json.loads(str(archive["metadata"]))
            if meta["game"]!=spec or not 0<=meta["report"]["status"]<=3:
                raise ValueError("Distillation game metadata mismatch")
            n=meta["retained"]
            for key in ("inputs","embedding","student_value","target","kind"):
                arr=archive[key]
                if len(arr)!=n or not np.isfinite(arr).all():
                    raise ValueError(f"Bad shard {key}: {spec}")
                blocks[key].append(arr)
            blocks["game"].append(np.full(n,spec["id"],dtype=np.int32))
            blocks["mode"].append(np.full(n,MODES.index(spec["mode"]),dtype=np.int8))
    if not blocks["target"]:
        raise ValueError(f"Empty {split} split")
    data={key:np.concatenate(values) for key,values in blocks.items()}
    if (data["inputs"].ndim!=2 or data["embedding"].ndim!=2
            or data["embedding"].shape[1]!=identity["hidden"]
            or data["target"].ndim!=1 or data["student_value"].shape!=data["target"].shape
            or not np.isin(data["kind"],[0,1]).all() or np.max(np.abs(data["target"]))>1.000000000001):
        raise ValueError(f"Invalid {split} arrays")
    return data


def select(data, leaves):
    mask=np.ones(len(data["target"]),dtype=bool) if leaves else data["kind"]==0
    return {key:value[mask] for key,value in data.items()}


def balanced_weights(data):
    """Equal mode × request-kind mass; equal game mass within each populated cell."""
    result=np.zeros(len(data["target"]),dtype=np.float64)
    kinds=np.unique(data["kind"])
    for mode in range(len(MODES)):
        for kind in kinds:
            cell=(data["mode"]==mode)&(data["kind"]==kind)
            games=np.unique(data["game"][cell])
            if not len(games):
                raise ValueError(f"No data for {MODES[mode]}/{KINDS[kind]}")
            for game in games:
                indices=cell&(data["game"]==game)
                result[indices]=1./(len(MODES)*len(kinds)*len(games)*int(indices.sum()))
    if not np.isclose(result.sum(),1):
        raise ValueError("Invalid sample weights")
    return result


def predict(params, data, state_layer):
    hidden=np.tanh(data["inputs"]@params["ws"]+params["bs"]) if state_layer else data["embedding"]
    return np.tanh(hidden@params["wv"]+params["bv"][0])


def gradients(params, data, weight, state_layer):
    hidden=np.tanh(data["inputs"]@params["ws"]+params["bs"]) if state_layer else data["embedding"]
    values=np.tanh(hidden@params["wv"]+params["bv"][0])
    dz=2*(values-data["target"])*(1-values**2)*weight
    grads=dict(wv=hidden.T@dz,bv=np.asarray([dz.sum()]))
    if state_layer:
        dh=dz[:,None]*params["wv"][None,:]*(1-hidden**2)
        grads.update(ws=data["inputs"].T@dh,bs=dh.sum(axis=0))
    return grads


def stats(values, target, weights=None):
    if not len(target):
        return None
    if weights is None:
        weights=np.full(len(target),1./len(target))
    else:
        weights=weights/weights.sum()
    delta=values-target
    decisive=np.abs(target)>=.1
    return dict(rows=len(target),mse=float(weights@(delta**2)),mae=float(weights@np.abs(delta)),
                teacher_mean=float(weights@target),prediction_mean=float(weights@values),
                sign_agreement=float(np.mean(np.sign(values[decisive])==np.sign(target[decisive]))) if decisive.any() else None)


def evaluate(params, data, state_layer):
    prediction=predict(params,data,state_layer)
    groups={}
    for mode in range(len(MODES)):
        for kind in range(len(KINDS)):
            mask=(data["mode"]==mode)&(data["kind"]==kind)
            groups[f"{MODES[mode]}/{KINDS[kind]}"]=stats(prediction[mask],data["target"][mask])
    return dict(balanced=stats(prediction,data["target"],balanced_weights(data)),
                by_mode_kind=groups)


def refit(initial, train, validation, *, leaves, state_layer, epochs, batch_size, lr, state_lr, patience, seed):
    training,valid=select(train,leaves),select(validation,leaves)
    tw,vw=balanced_weights(training),balanced_weights(valid)
    rng=np.random.default_rng(seed)
    params={key:value.copy() for key,value in initial.items()}
    keys=("wv","bv","ws","bs") if state_layer else ("wv","bv")
    m={key:np.zeros_like(params[key]) for key in keys}
    v={key:np.zeros_like(params[key]) for key in keys}
    def loss(p):
        return float(vw@((predict(p,valid,state_layer)-valid["target"])**2))
    best={key:value.copy() for key,value in params.items()}
    best_loss, best_epoch=loss(params),0
    curve=[dict(epoch=0,validation_mse=best_loss)]
    updates=0
    n=len(training["target"])
    for epoch in range(1,epochs+1):
        order=rng.permutation(n)
        for start in range(0,n,batch_size):
            idx=order[start:start+batch_size]
            batch={key:value[idx] for key,value in training.items()}
            grads=gradients(params,batch,tw[idx]*n/len(idx),state_layer)
            norm=np.sqrt(sum(float(np.sum(g*g)) for g in grads.values()))
            if not np.isfinite(norm):
                raise ValueError("Nonfinite gradient")
            scale=min(1.,5/max(norm,1e-12))
            updates+=1
            for key in keys:
                gradient=grads[key]*scale
                m[key]=.9*m[key]+.1*gradient
                v[key]=.999*v[key]+.001*gradient**2
                rate=state_lr if key in ("ws","bs") else lr
                params[key]-=rate*(m[key]/(1-.9**updates))/(np.sqrt(v[key]/(1-.999**updates))+1e-8)
        current=loss(params)
        if not np.isfinite(current):
            raise ValueError("Nonfinite validation loss")
        curve.append(dict(epoch=epoch,validation_mse=current))
        if current<best_loss-1e-8:
            best={key:value.copy() for key,value in params.items()}
            best_loss,best_epoch=current,epoch
        if epoch-best_epoch>=patience:
            break
    return best,dict(best_epoch=best_epoch,selection_validation_mse=best_loss,curve=curve,
                     training_rows=n,selection_validation_rows=len(valid["target"]),updates=updates)


def verify_forward(initial,data):
    reconstructed=np.tanh(data["inputs"]@initial["ws"]+initial["bs"])
    e=float(np.max(np.abs(reconstructed-data["embedding"])))
    v=float(np.max(np.abs(predict(initial,data,False)-data["student_value"])))
    if max(e,v)>1e-10:
        raise ValueError(f"Stored native forward parity failed: {e}, {v}")
    return dict(state_max=e,value_max=v)


def run(args):
    sys.path.insert(0,str(TOOLS))
    import train_native as native
    if not (args.data/"completed.json").is_file():
        raise ValueError("Finish the P34 collection first")
    identity=json.loads((args.data/"collection.json").read_text(encoding="utf-8"))
    if (native.digest(args.checkpoint)!=identity["checkpoint_sha256"] or
            native.digest(args.model)!=identity["student_sha256"]):
        raise ValueError("Fit must start from the exact student used for collection")
    model=native.load_training_model(args.checkpoint)
    if native.checkpoint_schema(args.checkpoint,model)!=5:
        raise ValueError("Expected Schema 5 checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"source.pv"
        native.export_tactical(model,path,identity["feature_flags"],5)
        if native.digest(path)!=identity["student_sha256"]:
            raise ValueError("Checkpoint does not reproduce original student export")
    train,validation=(load_split(args.data,identity,split) for split in ("train","validation"))
    if set(train["game"]) & set(validation["game"]):
        raise ValueError("Game-level leakage")
    initial={key:model.weights[key].copy() for key in PARAMETERS}
    original={key:value.copy() for key,value in model.weights.items()}
    parity={name:verify_forward(initial,data) for name,data in (("train",train),("validation",validation))}
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(version=1,collection_sha256=native.digest(args.data/"collection.json"),identity=identity,
                checkpoint_sha256=identity["checkpoint_sha256"],forward_parity=parity,
                optimizer=dict(epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,state_lr=args.state_lr,
                               patience=args.patience,seed=args.seed),
                baseline=dict(train=evaluate(initial,train,False),validation=evaluate(initial,validation,False)),
                lanes={})
    for name,leaves,state_layer in LANES:
        started=perf_counter()
        params,metrics=refit(initial,train,validation,leaves=leaves,state_layer=state_layer,
                             epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,state_lr=args.state_lr,
                             patience=args.patience,seed=args.seed)
        allowed={"wv","bv","ws","bs"} if state_layer else {"wv","bv"}
        for key,value in original.items():
            model.weights[key][...]=params[key] if key in allowed else value
        changed=sorted(key for key in original if not np.array_equal(model.weights[key],original[key]))
        if not set(changed)<=allowed:
            raise RuntimeError("Unexpected weight mutation")
        path=args.output/f"{name}.pv"
        native.export_tactical(model,path,identity["feature_flags"],5)
        # Inference-only delta; no incompatible optimizer moments are saved as a training checkpoint.
        np.savez_compressed(args.output/f"{name}-parameters.npz",**{key:params[key] for key in allowed})
        report["lanes"][name]=dict(**metrics,leaves=leaves,state_layer=state_layer,changed_weights=changed,
            train=evaluate(params,train,state_layer),validation=evaluate(params,validation,state_layer),
            model=path.name,model_sha256=native.digest(path),wall_seconds=perf_counter()-started)
        print(f'{name}: epoch={metrics["best_epoch"]}, heldout MSE={report["lanes"][name]["validation"]["balanced"]["mse"]:.6f}',flush=True)
    write_report(args.output/"fit-summary.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","checkpoint","model","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name,default in (("epochs",40),("batch-size",256),("patience",6),("seed",84)):
        parser.add_argument(f"--{name}",type=positive_int,default=default)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--state-lr",type=float,default=.0002)
    args=parser.parse_args()
    if not all(np.isfinite(v) and 0<v<=.1 for v in (args.lr,args.state_lr)):
        parser.error("Learning rates must be finite and in (0,.1]")
    run(args)


if __name__=="__main__":
    main()
