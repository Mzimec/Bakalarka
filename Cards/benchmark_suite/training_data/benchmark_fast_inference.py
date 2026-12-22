"""P40b: bounded matched native sparse inference + offline GPU throughput."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import traceback

import numpy as np
import benchmark_batched_inference as bench
import sparse_inference_replay as fast

p37=bench.p37


def metrics(requests):
    times=np.asarray([r.times for r in requests])
    errors=np.asarray([r.errors for r in requests])
    policies=[r for r in requests if len(r.reference[0])>1]
    result=dict(samples=len(requests),policy_samples=len(policies),value_only=sum(not len(r.reference[0]) for r in requests),
                actions=sum(len(r.reference[0]) for r in requests),
                native={})
    for i,name in enumerate(("fp64-avx2","mixed32","mixed32-tanhf")):
        result["native"][name]=dict(total_ns=float(times[:,i].sum()),median_us=float(np.median(times[:,i])/1000),
            speedup=float(times[:,0].sum()/max(1,times[:,i].sum())),
            max_abs_error=errors[:,i-1,:].max(axis=0).tolist() if i else [0,0,0],
            policy_top1_agreement=float(np.mean([r.top1[i-1] for r in policies])) if i and policies else None)
    return result


def compare(requests,results):
    if len(requests)!=len(results):
        raise ValueError("Incomplete batch")
    errors=[]; top=[]
    for req,out in zip(requests,results):
        diff=[]
        for a,b in zip(req.reference,out):
            if a.shape!=b.shape or not np.isfinite(b).all():
                raise ValueError("Invalid GPU output")
            diff.append(float(np.max(np.abs(a-b),initial=0)))
        errors.append(diff)
        if len(req.reference[0])>1:
            top.append(np.argmax(req.reference[0])==np.argmax(out[0]))
    return np.max(errors,axis=0),int(sum(top)),len(top)


def capture(args,save):
    dll=bench.bind(args.library); fast.bind(dll)
    pairings=[tuple(x.split("/")) for x in args.matchups]
    rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in pairings for color in pair}))
    model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
    if not model: raise ValueError("Could not load model")
    requests,errors=[],[]
    deck_cache={}
    weights=None; stop=False; total_calls=0
    @fast.Visitor
    def visitor(_,ptr):
        nonlocal weights,stop,total_calls
        try:
            if stop: return 0
            s=ptr.contents
            total_calls=s.sequence
            if weights is None: weights=fast.Model(s)
            requests.append(fast.Request.read(s,deck_cache=deck_cache))
            if len(requests)==1 or len(requests)%16==0 or len(requests)==args.samples:
                save("capture",**metrics(requests),capture_calls=total_calls)
                print(f"Captured {len(requests)}/{args.samples} optimized requests",flush=True)
            stop=len(requests)>=args.samples
            return 0 if stop else 1
        except Exception:
            errors.append(traceback.format_exc()); return 0
    try:
        if not dll.cards_native_model_set_mixed_projection(model,0):
            raise RuntimeError("Cannot restore FP64 reference")
        if not dll.cards_native_model_set_forward_replay(model,visitor,None,args.native_repeats,args.stride):
            raise RuntimeError("Replay requires schema-5 H32 and CARDS_INFERENCE_AVX2=ON")
        driver=SimpleNamespace(worlds=args.worlds,iterations=args.iterations,depth=args.depth,
                               settlement=args.settlement,mode=4,decision_limit=args.decision_limit)
        for i,pair in enumerate(pairings):
            if stop: break
            for j in range(args.capture_games):
                if stop: break
                try:
                    bench.game(dll,model,dict(colors=list(pair),seed=args.seed+1000*i+j,starter=j%2),
                               rosters,driver,args.turn_limit)
                except RuntimeError:
                    # Strict search rejects the deliberate stop. Never suppress a real callback error.
                    if not stop or errors:
                        raise
                if errors: raise RuntimeError(errors[0])
        if len(requests)<args.samples:
            raise RuntimeError(f"Only {len(requests)}/{args.samples} samples collected; increase capture limits")
        if errors: raise RuntimeError(errors[0])
        return requests,weights
    finally:
        dll.cards_native_model_set_forward_replay(model,fast.Visitor(),None,0,1)
        dll.cards_pooled_model_destroy(model)


def sweep(args,requests,weights,save,xp):
    f=fast.Forward(weights,xp)
    gpu=[]
    for size in args.batch_sizes:
        errors=[]; agrees=policies=0
        packing=upload_forward=resident=0.; total_bytes=0
        for start in range(0,len(requests),size):
            group=requests[start:start+size]
            t=time.perf_counter(); packed=fast.Packed(group); packing+=time.perf_counter()-t
            total_bytes+=packed.payload.nbytes
            # Warm each distinct shape; do not time first library/kernel initialization.
            prepared=packed.upload(xp,f.sparse)
            out=f.evaluate(packed,prepared)
            error,agree,policy=compare(group,out)
            errors.append(error); agrees+=agree; policies+=policy
            full=[]; cached=[]
            for _ in range(args.gpu_repeats):
                t=time.perf_counter(); out=f.evaluate(packed); full.append(time.perf_counter()-t)
                t=time.perf_counter(); f.evaluate(packed,prepared); cached.append(time.perf_counter()-t)
            upload_forward+=float(np.median(full)); resident+=float(np.median(cached))
        native_seconds=sum(r.times[0] for r in requests)/1e9
        mixed_seconds=sum(r.times[1] for r in requests)/1e9
        fastest_seconds=min(sum(r.times[i] for r in requests)/1e9 for i in range(3))
        m=dict(batch=size,samples=len(requests),packed_bytes=total_bytes,pack_seconds=packing,
               upload_and_forward_seconds=upload_forward,resident_forward_seconds=resident,
               replay_requests_per_second=len(requests)/max(1e-12,packing+upload_forward),
               speedup_vs_serial_fp64=native_seconds/max(1e-12,packing+upload_forward),
               speedup_vs_serial_mixed32=mixed_seconds/max(1e-12,packing+upload_forward),
               speedup_vs_serial_best_native=fastest_seconds/max(1e-12,packing+upload_forward),
               max_abs_error=np.max(errors,axis=0).tolist(),policy_top1_agreement=agrees/policies if policies else None)
        m["passes_numeric"]=max(m["max_abs_error"])<=args.tolerance
        gpu.append(m)
        save("device-sweep",device_replay=gpu)
        print(json.dumps(m),flush=True)
    return gpu


def live_native(args,save):
    # Small, explicitly bounded smoke: only the numerical implementation changes.
    dll=bench.bind(args.library); fast.bind(dll)
    pairings=[tuple(x.split("/")) for x in args.matchups]
    rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in pairings for color in pair}))
    model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
    if not model: raise ValueError("Could not load live model")
    driver=SimpleNamespace(worlds=args.worlds,iterations=args.iterations,depth=args.depth,
                           settlement=args.settlement,mode=4,decision_limit=args.decision_limit)
    specs=[dict(colors=list(pairings[i%len(pairings)]),seed=args.seed+100000+i,starter=i%2)
           for i in range(args.live_games)]
    lanes={}
    try:
        for mode in (0,1,2):
            if not dll.cards_native_model_set_mixed_projection(model,mode): raise RuntimeError("Mixed mode rejected")
            lane=bench.lane(dll,model,specs,rosters,driver,args.turn_limit,1)
            lane["mode"]=mode
            if mode:
                ref=lanes["0"]
                lane["wall_speedup"]=ref["seconds"]/lane["seconds"]
                lane["trajectory_throughput_ratio"]=lane["trajectories_per_second"]/max(1e-12,ref["trajectories_per_second"])
                lane["equal_action_traces"]=sum(x["action_trace"]==y["action_trace"]
                                                for x,y in zip(lane["results"],ref["results"]))
            lanes[str(mode)]=lane
            save("native-live-smoke",live_native=lanes)
            print(f"Native live mode {mode}: {lane['seconds']:.3f}s for {len(specs)} capped games",flush=True)
    finally:
        dll.cards_pooled_model_destroy(model)


def live_gpu(args,save,weights,xp,replay,native_summary):
    # The offline screen must win even against the fastest serial *validated*
    # native candidate at batch occupancy attainable with these live games.
    modes=("fp64-avx2","mixed32","mixed32-tanhf")
    native_mode=min((i for i in range(3) if native_summary["native"][modes[i]]["passes_numeric"]),
                    key=lambda i:native_summary["native"][modes[i]]["total_ns"])
    eligible=[r for r in replay if r["batch"]<=args.gpu_live_games and r["passes_numeric"]
              and r["speedup_vs_serial_best_native"]>=1.2]
    if not eligible:
        save("live-gpu-skipped",live_gpu=dict(status="skipped",reason="No numerical/throughput-qualified batch"))
        print("GPU live smoke skipped: no qualified attainable batch.",flush=True)
        return
    batch=max(eligible,key=lambda r:r["speedup_vs_serial_best_native"])["batch"]
    dll=bench.bind(args.library); fast.bind(dll)
    model=dll.cards_pooled_model_load(str(args.model.resolve()).encode())
    if not model: raise ValueError("Could not load live model")
    try:
        if not dll.cards_native_model_set_mixed_projection(model,native_mode): raise RuntimeError("CPU mode rejected")
        pairings=[tuple(x.split("/")) for x in args.matchups]
        rosters=p37.roster_ids(dll,args.rosters,sorted({color for pair in pairings for color in pair}))
        specs=[dict(colors=list(pairings[i%len(pairings)]),seed=args.seed+200000+i,starter=i%2)
               for i in range(args.gpu_live_games)]
        driver=SimpleNamespace(worlds=args.worlds,iterations=args.iterations,depth=args.depth,
                               settlement=args.settlement,mode=4,decision_limit=args.decision_limit)
        cpu=bench.lane(dll,model,specs,rosters,driver,args.turn_limit,args.gpu_live_games)
        save("live-gpu-cpu-done",live_gpu=dict(status="running",native_mode=native_mode,native=cpu))
        with fast.LiveBackend(dll,model,weights,xp,args.gpu_min_actions,args.gpu_max_actions,batch) as backend:
            try:
                gpu=bench.lane(dll,model,specs,rosters,driver,args.turn_limit,args.gpu_live_games)
            except Exception:
                print("\n".join(backend.errors),flush=True); raise
            batching=backend.summary()
        save("live-gpu-done",live_gpu=dict(status="complete" if batching["requests"] else "no-offloaded-menus",
             native_mode=native_mode,native=cpu,hybrid=gpu,batching=batching,
             selection=dict(min_actions=args.gpu_min_actions,max_actions=args.gpu_max_actions,batch=batch),
             wall_speedup=cpu["seconds"]/gpu["seconds"],
             trajectory_throughput_ratio=gpu["trajectories_per_second"]/max(1e-12,cpu["trajectories_per_second"])))
    finally:
        dll.cards_pooled_model_destroy(model)


def child(args):
    args.output.mkdir(parents=True,exist_ok=True)
    state=dict(version=1,status="running",phase="initializing",library_sha256=p37.digest(args.library),
               model_sha256=p37.digest(args.model),device=args.device,settings=dict(samples=args.samples,gpu_live_games=args.gpu_live_games,
                   gpu_menu=[args.gpu_min_actions,args.gpu_max_actions],live_games=args.live_games,
                   stride=args.stride,batches=args.batch_sizes,native_repeats=args.native_repeats,
                   device_repeats=args.gpu_repeats,search_budget=[args.worlds,args.iterations,args.depth,args.settlement],
                   matchups=args.matchups,seed=args.seed,timeout_seconds=args.timeout_seconds,tolerance=args.tolerance))
    def save(phase,**data):
        state.update(phase=phase,**data)
        p37.write_json(args.output/"summary.json",state)
    save("capture")
    try:
        requests,weights=capture(args,save)
        summary=metrics(requests)
        for v in summary["native"].values():
            v["passes_numeric"]=max(v["max_abs_error"])<=args.tolerance
        save("native-complete",**summary)
        print("Native:",json.dumps(summary),flush=True)
        if args.live_games:
            live_native(args,save)
        if args.device!="native":
            if args.device=="cuda":
                import cupy as xp
                if not xp.cuda.runtime.getDeviceCount(): raise RuntimeError("No CUDA device")
                name=xp.cuda.runtime.getDeviceProperties(0)["name"]
                save("device-init",gpu_name=name.decode() if isinstance(name,bytes) else name)
            else:
                xp=np
            replay=sweep(args,requests,weights,save,xp)
            if args.gpu_live_games:
                live_gpu(args,save,weights,xp,replay,summary)
        state["status"]="complete"
        save("complete")
    except Exception as exc:
        state["status"]="failed"
        save(state["phase"],error=str(exc),traceback=traceback.format_exc())
        raise


def supervise(args):
    args.output.mkdir(parents=True,exist_ok=True)
    summary=args.output/"summary.json"
    if summary.exists():
        raise ValueError("Output directory already contains a report; choose a fresh output")
    p37.write_json(summary,dict(version=1,status="running",phase="starting"))
    env=dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS","1"); env.setdefault("OMP_NUM_THREADS","1")
    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],env=env)
    try:
        code=proc.wait(timeout=args.timeout_seconds)
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
        if proc.poll() is None: proc.kill()
        proc.wait()
        partial=p37.read_json(summary)
        partial["status"]="timeout" if isinstance(exc,subprocess.TimeoutExpired) else "interrupted"
        p37.write_json(summary,partial)
        print(f"Stopped child; partial report saved: {summary}",flush=True)
        return
    if code:
        partial=p37.read_json(summary)
        if partial.get("status")=="running":
            partial.update(status="failed",worker_exit_code=code)
            p37.write_json(summary,partial)
        raise SystemExit(code)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","model","output"): p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rosters",type=Path)
    p.add_argument("--device",choices=("native","cuda","numpy"),default="cuda")
    p.add_argument("--matchups",nargs="+",choices=["/".join(pair) for pair in p37.PAIRINGS],
                   default=["white/blue","red/green"])
    p.add_argument("--batch-sizes",type=int,nargs="+",default=[8,32,64,128])
    for name,default in (("samples",128),("stride",2),("native-repeats",3),("gpu-repeats",3),
                         ("worlds",4),("iterations",32),("depth",12),("settlement",8),
                         ("turn-limit",12),("decision-limit",600),("capture-games",2),
                         ("seed",4200000000),("timeout-seconds",120),("live-games",0),("gpu-live-games",0),
                         ("gpu-min-actions",8),("gpu-max-actions",128)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--tolerance",type=float,default=2e-4)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if not (1<=args.samples<=2048 and 1<=args.stride<=32 and 1<=args.native_repeats<=31
            and 1<=args.gpu_repeats<=10 and all(1<=n<=256 for n in args.batch_sizes)
            and 1<=args.worlds<=min(64,args.iterations) and args.iterations<=512
            and 1<=args.depth<=64 and 0<=args.settlement<=64 and 1<=args.turn_limit<=50
            and 1<=args.decision_limit<=8000 and 1<=args.capture_games<=10 and args.timeout_seconds>=5
            and 0<=args.seed<2**32-200100 and args.tolerance>0 and 0<=args.live_games<=4
            and 0<=args.gpu_live_games<=16 and 0<=args.gpu_min_actions<=args.gpu_max_actions<=256
            and args.gpu_max_actions>=1 and (not args.gpu_live_games or args.device!="native")):
        p.error("Invalid bounded experiment settings")
    (child if args.worker else supervise)(args)


if __name__=="__main__":
    main()
