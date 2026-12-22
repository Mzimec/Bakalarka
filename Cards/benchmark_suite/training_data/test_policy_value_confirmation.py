"""P35 analysis, matched schedule, and binary-export contracts."""
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from arena_policy_value_confirmation import (PAIRINGS, make_specs, make_lanes,
    audit_export, summarize, matched_delta, atomic_json, write_summary, game_path,
    verify_identity, digest, MODELS)


def fake_game(spec, outcome, lane="value-a", prior=0, trace_hash="test"):
    return dict(spec=spec,lane=lane,outcome=outcome,error=None,failure=None,
        trace=dict(sha256=trace_hash,decisions=2,neural_work=[
            dict(neural_values=4,neural_priors=prior,heuristic_values=0,heuristic_priors=0)]*2),
        report=dict(status=0,turn=3,lost_players=1,decisions=[1,1],
                    searches=[1,1],trajectories=[128,128],advances=[1200,1200]),
        wall_seconds=.1,cpu_seconds=.1)


class ConfirmationTest(unittest.TestCase):
    def test_schedule(self):
        lanes=make_lanes(10,4,2)
        self.assertEqual(len(lanes),16)
        self.assertEqual(sum(l["repeats"]*20 for l in lanes),1520)
        long=make_specs(PAIRINGS,4200001400,10)
        short=make_specs(PAIRINGS,4200001400,2)
        context=lambda g:(tuple(g["colors"]),g["seed"],g["starter"],g["candidate_seat"])
        self.assertEqual(len({context(s) for s in long}),200)
        self.assertLess({context(s) for s in short},{context(s) for s in long})
        self.assertEqual({s["starter"] for s in short},{0,1})
        with self.assertRaises(ValueError):
            make_specs(PAIRINGS,2**32-1,2)

    def test_binary_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            original,candidate,params=map(lambda n:directory/n,("base.pv","fit.pv","params.npz"))
            h=4
            width=72+12*(h+1)+h+1
            base_state=np.zeros((width*h+h,),dtype="<f8").tobytes()
            middle=np.zeros(170,dtype="<f8").tobytes()
            tree=np.zeros(h*h,dtype="<f8").tobytes()
            header=struct.pack("<8sIIIII",b"CARDPV10",h,113,5,1,1)
            raw=header+base_state+middle+bytes(8*(h+1))+tree
            original.write_bytes(raw)
            wv=np.arange(h,dtype=float)+.5
            bv=np.array([.5])
            value=wv.astype("<f8").tobytes()+bv.astype("<f8").tobytes()
            np.savez(params,wv=wv,bv=bv)
            fitted=header+base_state+middle+value+tree
            candidate.write_bytes(fitted)
            self.assertTrue(audit_export(original,candidate,params,False)["non_refit_bytes_equal"])
            for index in (20,28,28+len(base_state),len(raw)-1):
                mutated=bytearray(fitted)
                mutated[index]^=1
                candidate.write_bytes(mutated)
                with self.assertRaises(ValueError):
                    audit_export(original,candidate,params,False)
            ws=np.ones((width,h))
            bs=np.ones(h)
            np.savez(params,wv=wv,bv=bv,ws=ws,bs=bs)
            candidate.write_bytes(header+ws.astype("<f8").tobytes()+bs.astype("<f8").tobytes()+middle+value+tree)
            self.assertTrue(audit_export(original,candidate,params,True)["non_refit_bytes_equal"])
            with self.assertRaises(ValueError):
                audit_export(original,candidate,params,False)

    def test_identity_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            model,teacher,library=(directory/n for n in ("original.pv","teacher.pv","native.dll"))
            h=4
            width=72+12*(h+1)+h+1
            header=struct.pack("<8sIIIII",b"CARDPV10",h,113,5,1,1)
            raw=header+bytes(8*(width*h+h+200+h+1+h*h))
            model.write_bytes(raw)
            teacher.write_bytes(raw)
            library.write_bytes(b"synthetic identity")
            fit=dict(identity=dict(student_sha256=digest(model),teacher_sha256=digest(teacher),
                library_sha256=digest(library),collection_seeds=dict(train=[1],validation=[2],arena=[3]),
                budget=[4,128,12,8],limits=[50,8000],candidate_settings=[0,0,1],open_lists=False),
                baseline=dict(validation=dict(balanced=dict(mse=.5))),lanes={})
            for key in ("a","b","c"):
                name=MODELS[key]
                candidate=directory/f"{name}.pv"
                params=dict(wv=np.ones(h),bv=np.ones(1))
                fitted=bytearray(raw)
                fitted[-8*(h*h+h+1):-8*h*h]=np.ones(h+1,dtype="<f8").tobytes()
                if key=="c":
                    params.update(ws=np.ones((width,h)),bs=np.ones(h))
                    fitted[28:28+8*(width*h+h)]=np.ones(width*h+h,dtype="<f8").tobytes()
                candidate.write_bytes(fitted)
                np.savez(directory/f"{name}-parameters.npz",**params)
                fit["lanes"][name]=dict(model=candidate.name,model_sha256=digest(candidate),
                    changed_weights=list(params),validation=dict(balanced=dict(mse=.2)))
            atomic_json(directory/"fit-summary.json",fit)
            args=SimpleNamespace(fit=directory,model=model,teacher=teacher,library=library,
                value_pairs=1,policy_pairs=1,strict_pairs=1,seed=4200001400)
            identity,paths=verify_identity(args)
            self.assertEqual(set(paths),{"original","teacher","a","b","c"})
            self.assertEqual(len(identity["weight_audits"]),3)
            args.seed=1
            with self.assertRaisesRegex(ValueError,"seed overlaps"):
                verify_identity(args)
            args.seed=4200001400
            library.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"exact P34 DLL"):
                verify_identity(args)

    def test_scores_and_censoring(self):
        lane=next(l for l in make_lanes(2,2,2) if l["name"]=="value-a")
        specs=make_specs(PAIRINGS[:1],1234,2)
        outcomes=["candidate","opponent","draw","turn_limit"]
        games=[fake_game(s,o) for s,o in zip(specs,outcomes)]
        out=summarize(games,lane)
        self.assertTrue(out["valid"])
        self.assertEqual(out["completed_pairs"],1)
        self.assertEqual(out["complete_pair_score"],.5)
        self.assertEqual(out["score_bounds_all_games"],[.375,.625])
        baseline=[fake_game(s,"opponent") for s in specs]
        delta=matched_delta(games,baseline)
        self.assertEqual(delta["complete_pair_delta"],.5)
        self.assertEqual(delta["delta_bounds_all_matched_games"],[.375,.625])
        self.assertEqual(matched_delta(games,baseline[:2])["matched_pairs"],1)
        games[0]["outcome"]="neural_rejected"
        failed=summarize(games,lane)
        self.assertFalse(failed["valid"])
        self.assertIsNone(failed["score_bounds_all_games"])
        self.assertIsNone(failed["complete_pair_score"])

    def test_mirror(self):
        lane=next(l for l in make_lanes(2,2,2) if l["name"]=="value-mirror")
        specs=make_specs(PAIRINGS[:1],1234,2)
        games=[fake_game(s,"candidate" if s["candidate_seat"] else "opponent") for s in specs]
        self.assertTrue(summarize(games,lane)["mirror_equal"])
        games[0]["trace"]["sha256"]="different"
        self.assertFalse(summarize(games,lane)["valid"])

    def test_partial_summary_and_matched_comparison(self):
        lanes=make_lanes(1,1,1)
        identity=dict(seed=1234,lanes=lanes)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for lane in lanes[:2]:
                for spec in make_specs(PAIRINGS,1234,lane["repeats"]):
                    g=fake_game(spec,"opponent",lane["name"])
                    atomic_json(game_path(out,lane,spec),g)
            r=write_summary(out,identity)
            self.assertEqual(len(r["lanes"]),2)
            self.assertEqual(len(r["pending"]),14)
            self.assertEqual(r["lane_plan"],lanes)
            self.assertEqual(r["comparisons"]["value-a-vs-original"]["complete_pair_delta"],0)
            self.assertTrue((out/"p35-summary.json").exists())


if __name__=="__main__":
    unittest.main()
