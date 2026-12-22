"""Numerical and ABI contracts for the P33a probe; native smoke is opt-in."""

import ctypes as c
import os
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from benchmark_value_path import (PathObserver, read_path, legacy_key, legacy_tuple,
                                  DecisionObserver, DecisionTrace, behavior_schedule)
from benchmark_leaf_distribution import EmbeddingObserver, report_identity
from collect_value_distillation import DistillationObserver, KINDS, collect_game
from value_path_diagnostics import PATH_STATUSES
from value_path_diagnostics import input_blocks, PairStats, PathDiagnostics


def row(name, value=0., *, root=1, world=-1, trajectory=-1, status="ok"):
    blocks, width = input_blocks(3,2)
    return dict(path_stage=name, root_id=root, root_turn=3, turn=3, phase=4, decision=0,
                viewer=0, actor=0, value=value, status=status, global_width=3,
                embedding=np.full(2,value), inputs=np.full(width,value),
                world_index=world, trajectory=trajectory, atomic_advances=int(trajectory>=0))


class ValuePathTest(unittest.TestCase):
    def test_mixed_schedule_crosses_seats_and_starters(self):
        pairings=[("white","red"),("blue","green")]
        teacher=behavior_schedule(pairings,1234,2,"teacher")
        learner=behavior_schedule(pairings,1234,2,"learner")
        mixed=behavior_schedule(pairings,1234,2,"mixed")
        self.assertEqual(len(teacher),8)
        self.assertEqual(len(mixed),16)
        self.assertEqual([x[:3] for x in teacher],[x[:3] for x in learner])
        for context in teacher:
            self.assertEqual({x[3] for x in mixed if x[:3]==context[:3]},
                             {("teacher","learner"),("learner","teacher")})

    def test_exact_input_width_and_blocks(self):
        blocks, size = input_blocks(72,32)
        self.assertEqual(size,72+12*32+12+32+1)
        self.assertEqual(blocks["self_hand"],slice(72,104))
        self.assertEqual(blocks["relation_count"].stop,size)

    def test_pair_deltas_and_failed_attempts(self):
        stats=PairStats(2,7)
        stats.add(row("live_export"),row("live_search",2))
        stats.add(row("live_export"),row("live_search",4))
        stats.add(row("live_export"),row("live_search",6))
        stats.add(row("live_export"),row("live_search",status="forward_rejected"))
        out=stats.report()
        self.assertEqual(out["attempts"],4)
        self.assertEqual(out["comparable"],3)
        self.assertEqual(out["quantile_sample"],2)
        self.assertEqual(out["delta"]["embedding_rms"]["mean"],4)
        self.assertEqual(out["delta"]["self_hand"]["maximum"],6)
        self.assertEqual(out["statuses"]["ok/forward_rejected"],1)

    def test_pairs_never_cross_worlds(self):
        d=PathDiagnostics(32,7)
        d.add(row("live_export"))
        d.add(row("live_search",1))
        d.add(row("sampled_root",2,world=0))
        d.add(row("sampled_root",4,world=1))
        d.add(row("first_edge",5,world=1,trajectory=1))
        d.add(row("final_leaf",6,world=1,trajectory=1))
        d.add(row("first_edge",3,world=0,trajectory=0))
        d.add(row("final_leaf",status="terminal_state",world=0,trajectory=0))
        out=d.report()["transitions"]
        self.assertEqual(out["sampled_to_first"]["all"]["delta"]["embedding_rms"]["mean"],1)
        self.assertEqual(out["first_to_leaf"]["all"]["attempts"],2)
        self.assertEqual(out["first_to_leaf"]["all"]["comparable"],1)
        d.reset_game()

    def test_compound_first_atomic_is_paired_separately(self):
        d=PathDiagnostics(32,7)
        for event in (row("live_export"),row("live_search"),row("sampled_root",world=0),
                      row("first_atomic",1,world=0,trajectory=0)):
            d.add(event)
        edge=row("first_edge",3,world=0,trajectory=0)
        edge["atomic_advances"]=2
        d.add(edge)
        d.add(row("final_leaf",4,world=0,trajectory=0))
        result=d.report()["transitions"]
        self.assertEqual(result["sampled_to_atomic"]["all"]["delta"]["embedding_rms"]["mean"],1)
        self.assertEqual(result["atomic_to_edge"]["all"]["delta"]["embedding_rms"]["mean"],2)

    def test_unpaired_first_edge_is_detected(self):
        d=PathDiagnostics(32,7)
        for event in (row("live_export"),row("live_search"),row("sampled_root",world=0),
                      row("first_edge",world=0,trajectory=0)):
            d.add(event)
        with self.assertRaises(ValueError):
            d.finish_root()


@unittest.skipUnless(os.environ.get("P33_NATIVE_LIBRARY"),"set P33_NATIVE_LIBRARY to run native ABI smoke")
class NativePathTest(unittest.TestCase):
    def test_real_native_match_and_legacy_parity(self):
        # Self-contained synthetic Schema 5 model, no external weights or decks.
        # The widths mirror generated/entity_catalog.inc, as of Schema 5.
        h=8
        widths=(72+12*(h+1)+h+1,36+3*h,336,139+h,305+2*h,296+3*h)
        count=sum((w+1)*h for w in widths)+2*h+1+h*h
        rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/"synthetic.pv"
            model.write_bytes(struct.pack("<8sIIIII",b"CARDPV10",h,113,5,1,1)
                              +rng.normal(0,.015,count).astype("<f8").tobytes())
            # A different width makes accidental use of behavior embeddings fail.
            other=Path(tmp)/"other.pv"
            j=4
            widths_j=(72+12*(j+1)+j+1,36+3*j,336,139+j,305+2*j,296+3*j)
            count_j=sum((w+1)*j for w in widths_j)+2*j+1+j*j
            other.write_bytes(struct.pack("<8sIIIII",b"CARDPV10",j,113,5,1,1)
                              +rng.normal(0,.015,count_j).astype("<f8").tobytes())
            self.native_match(model,h,other)

    def native_match(self, model, h, other):
        class Game(c.Structure):
            _fields_=[("seed",c.c_uint32)]+[(s,c.c_int32) for s in ("starting_player","starting_life",
                      "opening_hand_size","minimum_deck_size","maximum_copies")]+[
                      ("deck_size",c.c_int32*2),("definitions",c.c_int32*256)]+[
                      (s,c.c_int32) for s in ("menu_flags","copy_entries","event_programs")]
        class Agent(c.Structure):
            _fields_=[(s,c.c_int32) for s in ("backend","selection","worlds","iterations","depth","settlement")]+[("model",c.c_void_p)]
        class Report(c.Structure):
            _fields_=[(s,c.c_int32) for s in ("status","turn","lost_players")]+[
                      ("decisions",c.c_int32*2),("searches",c.c_int32*2),
                      ("trajectories",c.c_int64*2),("advances",c.c_int64*2)]
        class Options(c.Structure):
            _fields_=[("root",c.c_int32),("inner",c.c_int32),("cache",c.c_int32)]
        dll=c.CDLL(os.environ["P33_NATIVE_LIBRARY"])
        load=dll.cards_pooled_model_load
        load.argtypes=(c.c_char_p,)
        load.restype=c.c_void_p
        free=dll.cards_pooled_model_destroy
        free.argtypes=(c.c_void_p,)
        free.restype=None
        handle=load(os.fsencode(model))
        self.assertTrue(handle)
        other_handle=load(os.fsencode(other))
        self.assertTrue(other_handle)
        try:
            # SearchBackend::ismcts_final_neural_bounded = 55; neural_puct = 3.
            agents=(Agent*2)(Agent(55,3,2,16,6,4,handle),Agent(55,3,2,16,6,4,handle))
            game=Game(1234,0,20,7,60,0)
            game.deck_size[:]=[60,60]
            game.definitions[:120]=[1]*26+[3]*16+[11]*18+[2]*26+[4]*16+[10]*18
            options=(Options*2)(Options(0,0,1),Options(0,0,1))
            common=(c.POINTER(Game),c.POINTER(Agent),c.c_int,c.c_int,c.POINTER(Report),c.POINTER(Options))
            play=dll.cards_play_candidate_value_path_probe
            play.argtypes=common+(PathObserver,c.c_void_p,c.c_int)
            play.restype=c.c_int
            old=dll.cards_play_candidate_embedding_probe
            old.argtypes=common+(EmbeddingObserver,c.c_void_p)
            old.restype=c.c_int
            d=PathDiagnostics(32,7)
            expected, errors=[],[]
            keys={}
            @PathObserver
            def observe(_,ptr):
                try:
                    s=ptr.contents
                    r=read_path(np,s,h)
                    d.add(r)
                    if r["path_stage"]=="final_leaf" and r["status"]!="terminal_state":
                        keys[legacy_key(s.observation)]=legacy_tuple(np,s.observation)
                except Exception as e:
                    errors.append(e)
            report,legacy=Report(),Report()
            self.assertTrue(play(c.byref(game),agents,8,8000,c.byref(report),options,observe,None,2))
            if errors:
                raise errors[0]
            self.assertLessEqual(report.status,3)
            self.assertTrue(keys)
            self.assertGreater(d.report()["transitions"]["search_to_sampled"]["all"]["comparable"],0)
            self.assertGreater(d.report()["transitions"]["export_to_search"]["all"]["comparable"],0)
            @EmbeddingObserver
            def old_observe(_,ptr):
                o=ptr.contents
                key=legacy_key(o)
                if key in keys:
                    expected.append(legacy_tuple(np,o)==keys.pop(key))
            self.assertTrue(old(c.byref(game),agents,8,8000,c.byref(legacy),options,old_observe,None))
            self.assertTrue(expected and all(expected) and not keys)
            self.assertEqual(report_identity(report),report_identity(legacy))
            # Check every committed action and work counter against a control
            # with diagnostics disabled. Teacher width=4; fixed diagnostic width=8.
            independent=dll.cards_play_candidate_value_path_model_probe
            independent.argtypes=common+(c.c_void_p,PathObserver,DecisionObserver,c.c_void_p,c.c_int)
            independent.restype=c.c_int
            production=dll.cards_play_candidate_match
            production.argtypes=common[:-1]+(DecisionObserver,c.c_void_p,c.c_int64,c.POINTER(Options))
            production.restype=c.c_int
            for seat_models in ((other_handle,other_handle),(other_handle,handle),(handle,other_handle)):
                for seat in (0,1):
                    agents[seat].model=seat_models[seat]
                seen, failures=[],[]
                @PathObserver
                def fixed_observe(_,ptr):
                    try:
                        r=read_path(np,ptr.contents,h)
                        if r["status"]=="ok" and r["path_stage"]=="final_leaf":
                            seen.append(r["viewer"])
                    except Exception as e:
                        failures.append(e)
                sample_report, control_report=Report(),Report()
                trace,control=DecisionTrace(),DecisionTrace()
                self.assertTrue(independent(c.byref(game),agents,8,8000,c.byref(sample_report),
                    options,handle,fixed_observe,trace.callback,None,2))
                self.assertFalse(failures)
                self.assertTrue(seen)
                self.assertLessEqual(sample_report.status,3)
                for seat in (0,1):
                    if seat_models[seat]==other_handle:
                        self.assertIn(seat,seen)
                self.assertTrue(production(c.byref(game),agents,8,8000,c.byref(control_report),
                    control.callback,None,0,options))
                self.assertEqual(trace.summary(),control.summary())
                self.assertEqual(trace.count,sum(sample_report.decisions))
                self.assertEqual(report_identity(sample_report),report_identity(control_report))
            # P34: prove paired teacher labels are identical to the separate
            # P33b teacher-only diagnostic for the same deterministic search.
            paired=dll.cards_play_candidate_value_distillation_match
            paired.argtypes=common+(c.c_void_p,c.c_void_p,DistillationObserver,DecisionObserver,c.c_void_p,c.c_int32)
            paired.restype=c.c_int
            teacher_rows, student_rows, pair_errors={}, {}, []
            raw=np.frombuffer(model.read_bytes(),dtype="<f8",offset=28)
            input_width=72+12*(h+1)+h+1
            ws=raw[:input_width*h].reshape(input_width,h)
            bs=raw[input_width*h:input_width*h+h]

            @DistillationObserver
            def pair_observe(_,ptr):
                try:
                    label=ptr.contents
                    r=read_path(np,label.student,h)
                    assert r["path_stage"] in KINDS
                    key=(r["path_stage"],r["root_id"],r["world_index"],r["trajectory"])
                    assert key not in student_rows
                    if r["status"]=="ok":
                        np.testing.assert_allclose(np.tanh(r["inputs"]@ws+bs),r["embedding"],atol=1e-12,rtol=0)
                    student_rows[key]=(PATH_STATUSES[label.teacher_status],label.teacher_value,r["value"])
                except Exception as error:
                    pair_errors.append(error)

            @PathObserver
            def teacher_observe(_,ptr):
                try:
                    r=read_path(np,ptr.contents,4)
                    if r["path_stage"] in KINDS:
                        key=(r["path_stage"],r["root_id"],r["world_index"],r["trajectory"])
                        teacher_rows[key]=(r["status"],r["value"])
                except Exception as error:
                    pair_errors.append(error)

            pr,tr=Report(),Report()
            a,b=DecisionTrace(),DecisionTrace()
            self.assertTrue(paired(c.byref(game),agents,8,8000,c.byref(pr),options,handle,other_handle,
                                   pair_observe,a.callback,None,2))
            self.assertTrue(independent(c.byref(game),agents,8,8000,c.byref(tr),options,other_handle,
                                        teacher_observe,b.callback,None,2))
            self.assertFalse(pair_errors)
            self.assertTrue(student_rows and teacher_rows)
            self.assertEqual(student_rows.keys(),teacher_rows.keys())
            self.assertEqual(a.summary(),b.summary())
            self.assertEqual(report_identity(pr),report_identity(tr))
            for key, (status,value,_) in student_rows.items():
                self.assertEqual(status,teacher_rows[key][0])
                self.assertAlmostEqual(value,teacher_rows[key][1],places=12)
            self.assertTrue(any(status=="ok" and abs(value-student)>1e-8
                                for status,value,student in student_rows.values()))
            # Run the real Python collector against the synthetic native match,
            # including bounded reservoir sampling and both projection gates.
            widths=(input_width,36+3*h,336,139+h,305+2*h,296+3*h)
            value_offset=sum((w+1)*h for w in widths)+h
            student_model=SimpleNamespace(weights=dict(ws=ws,bs=bs,
                wv=raw[value_offset:value_offset+h],bv=raw[value_offset+h:value_offset+h+1]))
            fake=SimpleNamespace(np=np,_Agent=Agent,_Report=Report,
                create_game=lambda colors,seed,starter,open_lists: game)
            args=SimpleNamespace(worlds=2,iterations=16,depth=6,settlement=4,
                turn_limit=8,decision_limit=8000,stride=2,sample_seed=83,
                roots_per_game_band=8,leaves_per_game_band=16,behavior_backend="full")
            spec=dict(id=0,colors=["white","red"],seed=1234,starter=0,seats=["teacher","learner"])
            meta,fields=collect_game(args,fake,handle,other_handle,spec,paired,production,options,
                                     False,student_model,True)
            self.assertTrue(all(meta["control"].values()))
            self.assertLess(meta["state_error"],1e-10)
            self.assertLess(meta["value_error"],1e-10)
            self.assertEqual(set(fields["kind"]),{0,1})
            self.assertLessEqual(len(fields["target"]),24)
            args.behavior_backend="value"
            meta,fields=collect_game(args,fake,handle,other_handle,spec,paired,production,options,
                                     False,student_model,True)
            self.assertTrue(all(meta["control"].values()))
            self.assertTrue(all(not seat.get("neural_priors",0) for seat in meta["trace"]["neural_work"]))
            self.assertEqual(set(fields["kind"]),{0,1})
            # The actual value-only arena backend uses neural values, never priors.
            for seat in (0,1):
                agents[seat].backend=58
            value_report,value_trace=Report(),DecisionTrace()
            self.assertTrue(production(c.byref(game),agents,8,8000,c.byref(value_report),
                                        value_trace.callback,None,0,options))
            self.assertLessEqual(value_report.status,3)
            self.assertGreater(sum(s["neural_values"] for s in value_trace.work),0)
            self.assertTrue(all(not s["neural_priors"] and not s["heuristic_values"] and not s["heuristic_priors"]
                                for s in value_trace.work))
            # P35: exercise both ranked and fail-closed macro match ABIs.
            from arena_policy_value_confirmation import bind_api, play_one, make_lanes
            fake=SimpleNamespace(_library=dll,_GameConfig=Game,_Agent=Agent,_Report=Report,
                CandidateSearchOptions=Options,
                create_game=lambda colors,seed,starter,open_lists: game)
            api=bind_api(fake)
            identity=dict(budget=[2,16,6,4],limits=[8,8000],candidate_settings=[0,0,1],open_lists=False)
            handles=dict(original=handle,a=handle,c=handle,teacher=other_handle)
            spec=dict(id=0,colors=["white","red"],seed=1234,starter=0,candidate_seat=0)
            for lane in make_lanes(1,1,1):
                if lane["name"] not in ("value-a","full-a","policy-a","strict-macro-a","strict-ranked-a"):
                    continue
                result=play_one(fake,handles,identity,lane,spec,api)
                self.assertIn(result["outcome"],("candidate","opponent","draw","turn_limit","decision_limit"),
                              msg=str(result))
                self.assertIsNone(result["error"])
                self.assertGreater(result["trace"]["neural_work"][0]["neural_values"],0)
                self.assertEqual(bool(result["trace"]["neural_work"][0]["neural_priors"]),
                                 lane["candidate_mode"]!="value")
        finally:
            free(other_handle)
            free(handle)


if __name__=="__main__":
    unittest.main()
