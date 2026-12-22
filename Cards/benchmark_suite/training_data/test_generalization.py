"""P36: protocol, matched data and native identity semantics contracts."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from benchmark_generalization import (LANES, COLORS, PAIRINGS, roster_split, expected_shards,
    attempt_schedule, exposed_rows, delta_metrics, audit_partition, lane_dir, lock)
from arena_policy_value_confirmation import atomic_json


def sample_config():
    rosters={name:[dict(id=1,name="Shared",copies=56),
                   dict(id=i+2,name="Exclusive "+name,copies=4)] for i,name in enumerate(COLORS)}
    retained,held,known,unknown=roster_split(rosters,"red")
    return dict(library_sha256="synthetic",teacher="uct-uniform-mana",holdout="red",
                seeds=dict(fit=2800000000,seen=2830000000,held=2860000000),
                retained_matchups=retained,held_matchups=held,known_ids=known,unknown_ids=unknown,
                unknown_nonbasic_ids=unknown,identity_base=20,identity_count=10,
                train_games=2,validation_games=2,test_games=2,budget=[4,128,12,8],limits=[80,8000])


def fixture(root,config,part):
    for lane,flags in LANES.items():
        directory=lane_dir(root,lane,part)
        directory.mkdir(parents=True)
        validation=config["held_matchups"] if part=="held" else config["retained_matchups"]
        atomic_json(directory/"dataset.json",dict(native=config["library_sha256"],schema=5,feature_flags=flags,
            teacher=config["teacher"],teacher_sha256=None,seed=config["seeds"][part],
            games=config["train_games"] if part=="fit" else 0,
            validation_games=config["validation_games"] if part=="fit" else config["test_games"],
            train_matchups=["/".join(pair) for pair in config["retained_matchups"]],
            validation_matchups=["/".join(pair) for pair in validation],budget=config["budget"],
            match_limits=config["limits"],mask_cutoffs=True,open_lists=False,stack_context="entity-mean",
            examples=3,tactical_per_seat=2,value_only_per_seat=8,games_per_shard=8,
            collection_attempt_fields=["seed","status","turns","searches","trajectories","advances",
                "observed_roots","neural_values","material_fallbacks","cpu_ns"]))
        for name,count in expected_shards(config,part).items():
            split,a,b,start=name[:-4].split("-")
            base=config["seeds"][part]+PAIRINGS.index((a,b))*2_000_000+(split=="validation")*1_000_000+int(start)
            seeds=np.arange(base,base+count,dtype=np.uint32)
            attempts=np.zeros((count,10),dtype=np.int64)
            attempts[:,0]=seeds
            ids=np.full(count,config["identity_base"]+(config["unknown_ids"][0]-1 if part=="held" else 0))
            arrays={key:np.zeros(count,dtype=np.int32) for key in ("seats","turn","phase","decision",
                      "decision_id","context_flags","sample_buckets","timing_pair","search_trajectories")}
            arrays.update(seeds=seeds,outcome=np.ones(count),visits=np.ones(2*count,dtype=np.int32),
                q=np.zeros(2*count),root_value=np.zeros(count),actions_offsets=np.arange(count+1)*2,
                actions=np.zeros((2*count,36)),policy_weight=np.ones(count),value_weight=np.ones(count),
                completed_games=count,skipped_limits=0,collection_attempts=attempts,
                entities_index=np.column_stack([np.zeros(count,dtype=int),ids]),
                entities_offsets=np.arange(count+1),actions_index=np.zeros((2*count,2),dtype=int),
                arguments_index=np.zeros((0,5),dtype=int))
            np.savez(directory/name,**arrays)


class GeneralizationTest(unittest.TestCase):
    def test_split_and_schedule(self):
        config=sample_config()
        self.assertEqual(len(config["retained_matchups"]),6)
        self.assertEqual(len(config["held_matchups"]),4)
        self.assertEqual(len(config["unknown_ids"]),1)
        self.assertEqual(len(expected_shards(config,"fit")),12)
        self.assertEqual(len(expected_shards(config,"held")),4)
        key=next(iter(expected_shards(config,"fit")))
        split,a,b,start=key[:-4].split("-")
        base=config["seeds"]["fit"]+PAIRINGS.index((a,b))*2_000_000
        attempts=np.array([[base,0],[base+1,2]])
        self.assertEqual(list(attempt_schedule(config,"fit",key,attempts,2)),[base,base+1])
        attempts[1,0]+=1
        with self.assertRaises(ValueError):
            attempt_schedule(config,"fit",key,attempts,2)

    def test_matched_audit_and_no_leakage(self):
        config=sample_config()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root,config,"fit")
            fixture(root,config,"held")
            a=audit_partition(root,config,"fit")
            b=audit_partition(root,config,"held")
            self.assertEqual(a["games"],24)
            self.assertEqual(a["unknown_rows"],0)
            self.assertEqual(b["games"],8)
            self.assertEqual(b["unknown_rows"],8)
            self.assertFalse(set(a["seeds"])&set(b["seeds"]))
            path=next(lane_dir(root,"context","fit").glob("train-*.npz"))
            with np.load(path) as archive:
                payload=dict(archive)
            payload["visits"][0]=9
            np.savez(path,**payload)
            with self.assertRaisesRegex(ValueError,"Non-matched"):
                audit_partition(root,config,"fit")
            payload["visits"][0]=1
            np.savez(path,**payload)
            path=next(lane_dir(root,"identity","fit").glob("train-*.npz"))
            with np.load(path) as a:
                payload=dict(a)
            payload["entities_index"][0,1]=config["identity_base"]+config["unknown_ids"][0]-1
            np.savez(path,**payload)
            with self.assertRaisesRegex(ValueError,"Held card appeared"):
                audit_partition(root,config,"fit")

    def test_metric_direction_and_lock(self):
        key=(("white","red"),1234,0)
        self.assertEqual(delta_metrics({key:.1},{key:.4})["mean"],.4-.1)
        with self.assertRaises(ValueError):
            delta_metrics({key:.1},{})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"config.json"
            lock(path,dict(seed=1))
            lock(path,dict(seed=1))
            with self.assertRaises(ValueError):
                lock(path,dict(seed=2))

    def test_identity_rows_reject_semantics(self):
        data=dict(entities_index=np.array([[0,20],[0,22],[10,0]]),
                  actions_index=np.array([[0,22]]),arguments_index=np.zeros((1,5),dtype=int),
                  entities_offsets=np.array([0,2,3]))
        exposure,observed=exposed_rows(data,20,10,[3])
        self.assertEqual(exposure.tolist(),[True,False])
        self.assertEqual(observed,[1,3])
        data["arguments_index"][0,3]=1
        with self.assertRaises(ValueError):
            exposed_rows(data,20,10,[3])


@unittest.skipUnless(os.environ.get("P36_NATIVE_TEST"),"set P36_NATIVE_TEST to cards_priority_test")
class NativeIdentityTest(unittest.TestCase):
    def test_native_identity_fixture(self):
        h=8
        widths=(72+12*(h+1)+h+1,36+3*h,336,139+h,305+2*h,296+3*h)
        count=sum((w+1)*h for w in widths)+2*h+1+h*h
        rng=np.random.default_rng(42)
        weights=rng.normal(0,.015,count).astype("<f8").tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            local,identity=(Path(tmp)/n for n in ("local.pv","identity.pv"))
            local.write_bytes(struct.pack("<8sIIIII",b"CARDPV10",h,119,5,1,2)+weights)
            identity.write_bytes(struct.pack("<8sIIIII",b"CARDPV10",h,247,5,1,2)+weights)
            subprocess.run([os.environ["P36_NATIVE_TEST"],"--check-identity-model",
                            str(local),str(identity)],check=True)


if __name__=="__main__":
    unittest.main()
