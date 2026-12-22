import copy
import unittest

from compare_behavior_distribution import compare, MODES, PATHS, STAGES


def synthetic_reports():
    modes = {"teacher":[("teacher","teacher")], "learner":[("learner","learner")],
             "mixed":[("teacher","learner"),("learner","teacher")]}
    common = dict(schema_version=2, dataset_sha256="data", archive_library_sha256="dll0",
                  library_sha256="dll1", checkpoint_sha256="checkpoint",
                  diagnostic_model_sha256="learner", teacher_sha256="teacher", seed=1,
                  sample_seed=2, hidden_width=8, archive_train={}, archive_validation={},
                  collection_budget=[4,32,12,8], collection_candidate_mode="completed-q", sampling={},
                  archive_forward_control={"rows":1,"error":0.0})
    empty = dict(counts={"leaves":0},available=False)
    cell = dict(successful=0,all_requests=empty,viewer_is_actor=empty,by_viewer_behavior={})
    result = {}
    for mode in MODES:
        result[mode] = copy.deepcopy(common)
        games = [dict(matchup="white/red",seed=1,starter=starter,seat_roles=roles,
                      status=2,turn=50,lost_players=0,decision_trace={"neural_work":[{},{}]})
                 for starter in (0,1) for roles in modes[mode]]
        result[mode]["probe"] = dict(behavior_mode=mode, budget=[4,128,12,8], stride=8,
            open_lists=False,candidate_mode="ranked",candidate_settings=[0,0,1],strict_neural=False,
            match_limits=[50,8000],games=games,native_embedding_value_max_error=0.0,
            independent_trace_controls=[dict(seat_roles=r,action_trace_equal=True,match_report_equal=True)
                                        for r in modes[mode]])
        result[mode]["support"]={band:{path:copy.deepcopy(cell) for path in PATHS} for band in STAGES}
    return result


class BehaviorComparisonTest(unittest.TestCase):
    def test_matched_schedule_and_cutoffs(self):
        result=compare(synthetic_reports())
        self.assertEqual(result["matched_contexts"],2)
        self.assertEqual(result["outcomes"]["mixed"]["outcomes"],{"turn_limit":4})
        self.assertEqual(result["outcomes"]["mixed"]["wins"],{})

    def test_missing_orientation_is_rejected(self):
        reports=synthetic_reports()
        reports["mixed"]["probe"]["games"].pop()
        with self.assertRaises(ValueError):
            compare(reports)

    def test_different_diagnostic_or_budget_is_rejected(self):
        reports=synthetic_reports()
        reports["mixed"]["diagnostic_model_sha256"]="wrong"
        with self.assertRaises(ValueError):
            compare(reports)
        reports=synthetic_reports()
        reports["learner"]["probe"]["budget"]=[4,32,12,8]
        with self.assertRaises(ValueError):
            compare(reports)

    def test_invalid_parity_is_rejected(self):
        reports=synthetic_reports()
        reports["teacher"]["probe"]["independent_trace_controls"][0]["action_trace_equal"]=False
        with self.assertRaises(ValueError):
            compare(reports)


if __name__=="__main__":
    unittest.main()
