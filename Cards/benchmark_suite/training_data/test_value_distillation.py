import unittest
import numpy as np

from collect_value_distillation import schedule
from fit_value_distillation import balanced_weights, gradients, predict, refit, verify_forward, evaluate
from arena_value_distillation import paired_games, summarize


def fixture(seed):
    rng=np.random.default_rng(seed)
    n=72
    x=rng.normal(size=(n,4))
    params=dict(ws=rng.normal(0,.3,(4,3)),bs=np.zeros(3),wv=np.zeros(3),bv=np.zeros(1))
    h=np.tanh(x@params["ws"]+params["bs"])
    y=np.tanh(h@np.asarray([.7,-.6,.5])+.1)
    data=dict(inputs=x,embedding=h,target=y,student_value=np.zeros(n),
              mode=np.repeat(np.arange(3),24),kind=np.tile(np.repeat([0,1],12),3),
              game=np.arange(n)//6+seed*1000)
    return params,data


class DistillationFitTest(unittest.TestCase):
    def test_schedule_disjoint_and_balanced(self):
        games,seeds=schedule((("white","red"),("blue","green")),100,100000,200000,1,1,2)
        self.assertEqual(len(games),32)
        self.assertTrue(all(not seeds[a]&seeds[b] for a in seeds for b in seeds if a!=b))
        for split in ("train","validation"):
            mixed=[g for g in games if g["split"]==split and g["mode"]=="mixed"]
            self.assertEqual(len(mixed),8)
            self.assertEqual({tuple(g["seats"]) for g in mixed},{("teacher","learner"),("learner","teacher")})
        with self.assertRaises(ValueError):
            schedule((("white","red"),),100,100,200000,1,1,2)

    def test_weights_equal_mode_kind_and_game_mass(self):
        _,data=fixture(1)
        # One game is much more frequent than another.
        idx=np.r_[np.arange(72),np.zeros(60,dtype=int)]
        data={k:v[idx] for k,v in data.items()}
        w=balanced_weights(data)
        for mode in range(3):
            for kind in (0,1):
                cell=(data["mode"]==mode)&(data["kind"]==kind)
                self.assertAlmostEqual(w[cell].sum(),1/6)
                for game in np.unique(data["game"][cell]):
                    self.assertAlmostEqual(w[cell&(data["game"]==game)].sum(),1/12)

    def test_gradients_match_finite_difference(self):
        p,data=fixture(1)
        p["wv"][:]=[.2,-.1,.3]
        weights=balanced_weights(data)
        for state_layer in (False,True):
            g=gradients(p,data,weights,state_layer)
            for key in g:
                for index in np.ndindex(p[key].shape):
                    original=p[key][index]
                    p[key][index]=original+1e-6
                    upper=weights@((predict(p,data,state_layer)-data["target"])**2)
                    p[key][index]=original-1e-6
                    lower=weights@((predict(p,data,state_layer)-data["target"])**2)
                    p[key][index]=original
                    self.assertAlmostEqual(g[key][index],(upper-lower)/2e-6,places=7)

    def test_head_refit_preserves_state_and_improves_heldout(self):
        p,train=fixture(1)
        _,valid=fixture(2)
        # Held-out samples use the SAME frozen representation.
        valid["embedding"]=np.tanh(valid["inputs"]@p["ws"]+p["bs"])
        valid["target"]=np.tanh(valid["embedding"]@np.asarray([.7,-.6,.5])+.1)
        before={k:v.copy() for k,v in p.items()}
        verify_forward(p,train); verify_forward(p,valid)
        for leaves,state in ((False,False),(True,False),(True,True)):
            params,metrics=refit(p,train,valid,leaves=leaves,state_layer=state,epochs=80,
                                batch_size=24,lr=.02,state_lr=.002,patience=12,seed=5)
            self.assertGreater(metrics["best_epoch"],0)
            self.assertLess(evaluate(params,valid,state)["balanced"]["mse"],
                            evaluate(p,valid,False)["balanced"]["mse"]*.25)
            for key in before:
                np.testing.assert_array_equal(p[key],before[key])
            if not state:
                np.testing.assert_array_equal(params["ws"],before["ws"])
                np.testing.assert_array_equal(params["bs"],before["bs"])

    def test_paired_arena_cutoffs_not_scored(self):
        games=[]
        for colors,seed,starter,seat in paired_games((("white","red"),),123,2):
            outcome="candidate" if seed==123 else ("turn_limit" if seat==0 else "opponent")
            games.append(dict(colors=list(colors),seed=seed,starter=starter,candidate_seat=seat,outcome=outcome))
        result=summarize(games)
        self.assertEqual(result["completed_pairs"],1)
        self.assertEqual(result["paired_score"],1)
        self.assertEqual(result["win_fraction_bounds"],[.5,.75])
        with self.assertRaises(ValueError):
            summarize(games[:-1])


if __name__=="__main__":
    unittest.main()
