"""Load test of a goal file with the run's own code: acp.data.load_sets on the cfg, then Dataset._goals (the method that failed:
self.goal_wp[c, :len(r)] = r) on the real clip names. Skips the physics build and the contact labelling (not touched by the goal file)."""
import sys, types, torch
code, cfg_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)
from acp import data as D
clips, props, set_of, cfg = D.load_sets(cfg_path)
self = types.SimpleNamespace(motion=types.SimpleNamespace(names=list(clips.keys())), device=torch.device("cpu"),
                             wall_slots=int(cfg.get("wall_slots", 0)) if cfg.get("hmap_phys") else 0)
D.Dataset._goals(self, cfg)
n = int(self.is_goal.sum())
print(f"OK _goals: {n} goal clips, goal_wp {tuple(self.goal_wp.shape)}, min goal_n over goal clips {int(self.goal_n[self.is_goal].min())}, "
      f"nan {bool(torch.isnan(self.goal_wp).any())}, families {len(self.goal_families)}")
