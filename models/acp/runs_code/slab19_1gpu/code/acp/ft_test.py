"""CPU test of the fine-tune ramp (acp/next_terms.py FT block; fresh_run.sh MODE=finetune).    python -m acp.ft_test"""
import importlib
import os

os.environ.update(ACP_FT_RAMP="1000", ACP_FT_IT0="23000")
from acp import next_terms as NT  # noqa: E402

importlib.reload(NT)
assert NT.ft_set(23000) == 0.0 and NT.ft_w("arm_style") == 0.0 and NT.ft_w("app_face") == 0.0
assert NT.ft_w("move2goal") == 1.0 and NT.ft_w("turn_lead") == 1.0 and NT.ft_w("track_planned_contact") == 1.0
assert abs(NT.ft_set(23500) - 0.5) < 1e-9 and abs(NT.ft_w("turn_head") - 0.5) < 1e-9
assert NT.ft_set(24000) == 1.0 and NT.ft_set(31000) == 1.0 and NT.ft_set(22000) == 0.0
os.environ.pop("ACP_FT_RAMP"); os.environ.pop("ACP_FT_IT0")
importlib.reload(NT)
assert NT.ft_set(0) == 1.0 and NT.ft_w("arm_style") == 1.0, "without ACP_FT_RAMP the ramp must be a no-op"
print("ft_test ok: ramp 0 -> 1 over ACP_FT_RAMP from ACP_FT_IT0 on new terms only; no-op when unset")
