#!/bin/bash
# pqv3 simulator smoke (2026-12-02, after the zones.py:869 crash that the pure unit tests did not reach): runs acp.s3_rules_test
# (64 envs, MuJoCo on CPU, real env.step -> zones.step) (part B needs CFG CKPT: args 2-3, defaults ft_s3_df.json / ckpt_031000) with every flag of a flags file, default the run's flags_pqv3.env. Pass = ALL PASS.
F=${1:-/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu/flags_smpf.env}; C=$(cd $(dirname $0)/.. && pwd)
set -a; . <(grep -v "^#" $F); set +a
cd $C && PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= nice -n 19 $HOME/acp_env/bin/python -m acp.s3_rules_test ${2:-/mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/cfg/ft_s3_df.json} ${3:-/mnt/filesystem-g4/tracks/acp/runs/s3_ft1/ckpt_031000.pt}
