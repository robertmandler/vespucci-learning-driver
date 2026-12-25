#!/bin/bash
# bash run_stage.sh <name> <start from> <cost now> <cost later> <rounds to get there> <stop hour> <stop minute>
export OMP_NUM_THREADS=7; N=$1; B=$2; C=$3
for k in 1 2 3 4 5; do [ -f results/${N}_latest.npz ] && B=results/${N}_latest.npz && C=$4
/c/Users/willa/Vespucci_PyTorch/Scripts/python.exe -u -B -c "
import sys, time; sys.path.insert(0,'.')
from learn import *
B=use('torch',$k+10); left=time.mktime((2026,12,24,$6,$7,0,0,0,-1))-time.time(); print('starting from $B, cost $C to $4',flush=True)
left>300 and train(B,1024,10**6,'results/${N}_part$k.npz',$k+10,many=400,say=25,seconds=left,begin='$B',ramp=0,cost=($C,$4,$5),calm=${CALM:-.003})" </dev/null >> results/$N.txt 2>&1 && break
cp results/${N}_part${k}_latest.npz results/${N}_latest.npz 2>/dev/null; sleep 20; done
