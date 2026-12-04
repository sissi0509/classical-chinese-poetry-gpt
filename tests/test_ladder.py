"""scripts/ladder.sh: submits one model size's runs (a0, a2pre -> a2 at 10k and 50k poems). DRY_RUN=1 only prints."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ladder.sh"


def dry(*args):
    out = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                         env={**os.environ, "DRY_RUN": "1"})
    return out.returncode, out.stdout.strip().splitlines(), out.stderr


def by_name(lines, name):
    [line] = [l for l in lines if f"--name {name} " in l]
    return line


def test_one_size_submits_six_runs():
    code, lines, _ = dry("xs")
    assert code == 0
    names = ["a0-10k-xs", "a2pre-10k-xs", "a2-10k-xs", "a0-50k-xs", "a2pre-50k-xs", "a2-50k-xs"]
    assert len(lines) == 6 and all(any(f"--name {n} " in l for l in lines) for n in names)


def test_every_run_uses_amp_a_v100_and_the_size_shape():
    _, lines, _ = dry("l", "1.5e-4")
    for l in lines:
        assert "--amp" in l and "--gres=gpu:v100-sxm2:1" in l
        assert "--n-layer 12 --n-head 12 --n-embd 768" in l
        assert "--data v6" in l


def test_shapes_per_size():
    assert "--n-layer 4 --n-head 4 --n-embd 256" in dry("xs")[1][0]
    assert "--n-layer 6 --n-head 6 --n-embd 384" in dry("s")[1][0]


def test_recipes_match_phase_a():
    _, lines, _ = dry("xs")
    a0 = by_name(lines, "a0-10k-xs")
    assert "--poems 10000 --poem-frac 1.0 --patience 20 --max-iters 60000 --lr 3e-4" in a0
    pre = by_name(lines, "a2pre-50k-xs")
    assert "--poems 50000 --poem-frac 0.2 --patience 40 --max-iters 60000 --lr 3e-4" in pre
    assert "--partition=gpu " in pre and "--time=08:00:00" in pre     # the long stage gets the 8 h partition
    ft = by_name(lines, "a2-50k-xs")
    assert "--init-from checkpoints/a2pre-50k-xs/ckpt.pt" in ft
    assert "--poems 50000 --poem-frac 1.0 --lr 1e-4 --lr-decay --warmup 200 --patience 8 --max-iters 6000" in ft
    assert "--max-iters 3000" in by_name(lines, "a2-10k-xs")


def test_lr_argument_sets_the_pretraining_lr_only():
    _, lines, _ = dry("l", "1.5e-4")
    assert "--lr 1.5e-4" in by_name(lines, "a0-10k-l") and "--lr 1.5e-4" in by_name(lines, "a2pre-10k-l")
    assert "--lr 1e-4 " in by_name(lines, "a2-10k-l")                 # the fine-tune keeps Phase A's lr


def test_fine_tune_waits_for_its_own_pretraining_job():
    _, lines, _ = dry("xs")
    pre_id = by_name(lines, "a2pre-10k-xs").split()[0]                # dry run prints "<fake id> sbatch ..."
    assert f"--dependency=afterok:{pre_id}" in by_name(lines, "a2-10k-xs")


def test_unknown_size_is_refused():
    code, lines, err = dry("xxl")
    assert code != 0 and lines == [] and "size" in err
