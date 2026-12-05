"""scripts/seeds.sh: one job per (size, seed) that trains that size's runs in order. DRY_RUN=1 prints the job."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "seeds.sh"


def dry(*args):
    out = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                         env={**os.environ, "DRY_RUN": "1"})
    return out.returncode, out.stdout, out.stderr


def runs(job):
    """the train.py lines of the job script: {name: line}"""
    return {l.split()[l.split().index("run") + 1]: l for l in job.splitlines() if " run " in f" {l} "}


def test_s_chain_has_nine_runs_with_the_seed_suffix():
    code, job, _ = dry("s", "1338")
    assert code == 0
    assert list(runs(job)) == [
        "p0-prose-s-seed2", "a1-10k-s-seed2", "a1-50k-s-seed2",
        "a0-10k-s-seed2", "a0-50k-s-seed2",
        "a2pre-10k-s-seed2", "a2-10k-s-seed2", "a2pre-50k-s-seed2", "a2-50k-s-seed2"]


def test_xs_and_l_have_six_runs_no_prose_pretraining():
    for size in ("xs", "l"):
        _, job, _ = dry(size, "1339")
        assert list(runs(job)) == [f"{r}-{k}-{size}-seed3" for r, k in (
            ("a0", "10k"), ("a0", "50k"), ("a2pre", "10k"), ("a2", "10k"), ("a2pre", "50k"), ("a2", "50k"))]


def test_seed_1337_adds_only_p0_and_a1_at_s():
    _, job, _ = dry("s", "1337")
    assert list(runs(job)) == ["p0-prose-s", "a1-10k-s", "a1-50k-s"]    # a0 / a2 at 1337 already exist
    code, out, err = dry("xs", "1337")
    assert code != 0 and out == "" and "1337" in err


def test_every_run_gets_the_seed_amp_and_the_size_shape():
    _, job, _ = dry("l", "1338")
    for line in runs(job).values():
        assert "--seed 1338" in line and "--amp" in line and "--data v6" in line
        assert "--n-layer 12 --n-head 12 --n-embd 768" in line


def test_recipes_match_the_size_comparison():
    r = runs(dry("s", "1338")[1])
    assert "--poems 10000 --poem-frac 1.0 --patience 20 --max-iters 60000 --lr 3e-4" in r["a0-10k-s-seed2"]
    assert "--poems 50000 --poem-frac 0.2 --patience 40 --max-iters 60000 --lr 3e-4" in r["a2pre-50k-s-seed2"]
    ft = r["a2-50k-s-seed2"]
    assert "--init-from checkpoints/a2pre-50k-s-seed2/ckpt.pt" in ft
    assert "--poems 50000 --poem-frac 1.0 --lr 1e-4 --lr-decay --warmup 200 --patience 8 --max-iters 6000" in ft
    assert "--max-iters 3000" in r["a2-10k-s-seed2"]
    assert "--poem-frac 0.0 --max-iters 60000 --lr 3e-4" in r["p0-prose-s-seed2"]
    assert "--poems" not in r["p0-prose-s-seed2"]
    a1 = r["a1-10k-s-seed2"]
    assert "--init-from checkpoints/p0-prose-s-seed2/ckpt.pt" in a1
    assert "--poems 10000 --poem-frac 1.0 --lr 1e-4 --lr-decay --warmup 200 --patience 8 --max-iters 3000" in a1


def test_fine_tunes_run_only_if_their_pretraining_finished():
    r = runs(dry("s", "1339")[1])
    assert r["a2-10k-s-seed3"].startswith("after a2pre-10k-s-seed3 &&")
    assert r["a1-50k-s-seed3"].startswith("after p0-prose-s-seed3 &&")
    assert r["a0-10k-s-seed3"].startswith("run ")                     # no parent: always runs


def test_a_failed_run_does_not_stop_the_chain():
    _, job, _ = dry("xs", "1338")
    assert "set -e" not in job                                        # the job goes on after a failed run


def test_the_sbatch_line_asks_for_a_v100_on_the_8h_partition():
    _, out, _ = dry("l", "1338")
    [sb] = [l for l in out.splitlines() if l.startswith("sbatch ")]
    assert "--partition=gpu " in sb and "--time=08:00:00" in sb and "--gres=gpu:v100-sxm2:1" in sb
    assert "--job-name=seeds-l-1338" in sb


def test_chain_logic_runs_and_skips_in_bash(tmp_path):
    """run the job's helper functions with a fake train.py: a failed pretraining skips only its fine-tune"""
    _, job, _ = dry("xs", "1338")
    helpers = job.split("# --- runs")[0]
    fake = tmp_path / "fake.sh"
    fake.write_text('case "$*" in *a2pre-10k*) exit 1;; esac; exit 0\n')
    script = helpers.replace(".venv/bin/python -u -W ignore train.py --require-cuda", f"bash {fake}") + "\n".join(
        l for l in job.split("# --- runs")[1].splitlines() if l.startswith(("run ", "after ")))
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=tmp_path).stdout
    assert "FAILED a2pre-10k-xs-seed2" in out and "SKIP the fine-tune of a2pre-10k-xs-seed2" in out
    assert "=== a2-10k-xs-seed2" not in out                           # its fine-tune didn't start
    assert "=== a2-50k-xs-seed2" in out                               # the chain went on


def test_unknown_size_or_seed_is_refused():
    assert dry("xxl", "1338")[0] != 0
    assert dry("s")[0] != 0
    assert dry("s", "abc")[0] != 0


POST = ROOT / "scripts" / "seeds_post.sbatch"


def post_runs():
    out = subprocess.run(["bash", str(POST)], capture_output=True, text=True, env={**os.environ, "LIST_ONLY": "1"})
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def test_eval_job_covers_every_seed_run_once():
    names = post_runs()
    assert len(names) == len(set(names)) == 45
    expected = set()
    for size, seed in (("s", "1337"), ("s", "1338"), ("s", "1339"), ("xs", "1338"), ("xs", "1339"),
                       ("l", "1338"), ("l", "1339")):
        expected |= set(runs(dry(size, seed)[1]))
    assert set(names) == expected


def test_eval_job_steps():
    text = POST.read_text()
    assert "evaluate.py" in text and "--seed-base 2000" in text and "3000" not in text
    assert "--partition=gpu" in text and "v100-sxm2" in text
    assert subprocess.run(["bash", "-n", str(POST)]).returncode == 0
