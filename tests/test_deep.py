"""Derin ajan (piksel bazlı DQN) için testler. PyTorch yoksa atlanır."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from binpick import ExperimentConfig, build, load_run, make_agent, run_episode  # noqa: E402
from binpick.deep import _FLIP_PERM, _TRANS_PERM  # noqa: E402
from binpick.training import train  # noqa: E402


def small_cfg(kind="parallel_jaw"):
    cfg = ExperimentConfig()
    cfg.gripper.kind = kind
    cfg.agent.algo = "dqn"
    cfg.agent.dqn_device = "cpu"
    cfg.agent.dqn_width = 8
    cfg.agent.dqn_warmup = 4
    cfg.agent.dqn_batch = 4
    cfg.agent.dqn_buffer = 200
    return cfg


@pytest.mark.parametrize("kind", ["parallel_jaw", "vacuum"])
def test_dqn_q_map_has_one_value_per_pixel_and_angle(kind):
    cfg = small_cfg(kind)
    env, fe = build(cfg, seed=0)
    agent = make_agent("dqn", fe.n_states, cfg.agent, seed=0, fe=fe)
    feats = fe.compute(env.reset(seed=3), env.fail_map, env.fail_streak)
    q = agent.q_values(feats)
    assert q.shape == feats.valid.shape
    assert np.isinf(q[~feats.valid]).all() and np.isfinite(q[feats.valid]).all()
    qmax, best = agent.q_map(feats)
    assert qmax.shape == feats.valid.shape[1:] and best.max() < feats.valid.shape[0]


@pytest.mark.parametrize("kind", ["parallel_jaw", "vacuum"])
def test_dqn_trains_on_both_grippers(kind):
    """Veri artırma tek açılı (vakum) tutucuda da geçerli eylem üretmeli."""
    cfg = small_cfg(kind)
    agent, history, _ = train(cfg, 3, seed=0, run_dir=None, eval_every=0)
    assert agent.updates > 0
    _, _, _, a, _, _ = agent.buffer.sample(16)
    aug = agent._augment(np.zeros((16, 2, 44, 44), np.float32), np.zeros((16, 2, 44, 44), bool), a)[2]
    assert aug[:, 0].max() < agent.A


def test_dqn_learns_saves_and_loads(tmp_path):
    cfg = small_cfg()
    agent, history, _ = train(cfg, 3, seed=0, run_dir=tmp_path / "run", eval_every=0)
    assert agent.updates > 0 and agent.buffer.n > 0 and len(history) == 3
    _, loaded = load_run(tmp_path / "run", seed=0)
    env, fe = build(cfg, seed=0)
    feats = fe.compute(env.reset(seed=5), env.fail_map, env.fail_streak)
    assert np.allclose(agent.q_values(feats), loaded.q_values(feats), atol=1e-5)
    stats = run_episode(env, loaded, fe, learn=False, seed=5)
    assert stats["steps"] >= 1


def test_dqn_stops_when_every_grasp_looks_bad():
    cfg = small_cfg()
    env, fe = build(cfg, seed=0)
    agent = make_agent("dqn", fe.n_states, cfg.agent, seed=0, fe=fe)
    agent.allow_stop = True
    with torch.no_grad():
        agent.net.head.bias.fill_(-5.0)
        agent.net.head.weight.zero_()
    feats = fe.compute(env.reset(seed=1), env.fail_map, env.fail_streak)
    action, _ = agent.act(feats)
    assert action.stop


def test_augmentation_angle_permutations_are_involutions():
    """Yansıma ve köşegen iki kez uygulanınca aynı açıya dönülmeli; 0° ve 90° yansımada yerinde kalır."""
    for perm in (_FLIP_PERM, _TRANS_PERM):
        assert [perm[perm[k]] for k in range(4)] == [0, 1, 2, 3]
    assert _FLIP_PERM[0] == 0 and _FLIP_PERM[2] == 2


def test_augmentation_matches_environment_geometry():
    """Yansıtılmış kutuda yansıtılmış eylemin sonucu (duvar çarpması) değişmemeli."""
    cfg = small_cfg()
    env, fe = build(cfg, seed=0)
    env.reset(seed=0)
    n = env.shape[0]
    rng = np.random.default_rng(0)
    for _ in range(300):
        k = int(rng.integers(4))
        r, c = (int(v) for v in rng.integers(0, n, size=2))
        hit = env._wall_hit((r, c), float(env.angles[k]))
        assert hit == env._wall_hit((r, n - 1 - c), float(env.angles[_FLIP_PERM[k]]))
        assert hit == env._wall_hit((n - 1 - r, c), float(env.angles[_FLIP_PERM[k]]))
        assert hit == env._wall_hit((c, r), float(env.angles[_TRANS_PERM[k]]))
