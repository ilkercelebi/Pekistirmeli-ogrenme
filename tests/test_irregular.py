"""Rastgele şekilsiz parçalar (EnvConfig.shapes = "irregular")."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binpick import ExperimentConfig, build, make_agent, run_episode  # noqa: E402
from binpick.env import Action, Part  # noqa: E402


def irregular_env(kind="parallel_jaw", no_slip=False, seed=0, radius=None):
    cfg = ExperimentConfig()
    cfg.env.shapes = "irregular"
    if radius:
        cfg.env.blob_radius = radius
    cfg.gripper.kind = kind
    if no_slip:
        g = cfg.gripper
        g.slip_base = g.slip_misalign = g.slip_offcenter = g.slip_seal = 0.0
        cfg.env.obs_noise = 0.0
    return build(cfg, seed=seed)


def test_blobs_are_random_irregular_and_inside_bin():
    env, _ = irregular_env()
    env.reset(seed=1)
    a = [p.outline.copy() for p in env.parts]
    assert all(p.kind == "blob" for p in env.parts) and len(env.parts) >= 6
    for p in env.parts:
        assert p.mask.any() and not (p.mask & env.wall_mask).any()
        # içbükey olabilen kenar: maske, dışbükey zarfından küçük olabilir; burada en azından yuvarlak değil
        assert p.length >= p.width > 0
        # üst yüzey düz değil (eğim/tümsek), parça kendi tabanının üstünde
        assert p.surface.min() >= p.base + p.thickness - 1e-9
        assert np.allclose(env.heightmap[p.mask & (env.id_map == env.parts.index(p))],
                           p.surface[(env.id_map == env.parts.index(p))[p.mask]])
    env.reset(seed=2)
    assert not np.array_equal(a[0], env.parts[0].outline)       # her bölüm yeni şekiller
    assert any(np.ptp(p.surface) > 0.1 for p in env.parts)       # eğimli/tümsekli yüzeyler


def test_centroid_is_part_center():
    env, _ = irregular_env()
    env.reset(seed=3)
    for p in env.parts:
        rr, cc = np.nonzero(p.mask)
        assert abs(rr.mean() - p.cy) < 0.6 and abs(cc.mean() - p.cx) < 0.6


def _single(env, kind_seed=5):
    """Kutunun ortasında tek bir şekilsiz parça."""
    env.reset(seed=kind_seed)
    p = env.parts[0]
    q = Part("blob", 21.0, 21.0, 0, 0, 0, p.thickness, outline=p.outline - 0, relief=p.relief)
    env._fit_axes(q)
    env.reset(parts=[q])
    return env.parts[0]


@pytest.mark.parametrize("kind", ["parallel_jaw", "vacuum"])
def test_isolated_blob_can_be_picked_somewhere(kind):
    env, _ = irregular_env(kind, no_slip=True)
    for s in range(5, 15):
        p = _single(env, s)
        rr, cc = np.nonzero(p.mask)
        ok = False
        for r, c in zip(rr, cc):
            for k in range(len(env.angles)):
                out = env._grasp_vacuum((r, c)) if kind == "vacuum" else env._grasp_jaw((r, c), float(env.angles[k]))
                ok |= out[0] == "success"
        if ok:
            return
    pytest.fail("hiçbir şekilsiz parça alınamadı")


def test_jaw_fails_on_part_wider_than_opening():
    env, _ = irregular_env(no_slip=True, radius=(6.0, 6.5))
    for s in range(30):
        p = _single(env, s)
        if p.width > env.g.opening + 1:
            theta = p.angle + np.pi / 2           # kısa eksen boyunca bile sığmıyor
            k = int(np.argmin(np.abs((env.angles - theta + np.pi / 2) % np.pi - np.pi / 2)))
            _, _, _, _, info = env.step(Action(k, int(round(p.cy)), int(round(p.cx))))
            assert info["code"] in ("too_wide", "empty")
            return
    pytest.skip("açıklıktan geniş parça üretilmedi")


@pytest.mark.parametrize("kind", ["parallel_jaw", "vacuum"])
def test_baselines_and_dqn_run_on_irregular_parts(kind):
    env, fe = irregular_env(kind)
    h = [run_episode(env, make_agent("heuristic", fe.n_states, seed=0), fe, learn=False, seed=10 + i) for i in range(3)]
    assert np.mean([r["success_rate"] for r in h]) > 0.3
    pytest.importorskip("torch")
    cfg = ExperimentConfig()
    cfg.env.shapes = "irregular"
    cfg.gripper.kind = kind
    a = cfg.agent
    a.algo, a.dqn_device, a.dqn_width, a.dqn_warmup, a.dqn_batch, a.dqn_buffer = "dqn", "cpu", 8, 4, 4, 200
    env, fe = build(cfg, seed=0)
    agent = make_agent("dqn", fe.n_states, cfg.agent, seed=0, fe=fe)
    r = run_episode(env, agent, fe, learn=True, seed=1)
    assert r["steps"] > 0
