"""Derin pekiştirmeli öğrenme: piksel bazlı DQN (tam evrişimli Q-ağı).

Tablo tabanlı ajanlardan farkı: elle tasarlanmış özellik ve tablo yoktur. Ağ, kameranın yükseklik
haritasını (ve robotun kendi başarısızlık hafızasını) doğrudan alır ve her piksel ile her bilek açısı
için bir Q değeri üretir:

    girdi  (C, 44, 44): yükseklik / duvar yüksekliği, duvar maskesi, başarısızlık hafızası,
                        üst üste başarısızlık sayısı (sabit kanal)
    çıktı  (A, 44, 44): Q(s, (θ_k, satır, sütun))

Bu, literatürdeki piksel bazlı Q-haritası yaklaşımıdır (Zeng vd., 2018). Öğrenme kuralı DQN'dir
(Mnih vd., 2015): deneyim tekrarı (replay buffer), hedef ağ ve Double DQN hedefi (van Hasselt vd., 2016):

    y = r + γ · max(Q_hedef(s', argmax_a' Q_çevrim(s', a')), 0)      (0: "dur" eyleminin değeri)

Tablo ajanlarıyla aynı arayüzü kullanır (act / learn / q_map / save), böylece aynı ortam, aynı ödül,
aynı eğitim döngüsü ve aynı 200 test kutusuyla karşılaştırılır. Kutu ve tutucu geometrisi dört
simetriye sahip olduğundan (yatay/dikey yansıma, köşegen), eğitim örnekleri rastgele yansıtılır
ve bilek açıları buna göre yer değiştirir (veri artırma).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .agents import BaseAgent, _to_action
from .config import AgentConfig
from .env import STOP_ACTION

try:  # torch yalnızca derin ajan için gerekir; tablo yöntemleri onsuz çalışır
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


def device_for(pref: str = "auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


N_IN = 4  # girdi kanalı sayısı


def make_qnet(n_angles: int, width: int = 64):
    """Tam evrişimli Q-ağı: genişleyen (dilated) evrişimlerle ~33 hücrelik görüş alanı, çıktı girdiyle aynı boyutta."""

    class QNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.body = nn.Sequential(
                nn.Conv2d(N_IN, w, 3, padding=1), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=8, dilation=8), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=1), nn.ReLU(),
            )
            self.head = nn.Conv2d(w, n_angles, 1)

        def forward(self, x):
            return self.head(self.body(x))

    return QNet()


# Yansımalar altında bilek açılarının yer değişimi (açılar 0°, 45°, 90°, 135°).
# Yatay ya da dikey yansıma θ → −θ (45° ↔ 135°); köşegen (transpoz) θ → 90° − θ (0° ↔ 90°).
_FLIP_PERM = [0, 3, 2, 1]
_TRANS_PERM = [2, 1, 0, 3]


class ReplayBuffer:
    """Sabit boyutlu halka tampon; durumlar float16 yükseklik + bool hafıza + sayaç olarak saklanır."""

    def __init__(self, capacity: int, shape, seed=None):
        self.cap = capacity
        H, W = shape
        self.h = np.zeros((capacity, 2, H, W), dtype=np.float16)       # [s, s'] yükseklik
        self.m = np.zeros((capacity, 2, H, W), dtype=bool)             # [s, s'] hafıza
        self.k = np.zeros((capacity, 2), dtype=np.uint8)               # [s, s'] üst üste başarısızlık
        self.a = np.zeros((capacity, 3), dtype=np.int16)               # (açı, satır, sütun)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=bool)
        self.n = 0
        self.i = 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done):
        j = self.i
        self.h[j, 0], self.m[j, 0], self.k[j, 0] = s
        if s2 is not None:
            self.h[j, 1], self.m[j, 1], self.k[j, 1] = s2
        self.a[j] = a
        self.r[j] = r
        self.done[j] = done
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch: int):
        idx = self.rng.integers(0, self.n, size=batch)
        return self.h[idx], self.m[idx], self.k[idx], self.a[idx], self.r[idx], self.done[idx]


class DQNAgent(BaseAgent):
    """Piksel bazlı DQN: Q(s, ·) = QNet(yükseklik haritası) ∈ R^(A×H×W)."""

    learns = True
    name = "dqn"

    def __init__(self, n_states: int = 0, cfg: AgentConfig | None = None, seed=None, n_angles: int = 4,
                 grid: int = 44, wall_height: float = 20.0):
        if torch is None:
            raise ImportError("Derin ajan için PyTorch gerekir: pip install torch")
        super().__init__(seed)
        self.cfg = cfg or AgentConfig(algo="dqn")
        self.A = n_angles
        self.grid = grid
        self.wall_height = wall_height
        if seed is not None:
            torch.manual_seed(int(seed))
        self.device = device_for(self.cfg.dqn_device)
        self.net = make_qnet(n_angles, self.cfg.dqn_width).to(self.device)
        self.target = make_qnet(n_angles, self.cfg.dqn_width).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.dqn_lr)
        self.buffer = ReplayBuffer(self.cfg.dqn_buffer, (grid, grid), seed)
        self.epsilon = self.cfg.eps_start
        self.td_errors: list[float] = []
        self.updates = 0
        self.env_steps = 0
        self._acts: dict[int, tuple] = {}
        self._next_id = 0
        self._wall = None

    # ------------------------------------------------------------ yardımcılar

    def set_episode(self, episode: int) -> None:
        c = self.cfg
        frac = min(1.0, episode / max(1, c.eps_decay_episodes))
        self.epsilon = c.eps_start + frac * (c.eps_end - c.eps_start)

    def begin_episode(self) -> None:
        self._acts.clear()

    @staticmethod
    def _state(feats):
        """Tampona yazılacak sıkıştırılmış durum: (yükseklik, hafıza, sayaç)."""
        raw = feats.raw
        mem = raw.get("memory")
        h = raw["height"]
        return (h.astype(np.float16),
                np.zeros(h.shape, bool) if mem is None else mem.astype(bool),
                min(int(raw.get("streak", 0)), 255))

    def _tensor(self, h, m, k):
        """(B, H, W) yükseklik, hafıza, (B,) sayaç → (B, C, H, W) ağ girdisi."""
        dev = self.device
        h = torch.as_tensor(np.asarray(h, dtype=np.float32), device=dev)
        m = torch.as_tensor(np.asarray(m, dtype=np.float32), device=dev)
        k = torch.as_tensor(np.asarray(k, dtype=np.float32), device=dev)
        wall = self._wall_t.expand_as(h)
        height = torch.where(wall > 0, torch.ones_like(h), h / self.wall_height)
        streak = (torch.clamp(k, max=4.0) / 4.0).view(-1, 1, 1).expand_as(h)
        return torch.stack([height, wall, m, streak], dim=1)

    def _ensure_wall(self, feats):
        if self._wall is None:
            self._wall = feats.raw["wall_mask"].astype(np.float32)
            self._wall_t = torch.as_tensor(self._wall, device=self.device)
            self._valid = torch.as_tensor(feats.valid, device=self.device)

    @torch.no_grad() if torch is not None else (lambda f: f)
    def q_values(self, feats) -> np.ndarray:
        """(A, H, W) Q değerleri; geçersiz eylemler −inf."""
        self._ensure_wall(feats)
        h, m, k = self._state(feats)
        self.net.eval()
        q = self.net(self._tensor(h[None], m[None], [k]))[0]
        q = torch.where(self._valid, q, torch.full_like(q, -np.inf))
        return q.float().cpu().numpy()

    # ------------------------------------------------------------ arayüz

    def act(self, feats, explore=False):
        self._ensure_wall(feats)
        sid = self._next_id
        self._next_id += 1
        state = self._state(feats)
        idx = np.flatnonzero(feats.valid)
        if explore and self.rng.random() < self.epsilon:
            flat = int(idx[self.rng.integers(len(idx))])
        else:
            q = self.q_values(feats)
            best = float(np.max(q))
            # Durmanın değeri tam olarak bilinir (ödül 0, bölüm biter): en iyi kavrama zarar bekliyorsa dur.
            if self.allow_stop and best < self.cfg.stop_margin:
                self._acts[sid] = (state, None)
                return STOP_ACTION, sid
            flat = int(np.argmax(q))
        action = _to_action(flat, feats.valid.shape)
        self._acts[sid] = (state, (action.angle_idx, action.row, action.col))
        return action, sid

    def learn(self, sid, reward, next_feats, next_sid, terminated):
        state, a = self._acts.pop(sid, (None, None))
        if a is None:            # "dur": değeri sabit 0, öğrenilecek bir şey yok
            return
        s2 = None
        if not terminated and next_feats is not None:
            s2 = self._acts[next_sid][0] if next_sid in self._acts else self._state(next_feats)
        self.buffer.add(state, a, reward, s2, terminated or s2 is None)
        self.env_steps += 1
        c = self.cfg
        if self.buffer.n >= c.dqn_warmup and self.env_steps % c.dqn_train_every == 0:
            self._update()

    # ------------------------------------------------------------ öğrenme

    def _augment(self, h, m, a):
        """Rastgele yansıma/transpoz: haritalar ve eylem koordinatları birlikte döner, açılar yer değiştirir."""
        B = h.shape[0]
        H = h.shape[-1]
        a = a.astype(np.int64).copy()
        turn = self.A == 4      # tek açılı (vakum: yuvarlak vantuz) tutucuda yansıma açıyı değiştirmez
        for b in range(B):
            if self.rng.random() < 0.5:         # yatay yansıma
                h[b] = h[b][..., ::-1]
                m[b] = m[b][..., ::-1]
                a[b, 2] = H - 1 - a[b, 2]
                if turn:
                    a[b, 0] = _FLIP_PERM[a[b, 0]]
            if self.rng.random() < 0.5:         # dikey yansıma
                h[b] = h[b][..., ::-1, :]
                m[b] = m[b][..., ::-1, :]
                a[b, 1] = H - 1 - a[b, 1]
                if turn:
                    a[b, 0] = _FLIP_PERM[a[b, 0]]
            if self.rng.random() < 0.5:         # köşegen
                h[b] = np.swapaxes(h[b], -1, -2)
                m[b] = np.swapaxes(m[b], -1, -2)
                a[b, 1], a[b, 2] = a[b, 2], a[b, 1]
                if turn:
                    a[b, 0] = _TRANS_PERM[a[b, 0]]
        return np.ascontiguousarray(h), np.ascontiguousarray(m), a

    def _update(self):
        c = self.cfg
        h, m, k, a, r, done = self.buffer.sample(c.dqn_batch)
        h = h.astype(np.float32)
        if c.dqn_augment:
            h, m, a = self._augment(h, m, a)
        else:
            a = a.astype(np.int64)
        B = h.shape[0]
        x = self._tensor(h[:, 0], m[:, 0], k[:, 0])
        x2 = self._tensor(h[:, 1], m[:, 1], k[:, 1])
        dev = self.device
        self.net.train()
        ai = torch.as_tensor(a, device=dev)
        valid = self._valid.unsqueeze(0)
        if c.dqn_double:
            # çevrimiçi ağın s ve s' için ileri geçişi tek yığında (s' kısmı gradyan taşımaz)
            q_both = self.net(torch.cat([x, x2], dim=0))
            q_all, q_next_online = q_both[:B], q_both[B:].detach()
        else:
            q_all = self.net(x)
        q_sa = q_all[torch.arange(B, device=dev), ai[:, 0], ai[:, 1], ai[:, 2]]
        with torch.no_grad():
            q_next_t = self.target(x2)
            if c.dqn_double:
                best = torch.where(valid, q_next_online, torch.full((1,), -1e9, device=dev)).flatten(1).argmax(dim=1)
                q_next_target = q_next_t.flatten(1).gather(1, best[:, None])[:, 0]
            else:
                q_next_target = torch.where(valid, q_next_t, torch.full((1,), -1e9, device=dev)).flatten(1).max(1).values
            if self.allow_stop:
                q_next_target = torch.clamp(q_next_target, min=0.0)
            rt = torch.as_tensor(r, device=dev)
            dt = torch.as_tensor(done.astype(np.float32), device=dev)
            y = rt + c.gamma * (1.0 - dt) * q_next_target
        loss = F.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.updates % c.dqn_target_sync == 0:
            self.target.load_state_dict(self.net.state_dict())
        if self.updates % 50 == 0:
            self.td_errors.append(float((y - q_sa).abs().mean().item()))

    # ------------------------------------------------------------ görselleştirme

    def q_map(self, feats):
        q = self.q_values(feats)
        best_angle = q.argmax(axis=0)
        qmax = q.max(axis=0)
        qmax[~feats.valid.any(axis=0)] = np.nan
        return qmax, best_angle

    # ------------------------------------------------------------ kaydet / yükle

    def save(self, path: Path) -> None:
        """Ağ ağırlıkları .npz olarak (tablo ajanlarıyla aynı dosya adı: agent.npz)."""
        state = {f"w::{k}": v.detach().cpu().numpy() for k, v in self.net.state_dict().items()}
        np.savez(path, **state, updates=np.array(self.updates), env_steps=np.array(self.env_steps))

    def load_arrays(self, path: Path) -> None:
        data = np.load(path)
        sd = {k[3:]: torch.as_tensor(data[k]) for k in data.files if k.startswith("w::")}
        self.net.load_state_dict(sd)
        self.target.load_state_dict(sd)
        self.updates = int(data["updates"]) if "updates" in data.files else 0

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())
