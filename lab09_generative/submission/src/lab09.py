"""Lab 9 — GANs and Diffusion Models: learning to sample, not to classify.

Machine Learning Project (53744-01), Fall 2026.

Fill in every TODO block. Do NOT rename functions or change their
signatures/return types — automated (public + hidden) tests call them directly.
The three small MLPs (GenNet, DiscNet, DenoiseNet) are PROVIDED and fixed;
your job is the training steps, the diffusion math, and the experiment.
Run:      python src/lab09.py
Self-check: python -m pytest tests/ -q
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Fill in your information (used in results.json) ----
STUDENT_ID = "20231879"   # TODO: your student id, e.g. "20261234"
STUDENT_NAME = "LeeJeongyeon"     # TODO: your name in Korean or roman letters — "홍길동" / "HongGildong"

SEED = 42  # fixed for the whole course — DO NOT CHANGE
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "lab09_ring.npz"

# ---- Fixed experiment constants — DO NOT CHANGE (tests check them) ----
Z_DIM = 2          # GAN latent dimension
T_DIFF = 100       # diffusion steps, t in {0, ..., T_DIFF-1}
BETA_MIN = 1e-4    # linear beta schedule start (beta_0)
BETA_MAX = 0.2     # linear beta schedule end (beta_{T-1})
BATCH = 128        # minibatch size for BOTH models
GAN_STEPS = 5000   # alternating D/G updates
DDPM_STEPS = 6000  # denoiser updates
LR_GAN = 1e-3      # Adam lr for G and D (default betas)
LR_DDPM = 1e-3     # Adam lr for the denoiser (default betas)
N_GEN = 2000       # samples drawn from each trained model for evaluation
LOG_EVERY = 100    # loss-curve recording interval
HQ_RADIUS = 0.25       # a sample is "high quality" iff dist to nearest mode <= this
MODE_SHARE_MIN = 0.03  # a mode is "covered" iff its sample share >= this


def set_seed(seed: int = SEED) -> None:
    """DO NOT MODIFY. Full determinism on CPU: numpy + torch seeds, single
    thread, and deterministic kernels only."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def load_data(path: str | Path) -> dict:
    """DO NOT MODIFY. Loads the 8-Gaussian ring:
    samples (2000, 2) float32 — the training set, 250 points per mode;
    mode_centers (8, 2) float32 — the true mode centers, FOR EVALUATION ONLY
    (never use them in training — hidden tests catch that);
    radius, sigma — scalars describing the ring."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


class GenNet(nn.Module):
    """DO NOT MODIFY. GAN generator: latent z (B, Z_DIM) -> sample (B, 2)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(Z_DIM, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DiscNet(nn.Module):
    """DO NOT MODIFY. GAN discriminator: sample (B, 2) -> logit (B,).
    Returns RAW logits — pair it with binary_cross_entropy_with_logits."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DenoiseNet(nn.Module):
    """DO NOT MODIFY. Diffusion denoiser: (x_t (B, 2), t (B,) int64) ->
    predicted noise epsilon_hat (B, 2). The timestep enters as five fixed
    Fourier features of t / (T_DIFF - 1)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 5, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s = t.to(torch.float32) / (T_DIFF - 1)
        emb = torch.stack([s,
                           torch.sin(2 * torch.pi * s), torch.cos(2 * torch.pi * s),
                           torch.sin(4 * torch.pi * s), torch.cos(4 * torch.pi * s)],
                          dim=1)
        return self.net(torch.cat([x, emb], dim=1))


def mode_stats(samples: np.ndarray, centers: np.ndarray) -> tuple[int, float, list]:
    """DO NOT MODIFY. Evaluation helper: nearest-mode assignment.

    Args:
        samples: (N, 2) generated (or real) points.
        centers: (K, 2) true mode centers (evaluation only).

    For each sample, find the nearest center (Euclidean). Then:
      shares[k]  = fraction of samples assigned to center k
      coverage   = number of modes with shares[k] >= MODE_SHARE_MIN
      hq_frac    = fraction of samples whose distance to their nearest
                   center is <= HQ_RADIUS

    Returns (coverage: int, hq_frac: float, shares: list of K floats),
    hq_frac and shares rounded to 4 decimals.
    """
    samples = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    d = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    dmin = d.min(axis=1)
    shares = np.bincount(nearest, minlength=len(centers)) / len(samples)
    coverage = int((shares >= MODE_SHARE_MIN).sum())
    hq_frac = float(round((dmin <= HQ_RADIUS).mean(), 4))
    return coverage, hq_frac, [float(round(s, 4)) for s in shares]


# ================== TODO (Task 1): one alternating GAN step ==================
def gan_step(G: nn.Module, D: nn.Module,
             optG: torch.optim.Optimizer, optD: torch.optim.Optimizer,
             real_batch: torch.Tensor, rng_noise: torch.Generator
             ) -> tuple[float, float]:
    """One alternating GAN update: discriminator first, then generator.

    Args:
        G, D: GenNet and DiscNet (any modules with those interfaces).
        optG, optD: optimizers over G's and D's parameters respectively.
        real_batch: (B, 2) float32 real samples.
        rng_noise: an injected torch.Generator — the ONLY source of
            randomness here. Never call torch.randn without it.

    Steps (exactly — the tests reproduce them number for number):
        1. B = real_batch.shape[0]. Zero BOTH optimizers' gradients FIRST:
           optD.zero_grad(); optG.zero_grad().
        2. Discriminator step:
           z_d = torch.randn(B, Z_DIM, generator=rng_noise)
           fake = G(z_d).detach()   # DETACH: the D step must not build
                                    # gradients into G — without detach,
                                    # G's .grad is polluted and step 3
                                    # applies a corrupted update.
           d_loss = F.binary_cross_entropy_with_logits(D(real_batch), ones(B))
                  + F.binary_cross_entropy_with_logits(D(fake), zeros(B))
           (each term is a mean over the batch; real label 1, fake label 0)
           d_loss.backward(); optD.step().
        3. Generator step (NON-SATURATING loss):
           z_g = torch.randn(B, Z_DIM, generator=rng_noise)   # a FRESH draw
           g_loss = F.binary_cross_entropy_with_logits(D(G(z_g)), ones(B))
           i.e. maximize log D(G(z)) — NOT the saturating form
           -log(1 - D(G(z))), which has vanishing gradients when D wins.
           g_loss.backward(); optG.step().
        4. Return (float(d_loss.item()), float(g_loss.item())).
    """
    # raise NotImplementedError

    # 1. real_batch.shape[0]으로 배치 크기 B 확인
    B = real_batch.shape[0]

    # 2. optD.zero_grad() 이후 optG.zero_grad() 호출로 두 optimizer의 gradient 초기화
    optD.zero_grad()
    optG.zero_grad()

    # 3. torch.randn(B, Z_DIM, generator=rng_noise)로 D 학습용 z_d 생성
    z_d = torch.randn(B, Z_DIM, generator=rng_noise)

    # 4. G(z_d).detach()로 D 학습용 fake 생성
    #    D 손실의 gradient가 G로 전달되는 것을 차단
    fake = G(z_d).detach()

    # 5. D(real_batch)와 D(fake)로 실제 데이터와 가짜 데이터의 logit 계산
    real_logits = D(real_batch)
    fake_logits = D(fake)

    # 6. 실제 데이터의 정답을 torch.ones_like(real_logits)로 생성
    real_labels = torch.ones_like(real_logits)

    # 7. 가짜 데이터의 정답을 torch.zeros_like(fake_logits)로 생성
    fake_labels = torch.zeros_like(fake_logits)

    # 8. F.binary_cross_entropy_with_logits로 실제 BCE와 가짜 BCE 계산
    #    별도 sigmoid 적용 없이 raw logit 사용
    real_bce = F.binary_cross_entropy_with_logits(real_logits, real_labels)
    fake_bce = F.binary_cross_entropy_with_logits(fake_logits, fake_labels)

    # 9. 두 BCE의 합으로 d_loss 계산
    #    합을 다시 2로 나누지 않고 그대로 사용
    d_loss = real_bce + fake_bce

    # 10. d_loss.backward() 이후 optD.step() 호출로 D 갱신
    d_loss.backward()
    optD.step()

    # 11. torch.randn(B, Z_DIM, generator=rng_noise)로 새로운 z_g 생성
    #     D 학습에서 사용한 z_d 재사용 금지
    z_g = torch.randn(B, Z_DIM, generator=rng_noise)

    # 12. D(G(z_g))로 G 학습용 logit 계산
    #     G까지 gradient가 전달되도록 detach 없이 계산
    g_logits = D(G(z_g))

    # 13. torch.ones_like(g_logits)로 G 학습의 정답 생성
    g_labels = torch.ones_like(g_logits)

    # 14. F.binary_cross_entropy_with_logits로 g_loss 계산
    #     가짜 데이터를 진짜로 판정하도록 유도하는 non-saturating loss 사용
    g_loss = F.binary_cross_entropy_with_logits(g_logits, g_labels)

    # 15. g_loss.backward() 이후 optG.step() 호출로 G 갱신
    #     해당 단계에서 optD.step() 추가 호출 금지
    g_loss.backward()
    optG.step()

    # 16. float(d_loss.item())와 float(g_loss.item())를 tuple로 반환
    return float(d_loss.item()), float(g_loss.item())


# ============================ END TODO (Task 1) ==============================


# ============ TODO (Task 2): forward noising (closed form) ===================
def make_schedule(T: int, beta_min: float, beta_max: float
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The linear beta schedule and its cumulative products.

    Indexing convention (fixed): t runs over {0, 1, ..., T-1}. All three
    returned tensors have length exactly T — do NOT prepend an extra 1.

        beta     = torch.linspace(beta_min, beta_max, T)   # beta[0]=beta_min,
                                                           # beta[T-1]=beta_max
        alpha    = 1 - beta
        alphabar = torch.cumprod(alpha, dim=0)             # alphabar[t] =
                                                           # alpha[0]*...*alpha[t]
    So alphabar[0] == alpha[0] == 1 - beta_min (NOT 1.0).

    Returns:
        (beta, alpha, alphabar) — three float32 tensors of shape (T,).
    """
    # raise NotImplementedError

    # 1. torch.linspace(beta_min, beta_max, T, dtype=torch.float32)로 beta 생성
    beta = torch.linspace(beta_min, beta_max, T, dtype=torch.float32)

    # 2. 1.0 - beta로 alpha 계산
    alpha = 1.0 - beta

    # 3. torch.cumprod(alpha, dim=0)으로 alphabar 계산
    alphabar = torch.cumprod(alpha, dim=0)

    # 4. 세 tensor의 shape를 모두 (T,)로 유지
    #    alphabar 앞에 별도의 1 추가 금지
    #    alphabar[0]은 1이 아닌 1 - beta_min
    assert beta.shape == (T,)
    assert alpha.shape == (T,)
    assert alphabar.shape == (T,)

    # 5. beta, alpha, alphabar 순서의 tuple 반환
    return beta, alpha, alphabar


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor,
             alphabar: torch.Tensor) -> torch.Tensor:
    """Forward noising in closed form: jump from x_0 straight to x_t.

        x_t = sqrt(alphabar[t]) * x_0 + sqrt(1 - alphabar[t]) * noise

    Args:
        x0: (B, 2) clean samples.
        t: (B,) int64 timesteps, each in {0, ..., T-1}.
        noise: (B, 2) standard-normal noise (provided by the caller — this
            function draws nothing itself).
        alphabar: (T,) cumulative products from make_schedule. Use
            alphabar[t], the CUMULATIVE product, not alpha[t]; per-sample
            gather, e.g. alphabar[t].unsqueeze(1) to broadcast over xy.

    Returns:
        x_t: (B, 2) float32.
    """
    # raise NotImplementedError

    # 1. alphabar[t]로 각 샘플의 timestep에 해당하는 누적곱 선택
    a_bar = alphabar[t]

    # 2. unsqueeze(1)로 선택된 값의 shape를 (B,)에서 (B, 1)로 변환
    #    x와 y 좌표에 동일한 계수가 적용되도록 broadcasting 준비
    a_bar = a_bar.unsqueeze(1)

    # 3. torch.sqrt(a_bar) * x0로 원본 신호 부분 계산
    x_orig = torch.sqrt(a_bar) * x0

    # 4. torch.sqrt(1.0 - a_bar) * noise로 잡음 부분 계산
    x_noise = torch.sqrt(1.0 - a_bar) * noise

    # 5. 원본 신호 부분과 잡음 부분을 더한 (B, 2) tensor 반환
    return x_orig + x_noise

# ============================ END TODO (Task 2) ==============================


# ============ TODO (Task 3): DDPM training loss and sampling =================
def ddpm_train_loss(model: nn.Module, x0_batch: torch.Tensor,
                    t_batch: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """The epsilon-prediction objective (DDPM "simple" loss).

    Steps (exactly):
        1. (beta, alpha, alphabar) = make_schedule(T_DIFF, BETA_MIN, BETA_MAX).
        2. x_t = q_sample(x0_batch, t_batch, noise, alphabar).
        3. eps_hat = model(x_t, t_batch).
        4. Return F.mse_loss(eps_hat, noise) — the mean squared error between
           the PREDICTED noise and the noise that was actually mixed in.
           (Predicting x_0 is a different parameterization — not this spec.)

    Returns:
        A scalar tensor (keep the graph — the caller backpropagates it).
    """
    # raise NotImplementedError

    # 1. make_schedule(T_DIFF, BETA_MIN, BETA_MAX)로 확산 스케줄 생성
    beta, alpha, alphabar = make_schedule(T_DIFF, BETA_MIN, BETA_MAX)

    # 2. q_sample(x0_batch, t_batch, noise, alphabar)로 x_t 생성
    x_t = q_sample(x0_batch, t_batch, noise, alphabar)

    # 3. model(x_t, t_batch)로 예측 잡음 eps_hat 계산
    eps_hat = model(x_t, t_batch)

    # 4. F.mse_loss(eps_hat, noise)로 예측 잡음과 실제 잡음 사이의 MSE 계산
    #    기본 mean reduction으로 전체 배치와 좌표에 대한 평균 사용
    loss = F.mse_loss(eps_hat, noise)

    # 5. 계산 그래프가 연결된 scalar tensor 상태로 손실 반환
    #    item(), float(), detach() 적용 금지
    #    optimizer 갱신과 backward는 호출하는 함수에서 수행
    return loss


def ddpm_sample(model: nn.Module, n: int, rng: torch.Generator) -> torch.Tensor:
    """Ancestral sampling: run the learned reverse chain from pure noise.

    Steps (exactly):
        1. (beta, alpha, alphabar) = make_schedule(T_DIFF, BETA_MIN, BETA_MAX).
        2. model.eval(); everything below inside torch.no_grad().
        3. x = torch.randn(n, 2, generator=rng)          # x_{T-1} ~ N(0, I)
        4. For t = T_DIFF-1 down to 0:
             tt = torch.full((n,), t, dtype=torch.int64)
             eps_hat = model(x, tt)
             mean = (x - beta[t] / sqrt(1 - alphabar[t]) * eps_hat)
                    / sqrt(alpha[t])                      # posterior mean
             if t > 0:
                 x = mean + sqrt(beta[t]) * torch.randn(n, 2, generator=rng)
                 (sigma_t = sqrt(beta_t) — the fixed-variance choice)
             else:
                 x = mean                                 # NO noise at t == 0
        5. Return x, shape (n, 2).

    The rng is the only randomness: 1 initial draw + (T_DIFF - 1) step draws,
    in exactly that order (tests reproduce the trajectory).
    """
    # raise NotImplementedError

    # 1. make_schedule(T_DIFF, BETA_MIN, BETA_MAX)로 확산 스케줄 생성
    beta, alpha, alphabar = make_schedule(T_DIFF, BETA_MIN, BETA_MAX)

    # 2. model.eval() 호출로 평가 모드 전환
    model.eval()

    # 3. torch.no_grad() 블록 내부에서 전체 샘플링 수행
    with torch.no_grad():

        # 4. torch.randn(n, 2, generator=rng)로 초기 잡음 x 생성
        x = torch.randn(n, 2, generator=rng)

        # 5. range(T_DIFF - 1, -1, -1)로 timestep 역순 반복
        #    T_DIFF - 1부터 0까지 총 T_DIFF번 반복
        for t in range(T_DIFF - 1, -1, -1):

            # 6. torch.full((n,), t, dtype=torch.int64)로 timestep tensor tt 생성
            tt = torch.full((n,), t, dtype=torch.int64)

            # 7. model(x, tt)로 현재 timestep의 예측 잡음 eps_hat 계산
            eps_hat = model(x, tt)

            # 8. 아래 식으로 역방향 평균 mean 계산
            #    mean = (x - beta[t] / torch.sqrt(1.0 - alphabar[t]) * eps_hat)
            #           / torch.sqrt(alpha[t])
            mean = (x - beta[t] / torch.sqrt(1.0 - alphabar[t]) * eps_hat) / torch.sqrt(alpha[t])

    # 9. t > 0인 경우에만 torch.randn(n, 2, generator=rng)로 새로운 잡음 생성

            # 10. t > 0인 경우 mean + torch.sqrt(beta[t]) * noise로 x 갱신
            #     잡음 표준편차는 명세에 따라 sqrt(beta[t]) 사용
            if t > 0:
                x = mean + torch.sqrt(beta[t]) * torch.randn(n, 2, generator=rng)
            # 11. t == 0인 경우 추가 난수 생성 없이 mean으로 x 갱신
            # 난수 생성 후 0을 곱하는 방식도 사용 금지
            else:
                x = mean

        # 12. 반복 종료 후 shape가 (n, 2)인 최종 x 반환
        return x

# ============================ END TODO (Task 3) ==============================


# ==================== TODO (Task 4): experiment ==============================
def run_experiment(data: dict, rng: torch.Generator,
                   gan_steps: int = GAN_STEPS, ddpm_steps: int = DDPM_STEPS,
                   n_gen: int = N_GEN, out: dict | None = None) -> dict:
    """Train the GAN and the DDPM on the same ring, then compare them by
    mode coverage, sample quality, and sampling wall-clock. Feeds results.json.

    Args:
        data: dict from load_data — uses data["samples"] for TRAINING and
            data["mode_centers"] for EVALUATION ONLY (mode_stats). Training
            must never read mode_centers — hidden tests catch that.
        rng: an injected torch.Generator — the only source of randomness for
            batch selection, GAN noise, diffusion timesteps/noise, and
            sampling. Draw order is fixed by the steps below.
        gan_steps, ddpm_steps, n_gen: budget overrides (tests use small ones;
            main() uses the defaults).
        out: optional dict; if given, store the generated samples and curves
            in it for the notebook (keys "samples_gan", "samples_ddpm",
            "gan_d_curve", "gan_g_curve", "ddpm_curve").

    Steps (exactly):
        1. set_seed(SEED) FIRST — it fixes the three networks' initial
           weights. Then x = torch.as_tensor(data["samples"],
           dtype=torch.float32).
        2. Build, in this order: G = GenNet(); D = DiscNet();
           denoise = DenoiseNet();
           optG = torch.optim.Adam(G.parameters(), lr=LR_GAN);
           optD = torch.optim.Adam(D.parameters(), lr=LR_GAN);
           optE = torch.optim.Adam(denoise.parameters(), lr=LR_DDPM)
           (plain Adam, default betas, for all three).
        3. GAN training, gan_steps iterations. Per iteration:
           idx = torch.randint(0, len(x), (BATCH,), generator=rng);
           (d_loss, g_loss) = gan_step(G, D, optG, optD, x[idx], rng).
           After every LOG_EVERY-th iteration (i.e. when (step+1) % LOG_EVERY
           == 0) append round(d_loss, 4) / round(g_loss, 4) to the curves.
        4. DDPM training, ddpm_steps iterations. Per iteration, draw in this
           order: idx = torch.randint(0, len(x), (BATCH,), generator=rng);
           t_batch = torch.randint(0, T_DIFF, (BATCH,), generator=rng);
           noise = torch.randn(BATCH, 2, generator=rng);
           loss = ddpm_train_loss(denoise, x[idx], t_batch, noise);
           optE.zero_grad(); loss.backward(); optE.step().
           Record round(loss.item(), 4) on the same LOG_EVERY grid.
        5. Sampling, GAN first (time each with time.perf_counter):
           G.eval(); with torch.no_grad():
             z = torch.randn(n_gen, Z_DIM, generator=rng); s_gan = G(z).
           s_ddpm = ddpm_sample(denoise, n_gen, rng).
        6. Metrics: mode_stats(s.numpy(), data["mode_centers"]) for each.

    Returns dict (plain Python ints/floats, floats rounded to 4 decimals;
    the two *_sample_seconds are wall-clock and legitimately vary — every
    OTHER value must be byte-identical across runs):
        {"n_train": int, "n_gen": int,
         "coverage_gan": int, "coverage_ddpm": int,
         "hq_gan": float, "hq_ddpm": float,
         "gan_mode_shares": [8 floats], "ddpm_mode_shares": [8 floats],
         "d_loss_final": float, "g_loss_final": float,
         "ddpm_loss_final": float,
         "gan_d_curve": [...], "gan_g_curve": [...], "ddpm_curve": [...],
         "gan_sample_seconds": float, "ddpm_sample_seconds": float}
    """
    # raise NotImplementedError

    # 1. 함수의 첫 실행문으로 set_seed(SEED) 호출
    #    모델 초기 가중치의 재현성 확보
    set_seed(SEED)

    # 2. torch.as_tensor(data["samples"], dtype=torch.float32)로 학습 tensor x 생성
    x = torch.as_tensor(data["samples"], dtype=torch.float32)

    # 3. G = GenNet(), D = DiscNet(), denoise = DenoiseNet() 순서로 모델 생성
    #    모델 생성 순서 유지
    G = GenNet()
    D = DiscNet()
    denoise = DenoiseNet()

    # 4. G.parameters()와 LR_GAN으로 Adam optimizer optG 생성
    optG = torch.optim.Adam(G.parameters(), lr=LR_GAN)

    # 5. D.parameters()와 LR_GAN으로 Adam optimizer optD 생성
    optD = torch.optim.Adam(D.parameters(), lr=LR_GAN)

    # 6. denoise.parameters()와 LR_DDPM으로 Adam optimizer optE 생성
    #    세 optimizer 모두 별도의 betas 지정 없이 Adam 기본값 사용
    optE = torch.optim.Adam(denoise.parameters(), lr=LR_DDPM)

    # 7. gan_d_curve, gan_g_curve, ddpm_curve를 빈 리스트로 초기화
    gan_d_curve = []
    gan_g_curve = []
    ddpm_curve = []

    # 8. range(gan_steps)로 GAN 학습 반복
    #    고정 상수 GAN_STEPS 대신 전달받은 gan_steps 사용
    for step in range(gan_steps):

    # 9. GAN 반복마다 torch.randint(0, len(x), (BATCH,), generator=rng)로 idx 생성
        idx = torch.randint(0, len(x), (BATCH,), generator=rng)

        # 10. gan_step(G, D, optG, optD, x[idx], rng)로 D와 G 갱신
        #     반환된 d_loss와 g_loss 저장
        d_loss, g_loss = gan_step(G, D, optG, optD, x[idx], rng)

        # 11. (step + 1) % LOG_EVERY == 0인 경우 GAN 손실 기록
        #     round(d_loss, 4)를 gan_d_curve에 추가
        #     round(g_loss, 4)를 gan_g_curve에 추가
        if (step + 1) % LOG_EVERY == 0:
            gan_d_curve.append(round(d_loss, 4))
            gan_g_curve.append(round(g_loss, 4))

    # 12. range(ddpm_steps)로 DDPM 학습 반복
    #     고정 상수 DDPM_STEPS 대신 전달받은 ddpm_steps 사용
    for step in range(ddpm_steps):

        # 13. DDPM 반복마다 배치 인덱스를 가장 먼저 추출
        #     torch.randint(0, len(x), (BATCH,), generator=rng) 사용
        idx = torch.randint(0, len(x), (BATCH,), generator=rng)

        # 14. 배치 인덱스 추출 다음 timestep 추출
        #     torch.randint(0, T_DIFF, (BATCH,), generator=rng) 사용
        t_batch = torch.randint(0, T_DIFF, (BATCH,), generator=rng)

        # 15. timestep 추출 다음 학습용 잡음 추출
        #     torch.randn(BATCH, 2, generator=rng) 사용
        noise = torch.randn(BATCH, 2, generator=rng)

        # 16. ddpm_train_loss(denoise, x[idx], t_batch, noise)로 loss 계산
        loss = ddpm_train_loss(denoise, x[idx], t_batch, noise)

        # 17. optE.zero_grad(), loss.backward(), optE.step() 순서로 denoiser 갱신
        optE.zero_grad()
        loss.backward()
        optE.step()

        # 18. (step + 1) % LOG_EVERY == 0인 경우 DDPM 손실 기록
        #     round(loss.item(), 4)를 ddpm_curve에 추가
        if (step + 1) % LOG_EVERY == 0:
            ddpm_curve.append(round(loss.item(), 4))

    # 19. time.perf_counter()로 GAN 샘플링 시작 시각 기록
    gan_sample_start = time.perf_counter()

    # 20. G.eval() 호출 후 torch.no_grad() 내부에서 GAN 샘플 생성
    #     torch.randn(n_gen, Z_DIM, generator=rng)로 z 생성
    #     G(z)로 s_gan 생성
    G.eval()
    with torch.no_grad():
        z = torch.randn(n_gen, Z_DIM, generator=rng)
        s_gan = G(z)

    # 21. 종료 시각과 시작 시각의 차이로 gan_sample_seconds 계산
    gan_sample_seconds = time.perf_counter() - gan_sample_start

    # 22. time.perf_counter()로 DDPM 샘플링 시작 시각 기록
    ddpm_sample_start = time.perf_counter()

    # 23. ddpm_sample(denoise, n_gen, rng)로 s_ddpm 생성
    #     GAN 샘플링 이후 DDPM 샘플링 수행
    s_ddpm = ddpm_sample(denoise, n_gen, rng)

    # 24. 종료 시각과 시작 시각의 차이로 ddpm_sample_seconds 계산
    ddpm_sample_seconds = time.perf_counter() - ddpm_sample_start

    # 25. s_gan.numpy()와 s_ddpm.numpy()로 생성 샘플을 NumPy 배열로 변환
    samples_gan = s_gan.numpy()
    samples_ddpm = s_ddpm.numpy()

    # 26. 학습과 샘플 생성 완료 후 평가 용도로만 data["mode_centers"] 접근
    #     학습 중 중심 사용과 생성 샘플의 중심 방향 보정 금지
    mode_centers = data["mode_centers"]

    # 27. mode_stats(samples_gan, data["mode_centers"])로 GAN 평가
    #     coverage_gan, hq_gan, gan_mode_shares 저장
    coverage_gan, hq_gan, gan_mode_shares = mode_stats(samples_gan, mode_centers)

    # 28. mode_stats(samples_ddpm, data["mode_centers"])로 DDPM 평가
    #     coverage_ddpm, hq_ddpm, ddpm_mode_shares 저장
    coverage_ddpm, hq_ddpm, ddpm_mode_shares = mode_stats(samples_ddpm, mode_centers)

    if out is not None:
        # 29. out is not None인 경우 노트북용 결과 저장
        #     빈 dictionary도 처리하도록 if out 대신 if out is not None 사용

        # 30. out["samples_gan"]과 out["samples_ddpm"]에 생성 샘플 배열 저장
        out["samples_gan"] = samples_gan
        out["samples_ddpm"] = samples_ddpm

        # 31. out["gan_d_curve"], out["gan_g_curve"], out["ddpm_curve"]에 곡선 저장
        out["gan_d_curve"] = gan_d_curve
        out["gan_g_curve"] = gan_g_curve
        out["ddpm_curve"] = ddpm_curve

    # 32. 마지막 실제 iteration의 손실을 최종 손실로 사용
    #     기록 간격의 배수가 아닌 예산에도 대응하도록 curve[-1] 의존 방지
    d_loss_final = round(d_loss, 4)
    g_loss_final = round(g_loss, 4)
    ddpm_loss_final = round(loss.item(), 4)

    # 33. 결과 dictionary의 n_train과 n_gen 구성
    #     n_train에는 len(x), n_gen에는 전달받은 n_gen 사용
    results = {
        "n_train": len(x),
        "n_gen": n_gen,
    }

    # 34. 결과 dictionary의 평가 지표 구성
    #     coverage_gan, coverage_ddpm, hq_gan, hq_ddpm
    #     gan_mode_shares, ddpm_mode_shares
    results.update({
        "coverage_gan": coverage_gan,
        "coverage_ddpm": coverage_ddpm,
        "hq_gan": hq_gan,
        "hq_ddpm": hq_ddpm,
        "gan_mode_shares": gan_mode_shares,
        "ddpm_mode_shares": ddpm_mode_shares,
    })

    # 35. 결과 dictionary의 최종 손실 구성
    #     d_loss_final에는 round(d_loss, 4)
    #     g_loss_final에는 round(g_loss, 4)
    #     ddpm_loss_final에는 round(loss.item(), 4)
    results.update({
        "d_loss_final": d_loss_final,
        "g_loss_final": g_loss_final,
        "ddpm_loss_final": ddpm_loss_final,
    })

    # 36. 결과 dictionary의 손실 곡선 구성
    #     gan_d_curve, gan_g_curve, ddpm_curve
    results.update({
        "gan_d_curve": gan_d_curve,
        "gan_g_curve": gan_g_curve,
        "ddpm_curve": ddpm_curve,
    })

    # 37. 결과 dictionary의 샘플링 시간 구성
    #     gan_sample_seconds와 ddpm_sample_seconds를 소수점 4자리로 반올림
    results.update({
        "gan_sample_seconds": round(gan_sample_seconds, 4),
        "ddpm_sample_seconds": round(ddpm_sample_seconds, 4),
    })

    # 38. 명세의 17개 key로 구성된 dictionary 반환
    #     생성 샘플 배열은 metrics에 추가하지 않고 out에만 저장
    #     results.json 저장은 제공된 main()에서 수행
    return results

# ============================ END TODO (Task 4) ==============================


def main() -> dict:
    """DO NOT MODIFY. Writes results.json with the course-wide schema."""
    set_seed()
    t0 = time.time()
    data = load_data(DATA_PATH)
    rng = torch.Generator().manual_seed(SEED)
    metrics = run_experiment(data, rng)
    results = {
        "lab": "lab09",
        "student_id": STUDENT_ID,
        "name": STUDENT_NAME,
        "seed": SEED,
        "metrics": metrics,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out = Path(__file__).resolve().parent.parent / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
