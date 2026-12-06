# -*- coding: utf-8 -*-
"""행동 복제 (Behavior Cloning) 학습: 손실 한 줄이 전부다

    python train_bc.py --data demo_2000.npz --out mini_vla.pt --epochs 60
    python train_bc.py --data demo_2000.npz --out mini_vla.pt --epochs 20 --episodes 300   # CPU 로 먼저 짧게

loss = L1(예측 행동 묶음, 시연 행동 묶음) + 0.5 * L1(예측 물체 위치, 실제 물체 위치)   <- 보조 손실
  - 보조 손실이 없으면 '물체는 맞게 고르지만 자주 빗나간다' (다시 학습할 때마다 성공률이 크게 흔들림)
  - 증강은 밝기만: 손목 카메라에서는 화면 위치가 곧 물체 위치다. 밀거나 뒤집으면 안 된다
  - 상태에 잡음 (누적 오차 대비)
에피소드 단위로 학습 / 검증을 나눈다 (같은 에피소드의 프레임이 양쪽에 섞이지 않게).
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import lang
from mini_vla import XY_C, XY_R, MiniVLA, count_params, normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="demo_2000.npz")
    ap.add_argument("--out", default="mini_vla.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=8, help="행동 묶음 길이 K")
    ap.add_argument("--episodes", type=int, default=0, help="앞의 이만큼만 쓴다 (0 = 전부). 시연 수 실험용")
    ap.add_argument("--aux", type=float, default=0.5, help="보조 손실 가중치 (0 = 끔)")
    ap.add_argument("--no-lang", action="store_true", help="언어 입력을 끊은 비교 실험")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    D = np.load(a.data)
    epi, texts = D["episode"], D["text"]
    n = int(np.searchsorted(epi, a.episodes)) if a.episodes else len(epi)   # 에피소드 순서대로 저장돼 있다
    image = D["image"]                                                # 영상은 1.8 GB (2,000 회). 복사하지 않고 앞부분만 쓴다
    if n < len(image):
        image = np.ascontiguousarray(image[:n])
    state, action, target, epi = D["state"][:n], D["action"][:n], D["target"][:n], epi[:n]
    del D
    N, n_ep = len(epi), int(epi.max()) + 1
    print("데이터 %s: 에피소드 %d, 프레임 %d (%.0f s), 장치 %s" % (a.data, n_ep, N, time.time() - t0, dev))

    # 행동 묶음: t 부터 K 주기의 행동. 에피소드 끝을 넘으면 마지막 행동을 되풀이한다
    last = np.zeros(N, np.int64)
    for e in range(n_ep):
        idx = np.where(epi == e)[0]
        last[idx] = idx[-1]
    idx = np.minimum(np.arange(N)[:, None] + np.arange(a.chunk)[None, :], last[:, None])
    chunks = normalize(action)[idx]                                   # (N, K, 6)

    vocab = lang.build_vocab()
    tok_ep = np.stack([lang.tokenize(t, vocab) for t in texts[:n_ep]])
    tokens = tok_ep[epi]
    tnorm = (target - XY_C) / XY_R                                    # 잡기 전 프레임만 값이 있다 (나머지는 NaN)

    rng = np.random.default_rng(a.seed)
    val_ep = set(rng.choice(n_ep, max(1, int(n_ep * a.val)), replace=False).tolist())
    is_val = np.array([e in val_ep for e in epi])
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]

    X = torch.from_numpy(image)                                       # uint8 그대로 (메모리 절약)
    S = torch.from_numpy(normalize(state))
    Y = torch.from_numpy(chunks)
    TK = torch.from_numpy(tokens)
    TG = torch.from_numpy(tnorm.astype(np.float32))

    def batch_of(i, train):
        x = X[i].to(dev).permute(0, 3, 1, 2).float() / 255.0
        if train:                                                     # 밝기만 증강
            x = (x * torch.empty(len(i), 1, 1, 1, device=dev).uniform_(0.8, 1.2)).clamp(0, 1)
        x = x.contiguous(memory_format=torch.channels_last)          # CPU 합성곱이 2 배 이상 빠르다
        return x, TK[i].to(dev), S[i].to(dev), Y[i].to(dev), TG[i].to(dev)

    model = MiniVLA(len(vocab), chunk=a.chunk, use_lang=not a.no_lang).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    print("모델 파라미터 %d 개, 학습 프레임 %d / 검증 %d, 묶음 K = %d, 보조 손실 %g"
          % (count_params(model), len(tr), len(va), a.chunk, a.aux))

    best = 1e9
    for e in range(a.epochs):
        model.train()
        perm = tr[np.random.permutation(len(tr))]
        tl, nb = 0.0, 0
        for k in range(0, len(perm), a.batch):
            i = torch.from_numpy(perm[k:k + a.batch])
            x, tk, s, y, tg = batch_of(i, True)
            s = s + 0.01 * torch.randn_like(s)                        # 상태에 잡음 (누적 오차 대비)
            pred, xy = model(x, tk, s, with_aux=True)
            loss = F.l1_loss(pred, y)                                 # 행동 복제 손실 (L1)
            m = ~torch.isnan(tg[:, 0])                                # 물체가 작업대에 있는 프레임만
            if a.aux and m.any():
                loss = loss + a.aux * F.l1_loss(xy[m], tg[m])         # 보조 손실
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl, nb = tl + loss.item(), nb + 1
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for k in range(0, len(va), 512):
                i = torch.from_numpy(va[k:k + 512])
                x, tk, s, y, _ = batch_of(i, False)
                vl += F.l1_loss(model(x, tk, s), y, reduction="sum").item()
                vn += y.numel()
        vl /= max(1, vn)
        mark = ""
        if vl < best:
            best, mark = vl, " *"
            torch.save({"model": model.state_dict(), "vocab": vocab, "chunk": a.chunk, "use_lang": not a.no_lang,
                        "val_l1": vl, "episodes": n_ep, "epochs": e + 1}, a.out)
        print("epoch %3d  학습 %.4f  검증 %.4f (서보 약 %.2f 도)  %.0f s%s"
              % (e + 1, tl / nb, vl, vl * 90, time.time() - t0, mark), flush=True)
    print("저장 %s (검증 L1 최소 %.4f)" % (a.out, best))


if __name__ == "__main__":
    main()
