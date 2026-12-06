# -*- coding: utf-8 -*-
"""미니 VLA: 손목 영상 + 문장 + 서보 상태 -> 서보 목표 6 개 x 8 주기 (행동 묶음)

    영상 96x96 ─ CNN 3 층 + FiLM (층마다 문장 벡터로 채널 조절) ─ 공간 소프트맥스 (특징 지도 -> 좌표)
    문장 글자 24 개 ─ 글자 임베딩 + GRU ─ 문장 벡터 64
    서보 6 개 (정규화) ─ 선형층 64
    -> MLP 행동 머리: 8 x 6 = 48 개의 수 (tanh, -1 ~ 1)   + 보조 머리: 지목한 물체의 위치 (x, y)

정규화: a~ = (a - c) / r  (c: 서보 범위 가운데, r: 범위 절반). 학습과 실행에서 같은 값을 쓴다.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lang

S_LO = np.array([0, 0, 0, 0, 0, 0], np.float32)
S_HI = np.array([180, 180, 180, 180, 270, 180], np.float32)
C, R = (S_LO + S_HI) / 2, (S_HI - S_LO) / 2
XY_C, XY_R = np.array([200.0, 0.0], np.float32), np.array([60.0, 120.0], np.float32)   # 물체 위치 (mm) 정규화


def normalize(a):
    return (np.asarray(a, np.float32) - C) / R


def denormalize(a):
    return np.asarray(a, np.float32) * R + C


class FiLM(nn.Module):
    def __init__(self, lang_dim, channels):
        super().__init__()
        self.fc = nn.Linear(lang_dim, channels * 2)

    def forward(self, x, l):
        gamma, beta = self.fc(l).chunk(2, dim=1)
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class SpatialSoftmax(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        p = F.softmax(x.view(b, c, -1), dim=2).view(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        x = (p.sum(2) * xs).sum(2)                        # 가로 좌표의 기댓값
        y = (p.sum(3) * ys).sum(2)                        # 세로 좌표의 기댓값
        return torch.cat([x, y], dim=1)                   # (B, 2C)


class MiniVLA(nn.Module):
    def __init__(self, vocab_size, chunk=8, act_dim=6, ch=32, lang_dim=64, use_lang=True):
        super().__init__()
        self.chunk, self.act_dim, self.use_lang = chunk, act_dim, use_lang
        self.embed = nn.Embedding(vocab_size, 32, padding_idx=lang.PAD)
        self.gru = nn.GRU(32, lang_dim, batch_first=True)
        # 96 -> 48 -> 24 -> 24 (특징 지도 24 x 24: 12 x 12 는 너무 거칠어 위치가 4 cm 씩 틀렸다)
        # 첫 층은 16 채널: CPU 학습 시간을 절반 이하로 (노트북에 GPU 가 없다)
        chs = [ch // 2, ch, ch]
        self.convs = nn.ModuleList([nn.Conv2d(3, chs[0], 5, 2, 2), nn.Conv2d(chs[0], chs[1], 3, 2, 1),
                                    nn.Conv2d(chs[1], chs[2], 3, 1, 1)])
        self.films = nn.ModuleList([FiLM(lang_dim, c) for c in chs])
        self.keypoints = nn.Conv2d(ch, ch, 1)
        self.pool = SpatialSoftmax()
        self.state = nn.Linear(act_dim, 64)
        z = 2 * ch + 64 + lang_dim
        self.head = nn.Sequential(nn.Linear(z, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                  nn.Linear(512, chunk * act_dim))
        self.where = nn.Sequential(nn.Linear(2 * ch + lang_dim, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, image, tokens, state, with_aux=False):
        _, h = self.gru(self.embed(tokens))
        l = h[-1]                                         # 문장 벡터 (B, 64)
        if not self.use_lang:
            l = torch.zeros_like(l)                       # 언어를 끊은 비교 실험용
        x = image
        for conv, film in zip(self.convs, self.films):
            x = F.relu(film(conv(x), l))                  # 영상 특징에 언어를 주입
        v = self.pool(self.keypoints(x))                  # (B, 64) 특징점 좌표
        z = torch.cat([v, self.state(state), l], dim=1)
        act = torch.tanh(self.head(z)).view(-1, self.chunk, self.act_dim)
        if with_aux:                                      # 학습 때만: 물체 위치도 함께 낸다
            return act, self.where(torch.cat([v, l], dim=1))
        return act


def to_tensor_images(images_u8, device="cpu"):
    """(B, 96, 96, 3) uint8 -> (B, 3, 96, 96) float 0 ~ 1"""
    x = torch.as_tensor(np.array(images_u8, np.uint8, copy=True), device=device)   # 읽기 전용 배열(JPEG 해독)도 받는다
    return (x.permute(0, 3, 1, 2).float() / 255.0).contiguous(memory_format=torch.channels_last)


class Policy(object):
    """학습한 가중치를 불러 행동 묶음을 내는 정책 (eval_policy · policy_server 가 쓴다)"""

    def __init__(self, path, device="cpu", use_lang=True):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.vocab, self.chunk = ck["vocab"], ck["chunk"]
        self.model = MiniVLA(len(self.vocab), chunk=self.chunk, use_lang=use_lang).to(device)
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(memory_format=torch.channels_last)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def act(self, image, state, text):
        """image (96, 96, 3) uint8, state 서보 6 개 (deg), text 명령 -> (K, 6) 서보 목표 (deg)"""
        x = to_tensor_images(image[None], self.device)
        tk = torch.as_tensor(lang.tokenize(text, self.vocab)[None], device=self.device)
        s = torch.as_tensor(normalize(state)[None], device=self.device)
        a = self.model(x, tk, s)[0].cpu().numpy()
        return denormalize(a)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = MiniVLA(len(lang.build_vocab()))
    print("파라미터 %d 개 (%.1f MB)" % (count_params(m), count_params(m) * 4 / 1e6))
    out, xy = m(torch.zeros(2, 3, 96, 96), torch.zeros(2, lang.MAX_LEN, dtype=torch.long), torch.zeros(2, 6), True)
    print("출력", tuple(out.shape), "보조", tuple(xy.shape))
