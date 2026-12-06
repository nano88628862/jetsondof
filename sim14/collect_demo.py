# -*- coding: utf-8 -*-
"""스크립트 전문가의 시연 수집: 12주차의 IK 가 선생님이 된다

    python collect_demo.py --episodes 2000 --out demo_2000.npz

에피소드 하나 = 명령 하나 ("탁구공을 왼쪽 박스에 넣어줘") 를 처음부터 끝까지 수행한 기록.
주기(0.2 s)마다 (손목 영상, 서보 상태, 행동 = 지금 구간의 목표 서보 6 개, 잡기 전 물체 위치) 를 남긴다.
실패한 시연(IK 가 닿지 않는 배치 등)은 저장하지 않는다.
"""
import argparse
import multiprocessing
import os
import time

import numpy as np

import dofbot_kin as K
import lang
from sim_env import BOX, DONE, DROP_Z, GRIP_CLOSE, GRIP_OPEN, DofbotSim

OBJECTS = ("pingpong", "eraser", "wood_cube")


def servo_for(x, y, z):
    q, _ = K.ik_search(x, y, z)
    if q is None:
        return None
    return K.q_to_servo(q + [0.0])


def expert_waypoints(env, obj, box, end=DONE):
    x, y, _ = env.pos[obj]
    zg = env.z_grasp(obj)
    bx, by = BOX[box]
    up, down = servo_for(x, y, zg + 60), servo_for(x, y, zg)
    drop = servo_for(bx, by, DROP_Z)
    if up is None or down is None or drop is None:
        return None
    return [(up, GRIP_OPEN), (down, GRIP_OPEN), (down, GRIP_CLOSE), (up, GRIP_CLOSE),
            (drop, GRIP_CLOSE), (drop, GRIP_OPEN), (end[:5], GRIP_OPEN)]


def run_expert(env, obj, box, max_steps=70, end=DONE):
    frames, obs = [], env.observe()
    wps = expert_waypoints(env, obj, box, end)
    if wps is None:
        return frames, False
    k, idle = 0, 0
    env.target = obj
    while len(frames) < max_steps and idle < 3:
        goal = np.array(list(wps[k][0]) + [wps[k][1]], float)
        if np.abs(goal - env.servo).max() < 0.5:          # 경유점 도착 -> 다음 경유점
            if k < len(wps) - 1:
                k += 1
                continue
            idle += 1                                     # 끝난 뒤 3 주기는 그대로 머문다
        target = env.pos[obj][:2] if k <= 1 else (np.nan, np.nan)   # 잡기 전까지만 물체 위치를 남긴다
        frames.append({"image": obs["image"], "state": obs["state"], "action": goal.copy(), "target": target})
        obs = env.step(goal)
    return frames, env.where[obj] == box


def collect(job):
    """작업자 하나: episodes 개를 수집해 배열로 돌려준다 (프로세스마다 렌더러가 따로 있어 병렬로 빨라진다)"""
    wid, episodes, seed = job
    rng = np.random.default_rng(seed)
    env = DofbotSim(objects=OBJECTS, seed=seed)
    images, states, actions, targets, epi, texts, tasks = [], [], [], [], [], [], []
    for e in range(episodes):
        env.reset()
        obj = OBJECTS[rng.integers(len(OBJECTS))]
        box = ("left", "right")[rng.integers(2)]
        text = lang.make_text(obj, box, rng)
        frames, ok = run_expert(env, obj, box)
        if not ok:
            continue                                      # 실패한 시연은 학습에서 뺀다
        ep = len(texts)
        texts.append(text)
        tasks.append("%s>%s" % (obj, box))
        for f in frames:
            images.append(f["image"])
            states.append(f["state"])
            actions.append(f["action"])
            targets.append(f["target"])
            epi.append(ep)
        if wid == 0 and (e + 1) % 100 == 0:
            print("  작업자 0: %d / %d" % (e + 1, episodes), flush=True)
    env.close()
    return dict(image=np.array(images, np.uint8).reshape(-1, 96, 96, 3), state=np.array(states, np.float32),
                action=np.array(actions, np.float32), target=np.array(targets, np.float32).reshape(-1, 2),
                episode=np.array(epi, np.int32), text=texts, task=tasks, tried=episodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--out", default="demo_2000.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    t0 = time.time()
    w = max(1, min(a.workers, a.episodes))
    jobs = [(i, a.episodes // w + (1 if i < a.episodes % w else 0), a.seed * 1000 + i) for i in range(w)]
    if w == 1:
        parts = [collect(jobs[0])]
    else:
        with multiprocessing.Pool(w) as pool:
            parts = pool.map(collect, jobs)
    off, texts, tasks = 0, [], []
    for p in parts:                                       # 에피소드 번호를 이어 붙인다
        p["episode"] = p["episode"] + off
        off += len(p["text"])
        texts += p["text"]
        tasks += p["task"]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    np.savez_compressed(a.out, image=cat("image"), state=cat("state"), action=cat("action"), target=cat("target"),
                        episode=cat("episode"), text=np.array(texts), task=np.array(tasks))
    n = sum(len(p["state"]) for p in parts)
    print("저장 %s: 에피소드 %d (전문가 성공 %d / %d), 프레임 %d (평균 %.0f 주기), 작업자 %d, %.0f s, %.0f MB"
          % (a.out, len(texts), len(texts), a.episodes, n, n / max(1, len(texts)), w, time.time() - t0,
             os.path.getsize(a.out) / 1e6))


if __name__ == "__main__":
    main()
