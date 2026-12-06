# -*- coding: utf-8 -*-
"""닫힌 루프 평가: 처음 보는 배치에서 정책을 굴려 성공률을 잰다 (검증 손실이 아니라 성공률을 본다)

    python eval_policy.py --model mini_vla.pt --episodes 100
    python eval_policy.py --model mini_vla.pt --episodes 100 --text unseen     # 학습에 없던 말투
    python eval_policy.py --model mini_vla.pt --episodes 100 --text newname    # 새 이름 ("주황색 공")
    python eval_policy.py --model mini_vla.pt --episodes 100 --no-lang         # 언어 입력 차단
    python eval_policy.py --model mini_vla.pt --episodes 3 --save rollout.png  # 장면 그림 (전경 + 손목 카메라)

rollout: K 개를 받아 앞의 n_exec 개만 실행하고 다시 본다 (receding horizon)
성공: 70 주기(14 초) 안에 지목한 물체가 지목한 박스에 있다. 학습 때 쓰지 않은 난수(seed 10000~)로 배치를 만든다.
"""
import argparse
import time

import numpy as np

import lang
from mini_vla import Policy
from sim_env import DofbotSim

OBJECTS = ("pingpong", "eraser", "wood_cube")


def rollout(env, policy, text, obj, box, n_exec=4, max_steps=70, frames=None):
    obs = env.observe()
    env.target = obj
    while env.t < max_steps:
        plan = policy.act(obs["image"], obs["state"], text)
        for a in plan[:n_exec]:
            obs = env.step(a)
            if frames is not None:
                frames.append((env.view("hero", 320, 240), obs["image"]))
        if env.where[obj] == box and env.held is None and env.t >= 4:
            break
    others = [n for n in env.names if n != obj and env.where[n] != "table"]
    return env.where[obj] == box, bool(others), bool(env.touched - {obj})


def strip(frames, path, n=8):
    from PIL import Image
    pick = np.linspace(0, len(frames) - 1, n).astype(int)
    W, H = 320, 240
    canvas = Image.new("RGB", (W * n, H * 2), "white")
    for j, k in enumerate(pick):
        hero, wrist = frames[k]
        canvas.paste(Image.fromarray(hero), (j * W, 0))
        canvas.paste(Image.fromarray(wrist).resize((H, H), Image.NEAREST), (j * W + (W - H) // 2, H))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mini_vla.pt")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--n-exec", type=int, default=4, help="묶음 중 실행할 개수")
    ap.add_argument("--max-steps", type=int, default=70)
    ap.add_argument("--text", choices=("train", "unseen", "newname"), default="train")
    ap.add_argument("--no-lang", action="store_true")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--save", default=None, help="첫 에피소드의 장면 그림 (png)")
    a = ap.parse_args()
    policy = Policy(a.model, use_lang=not a.no_lang)
    env = DofbotSim(objects=OBJECTS, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    ok_n, moved_n, touch_n, t0 = 0, 0, 0, time.time()
    fails = []
    for e in range(a.episodes):
        env.reset(seed=a.seed + e)
        obj = OBJECTS[rng.integers(3)]
        box = ("left", "right")[rng.integers(2)]
        if a.text == "unseen":
            text = lang.make_text(obj, box, rng, lang.UNSEEN_TEMPLATES)
        elif a.text == "newname":
            text = lang.make_text(obj, box, rng, names=lang.NEW_NAMES)
        else:
            text = lang.make_text(obj, box, rng)
        frames = [] if (a.save and e == 0) else None
        ok, moved_other, touched = rollout(env, policy, text, obj, box, a.n_exec, a.max_steps, frames)
        ok_n += ok
        moved_n += moved_other
        touch_n += touched
        if not ok:
            fails.append("%s -> %s (%s)" % (text, env.where[obj], obj))
        if frames:
            strip(frames, a.save)
            print("저장 %s: \"%s\"" % (a.save, text))
    print("성공률 %d %%  (%d / %d)   다른 물체를 옮긴 비율 %d %%   건드린 비율 %d %%   [%s, %.0f s]"
          % (100 * ok_n / a.episodes, ok_n, a.episodes, 100 * moved_n / a.episodes, 100 * touch_n / a.episodes,
             a.text + (" / 언어 차단" if a.no_lang else ""), time.time() - t0))
    for f in fails[:5]:
        print("  실패:", f)


if __name__ == "__main__":
    main()
