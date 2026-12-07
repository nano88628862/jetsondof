# -*- coding: utf-8 -*-
"""카메라로 보이고 팔로 잡을 수 있는 책상 범위 -> A4 배치 지도 PDF (zone_map_A4.pdf)

1 쪽: A4 가로 100 % 인쇄용. calib_board_A4.pdf 와 같은 자리
      (아래 변이 베이스 회전축에서 정면 100 mm, 가운데 눈금 = y 0) 에 놓고 물체 놓을 자리를 표시한다.
2 쪽: 현재 카메라 화면(calib_frame.png)에 같은 영역을 겹친 그림 + 클래스별 범위 표

판정
  보임    : 물체 중간 높이(h/2)의 가로 단면 (폭 x 폭) 네 귀퉁이가 화면 안 (가장자리 MARGIN_PX).
            이 안에 있으면 YOLO bbox 가 잘리지 않아 bbox 중심 = 물체 중심 (위치 오차가 작다)
  잡힘    : homography_move.plan_pick (클래스별 grasp_params.json 값) 의 손가락 끝 위치와
            들어 올린 위치가 dofbot_arm 작업 영역 안이고 IK 해가 있다
  권장    : 그 그룹의 모든 클래스가 '보임 + 잡힘'

실행 (PC, Pillow 필요.  Jetson 과 같은 dofbot_kin / view_planner / H.npy / grasp_params.json 이 있는 폴더에서)
    python make_zone_map.py                 -> zone_map_A4.pdf, zone_map_p1.png, zone_map_p2.png
"""
from __future__ import print_function

import contextlib
import io
import math
import os
import sys
import types

import cv2
import numpy as np

import calib_board as B
import dofbot_arm as A
import homography_move as M

IMG_W, IMG_H = 640, 480
MARGIN_PX = 4
STEP = 1.0                   # 격자 간격 (mm)
# 물체 실제 크기 (mm): 위에서 본 최대 폭, 높이.  보임 판정에만 쓴다 (튜닝용 h 와 별개)
SIZE = {
    "table tennis ball": (40, 40), "cube": (30, 30), "battery": (50, 14), "eraser": (45, 12),
    "defective item:ball": (45, 40),
    "paper cup": (55, 56), "Vita 500": (52, 128),
    "defective item:cup": (65, 50), "defective item:vita": (52, 128),
}
GROUPS = [
    ("낮은 물체", "탁구공 · 큐브 · 배터리 · 지우개 · 찌그러진 공",
     ["table tennis ball", "cube", "battery", "eraser", "defective item:ball"], (60, 170, 90)),
    ("종이컵", "종이컵 · 찌그러진 컵", ["paper cup", "defective item:cup"], (230, 130, 20)),
    ("비타500", "비타500 · 라벨 없는 비타 (키 128 mm)", ["Vita 500", "defective item:vita"], (200, 40, 150)),
]


def load_setup():
    H = np.load("H.npy")
    a = types.SimpleNamespace(**{"cli_" + k: None for k in M.PARAM_KEYS})
    a.store, _ = M.load_params("grasp_params.json")
    return H, np.linalg.inv(H), M.look_cam(A), a


def pixel_of(Hi, cam, x, y, h):
    """높이 h 인 점 (x, y) 이 찍히는 픽셀 (calib_homography.pix2base 의 역)"""
    k = (cam[2] - h) / cam[2]
    gx, gy = cam[0] + (x - cam[0]) / k, cam[1] + (y - cam[1]) / k
    p = Hi.dot([gx, gy, 1.0])
    return p[0] / p[2], p[1] / p[2]


def in_img(u, v, m=MARGIN_PX):
    return m <= u <= IMG_W - m and m <= v <= IMG_H - m


def reachable(x, y, z):
    ws = A.WORKSPACE
    if not (ws["x"][0] <= x <= ws["x"][1] and ws["y"][0] <= y <= ws["y"][1] and ws["z"][0] <= z <= ws["z"][1]):
        return False
    return M.find_pitch(A, x, y, z) is not None


def can_grasp(x, y, p):
    with contextlib.redirect_stdout(io.StringIO()):
        pl = M.plan_pick(A, x, y, p)
    if pl is None:
        return False
    tx, ty, tz, _ = pl
    return reachable(tx, ty, tz) and reachable(tx, ty, tz + p["lift"])


def compute(H, Hi, cam, a, xs, ys):
    vis, grasp = {}, {}
    for lab, (w, h) in SIZE.items():
        p = M.params_for(lab, a)
        r, zc = w / 2.0, h / 2.0
        V = np.zeros((len(xs), len(ys)), bool)
        G = np.zeros_like(V)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                V[i, j] = all(in_img(*pixel_of(Hi, cam, x + dx, y + dy, zc)) for dx in (-r, r) for dy in (-r, r))
                if V[i, j]:
                    G[i, j] = can_grasp(x, y, p)
        vis[lab], grasp[lab] = V, G
    ground = np.array([[in_img(*pixel_of(Hi, cam, x, y, 0.0), m=0) for y in ys] for x in xs])
    # 팔이 닿는 한계 (낮은 물체 기준, 화면과 무관하게) - 조금 성기게
    p = M.params_for("table tennis ball", a)
    reach = np.array([[can_grasp(x, y, p) for y in ys[::4]] for x in xs[::4]])
    return vis, grasp, ground, reach


def stats(mask, xs, ys):
    if not mask.any():
        return None
    ii, jj = np.where(mask)
    return xs[ii.min()], xs[ii.max()], ys[jj.min()], ys[jj.max()], mask.sum() * STEP * STEP / 100.0


# ================================================================ 그리기
def font(size_px, bold=False):
    from PIL import ImageFont
    for name in (("malgunbd.ttf" if bold else "malgun.ttf"), "NanumGothic.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size_px)
        except IOError:
            continue
    return ImageFont.load_default()


def mask_contours(mask, xs, ys, to_xy):
    """격자 마스크 -> 외곽선 목록 (각 점은 to_xy(x_mm, y_mm) 좌표)"""
    m = mask.astype(np.uint8) * 255
    m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    res = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = res[0] if len(res) == 2 else res[1]
    out = []
    for c in cs:
        pts = []
        for (jx, iy) in c.reshape(-1, 2):           # 열 = y 축, 행 = x 축 (테두리 1 칸)
            i, j = iy - 1, jx - 1
            x = xs[0] + i * STEP
            y = ys[0] + j * STEP
            pts.append(to_xy(x, y))
        if len(pts) >= 3:
            out.append(pts)
    return out


def page1(vis, grasp, ground, reach, xs, ys, dpi=300):
    from PIL import Image, ImageDraw
    s = dpi / 25.4
    W, Hh = int(round(B.PAGE_W * s)), int(round(B.PAGE_H * s))
    img = Image.new("RGB", (W, Hh), (255, 255, 255))
    over = Image.new("RGBA", (W, Hh), (0, 0, 0, 0))
    dr, do = ImageDraw.Draw(img), ImageDraw.Draw(over)

    def P(x, y):                                     # 베이스 mm -> 종이 픽셀
        px, py = B._page_mm(x, y)
        return px * s, py * s

    # 20 mm 격자 + 좌표
    f_s, f_m, f_b, f_t = font(int(2.3 * s)), font(int(2.9 * s)), font(int(3.2 * s), True), font(int(4.2 * s), True)
    for x in range(100, 311, 20):
        dr.line([P(x, 148.5), P(x, -148.5)], fill=(225, 225, 225), width=int(0.2 * s))
        if x % 40 == 0:
            dr.text((P(x, 148.5)[0] + 1.0 * s, P(x, 148.5)[1] - 3.2 * s), "x=%d" % x, (150, 150, 150), f_s)
    for y in range(-140, 141, 20):
        dr.line([P(100, y), P(310, y)], fill=(225, 225, 225), width=int(0.2 * s))
        if y % 40 == 0:
            dr.text((P(292, y)[0] + 0.6 * s, P(292, y)[1]), "y=%d" % y, (150, 150, 150), f_s)
    dr.line([P(100, 0), P(310, 0)], fill=(170, 170, 170), width=int(0.35 * s))

    # 팔이 닿지 않는 곳: 빨간 빗금
    no = ~reach
    xs4, ys4 = xs[::4], ys[::4]
    for i, x in enumerate(xs4):
        for j, y in enumerate(ys4):
            if no[i, j]:
                x0, y0 = P(x - 2, y + 2)
                x1, y1 = P(x + 2, y - 2)
                do.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=(220, 60, 60, 35))
    # 카메라가 보는 책상 범위
    for pts in mask_contours(ground, xs, ys, P):
        do.polygon(pts, fill=(80, 130, 230, 28))
        dr.line(pts + [pts[0]], fill=(60, 110, 220), width=int(0.5 * s))
    # 그룹별 권장 영역
    for name, desc, labs, col in GROUPS:
        both = np.logical_and.reduce([vis[l] & grasp[l] for l in labs])
        for pts in mask_contours(both, xs, ys, P):
            do.polygon(pts, fill=col + (70,))
            dr.line(pts + [pts[0]], fill=col, width=int(0.7 * s))
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    dr = ImageDraw.Draw(img)
    for name, desc, labs, col in GROUPS:            # 외곽선을 반투명 위에 다시
        both = np.logical_and.reduce([vis[l] & grasp[l] for l in labs])
        for pts in mask_contours(both, xs, ys, P):
            dr.line(pts + [pts[0]], fill=col, width=int(0.7 * s))

    # 제목 · 범례 (위 띠)
    yt = 4.0
    dr.text((8 * s, yt * s), "물체 놓을 자리 (현재 LOOK 화면 · H.npy · grasp_params.json 기준)", (20, 20, 20), f_t)
    dr.text((8 * s, (yt + 5.6) * s), "아래 변을 로봇 쪽으로: 베이스 회전축에서 정면 100 mm, 가운데 눈금 = y 0 (보드와 같은 자리) · 100% 인쇄",
            (60, 60, 60), f_m)
    lx, ly = 8.0, 192.0
    items = [((60, 110, 220), 28, "카메라가 보는 책상 범위 (바닥 기준)")]
    items += [(col, 70, "%s 권장 영역: %s" % (name, desc)) for name, desc, _, col in GROUPS]
    for k, (col, alpha, text) in enumerate(items):
        x0 = lx + (k % 2) * 140.0
        y0 = ly + (k // 2) * 6.0
        fill = tuple(int(255 - (255 - c) * alpha / 100.0) for c in col)
        dr.rectangle([x0 * s, y0 * s, (x0 + 6) * s, (y0 + 3.6) * s], fill=fill, outline=col, width=int(0.5 * s))
        dr.text(((x0 + 8) * s, (y0 - 0.3) * s), text, (30, 30, 30), f_m)
    k = len(items)
    x0, y0 = lx + (k % 2) * 140.0, ly + (k // 2) * 6.0
    dr.rectangle([x0 * s, y0 * s, (x0 + 6) * s, (y0 + 3.6) * s], fill=(248, 220, 220), outline=(220, 60, 60))
    dr.text(((x0 + 8) * s, (y0 - 0.3) * s), "팔이 닿지 않는 곳 (베이스 바로 앞 · 너무 먼 곳)", (30, 30, 30), f_m)
    # 로봇 쪽 표시 + 100 mm 막대
    cx, cy = P(100, 0)
    dr.polygon([(cx, cy), (cx - 3 * s, cy - 5 * s), (cx + 3 * s, cy - 5 * s)], fill=(40, 40, 40))
    dr.text((cx + 4 * s, cy - 5.5 * s), "로봇 (베이스 회전축은 이 변에서 100 mm 아래)", (40, 40, 40), f_s)
    x0 = B.PAGE_W - 8 - 100
    dr.rectangle([x0 * s, 12.5 * s, (x0 + 100) * s, 13.5 * s], fill=(0, 0, 0))
    for t in range(0, 101, 10):
        dr.line([(x0 + t) * s, 11.3 * s, (x0 + t) * s, 12.5 * s], fill=(0, 0, 0), width=int(0.25 * s))
    dr.text(((x0 + 100) * s - 16 * s, 13.8 * s), "100 mm (자로 확인)", (0, 0, 0), f_s)
    return img


def page2(vis, grasp, ground, xs, ys, Hi, cam, rows, dpi=300):
    from PIL import Image, ImageDraw
    s = dpi / 25.4
    W, Hh = int(round(B.PAGE_W * s)), int(round(B.PAGE_H * s))
    img = Image.new("RGB", (W, Hh), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_m, f_b, f_t, f_s = font(int(3.0 * s)), font(int(3.2 * s), True), font(int(4.2 * s), True), font(int(2.6 * s))
    dr.text((8 * s, 6 * s), "현재 카메라 화면에 겹친 영역 (책상 바닥 기준으로 그림)", (20, 20, 20), f_t)
    # 카메라 영상 + 영역 (바닥 z = 0 으로 투영)
    frame = cv2.imread("calib_frame.png")
    if frame is None:
        frame = np.full((IMG_H, IMG_W, 3), 230, np.uint8)
    lay = frame.copy()

    def U(x, y):
        u, v = pixel_of(Hi, cam, x, y, 0.0)
        return int(round(u)), int(round(v))
    for name, desc, labs, col in GROUPS:
        both = np.logical_and.reduce([vis[l] & grasp[l] for l in labs])
        for pts in mask_contours(both, xs, ys, U):
            cv2.fillPoly(lay, [np.int32(pts)], col[::-1])
    frame = cv2.addWeighted(lay, 0.35, frame, 0.65, 0)
    for name, desc, labs, col in GROUPS:
        both = np.logical_and.reduce([vis[l] & grasp[l] for l in labs])
        for pts in mask_contours(both, xs, ys, U):
            cv2.polylines(frame, [np.int32(pts)], True, col[::-1], 2)
    for x in range(140, 300, 20):                   # 20 mm 격자 점 + 좌표
        for y in range(-100, 101, 20):
            u, v = U(x, y)
            if in_img(u, v, 0):
                cv2.circle(frame, (u, v), 2, (40, 40, 200), -1)
                if x % 40 == 0 and y % 40 == 0:
                    cv2.putText(frame, "%d,%d" % (x, y), (u + 3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 40, 200), 1)
    fw = 150.0
    fr = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((int(fw * s), int(fw * 0.75 * s)))
    img.paste(fr, (int(8 * s), int(14 * s)))
    dr.text((8 * s, (14 + fw * 0.75 + 1.5) * s), "칠한 곳: 물체 중심(바닥)을 두면 잡을 수 있는 곳.  빨간 점: 책상 위 20 mm 격자 (x 정면, y 왼쪽) mm",
            (60, 60, 60), f_s)
    # 클래스별 표
    tx, ty = 8 + fw + 8, 16.0
    dr.text((tx * s, ty * s), "클래스별 '보임 + 잡힘' 범위 (물체 중심 좌표, mm)", (20, 20, 20), f_b)
    ty += 7
    hdr = ["클래스", "x 범위", "y 범위", "넓이"]
    colx = [0, 44, 72, 100]
    for c, t in zip(colx, hdr):
        dr.text(((tx + c) * s, ty * s), t, (90, 90, 90), f_m)
    ty += 5.5
    for lab, st in rows:
        nm = lab.replace("defective item:", "불량:")
        cells = [nm] + (["%d ~ %d" % (st[0], st[1]), "%d ~ %d" % (st[2], st[3]), "%.0f cm²" % st[4]] if st else ["없음", "", ""])
        for c, t in zip(colx, cells):
            dr.text(((tx + c) * s, ty * s), t, (30, 30, 30), f_m)
        ty += 5.0
    ty += 3
    notes = [
        "· 범위를 좁히는 것은 카메라 화면이다. 팔은 x 100 ~ 285 mm, 좌우 ±150 mm 를 모두 잡는다.",
        "· 키 큰 물체는 렌즈(높이 약 %.0f mm)에 가까워 화면을 크게 차지한다 -> 화면 가운데 좁은 곳만 권장." % cam[2],
        "· 권장 영역 밖이라도 검출 · 집기가 될 수 있지만, 물체가 화면에서 잘리면 위치 오차가 커진다.",
        "· 흰 종이 위에서는 YOLO 검출이 잘 안 된다. 이 지도로 책상에 테이프로 자리를 표시하고 종이는 치울 것",
        "   (또는 권장 영역을 오려 내 창틀처럼 써서 나무 책상이 보이게).",
        "· 로봇 · 카메라 · LOOK 자세 · H.npy · grasp_params.json 이 바뀌면 다시 만들 것: python make_zone_map.py",
    ]
    for t in notes:
        dr.text((tx * s, ty * s), t, (50, 50, 50), f_s)
        ty += 4.6
    return img


def main():
    H, Hi, cam, a = load_setup()
    xs = np.arange(100.0, 310.0 + 1e-6, STEP)
    ys = np.arange(-148.0, 148.0 + 1e-6, STEP)
    print("계산 중 ... (격자 %d x %d)" % (len(xs), len(ys)))
    vis, grasp, ground, reach = compute(H, Hi, cam, a, xs, ys)
    rows = []
    for lab in SIZE:
        st = stats(vis[lab] & grasp[lab], xs, ys)
        rows.append((lab, st))
        print("  %-22s %s" % (lab, "x %d~%d  y %d~%d  %.0f cm2" % st if st else "없음"))
    for name, desc, labs, col in GROUPS:
        st = stats(np.logical_and.reduce([vis[l] & grasp[l] for l in labs]), xs, ys)
        print("%s 권장: %s" % (name, "x %d~%d  y %d~%d  %.0f cm2" % st if st else "없음"))
    st = stats(ground, xs, ys)
    print("카메라 바닥 범위: x %d~%d  y %d~%d  %.0f cm2" % st)
    p1 = page1(vis, grasp, ground, reach, xs, ys)
    p2 = page2(vis, grasp, ground, xs, ys, Hi, cam, rows)
    p1.save("zone_map_A4.pdf", "PDF", resolution=300, save_all=True, append_images=[p2])
    p1.resize((p1.width // 4, p1.height // 4)).save("zone_map_p1.png")
    p2.resize((p2.width // 4, p2.height // 4)).save("zone_map_p2.png")
    print("저장: zone_map_A4.pdf (2 쪽), zone_map_p1.png, zone_map_p2.png")


if __name__ == "__main__":
    main()
