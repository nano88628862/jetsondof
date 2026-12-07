# -*- coding: utf-8 -*-
"""촘촘한 ArUco 캘리브레이션 보드 (A4 가로) - 배치 정의 + PDF 생성

왜: 손목 카메라는 LOOK 자세에서 바닥을 가로 약 135 mm 만 본다. 예전 시트의 마커 4 개(156 x 173 mm 간격)는
    한 화면에 들어오지 않고, 서보 한계 때문에 카메라를 더 높일 수도 없다.
    -> 마커 48 개를 33 mm 간격으로 깔아 두고, 화면에 보이는 마커의 모서리 전부로 H 를 구한다.

놓는 법 : A4 가로로 100 % (실제 크기) 인쇄. 아래쪽 긴 변을 로봇 쪽으로,
          그 변이 베이스 회전축에서 정면 100 mm, 좌우 가운데가 y = 0 이 되게 놓는다.
          인쇄 후 눈금 막대가 정확히 100 mm 인지 자로 확인할 것.
좌표    : 베이스 기준 mm (x 정면, y 왼쪽).  마커 id = ID0 + 행 * COLS + 열

PDF 만들기 (PC):  python calib_board.py            -> calib_board_A4.pdf, calib_board_A4.png
"""
import numpy as np

DICT_NAME = "DICT_4X4_100"   # 예전 시트(DICT_4X4_50, id 0~3)와 id 가 겹치지 않게 50 번부터 쓴다
ID0 = 50
MARK = 20.0                  # 마커 검은 사각형 한 변 (mm)
PITCH = 33.0                 # 마커 중심 간격 (mm)
ROWS, COLS = 6, 8            # 행: x 방향 (로봇에서 멀어짐), 열: y 방향
X_EDGE = 100.0               # 시트 아래 변(로봇 쪽)의 x (mm)
X_FIRST = 118.0              # 첫 행 마커 중심 x (mm)
PAGE_W, PAGE_H = 297.0, 210.0   # A4 가로 (mm). 가로 = y 방향, 세로 = x 방향


def marker_center(mid):
    k = mid - ID0
    r, c = divmod(k, COLS)
    x = X_FIRST + PITCH * r
    y = PITCH * ((COLS - 1) / 2.0 - c)       # 왼쪽 열이 +y
    return x, y


def board_corners():
    """{id: 4x2 배열}  ArUco 모서리 순서(영상에서 마커의 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래)의 베이스 좌표.
    보드를 똑바로(로봇 쪽 변이 아래) 보면 '위' = +x, '왼쪽' = +y"""
    h = MARK / 2.0
    out = {}
    for k in range(ROWS * COLS):
        mid = ID0 + k
        x, y = marker_center(mid)
        out[mid] = np.array([[x + h, y + h], [x + h, y - h], [x - h, y - h], [x - h, y + h]], np.float32)
    return out


CORNERS = board_corners()


def _page_mm(x, y):
    """베이스 (x, y) -> 종이 위 (왼쪽에서 mm, 위에서 mm)"""
    return PAGE_W / 2.0 - y, PAGE_H - (x - X_EDGE)


def make_pdf(path="calib_board_A4.pdf", dpi=300):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    s = dpi / 25.4
    W, H = int(round(PAGE_W * s)), int(round(PAGE_H * s))
    page = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("malgun.ttf", int(2.8 * s))
        small = ImageFont.truetype("malgun.ttf", int(2.4 * s))
    except IOError:
        font = small = ImageFont.load_default()
    ar = cv2.aruco
    dic = ar.getPredefinedDictionary(getattr(ar, DICT_NAME))
    side = int(round(MARK * s))
    for mid in CORNERS:
        img = ar.generateImageMarker(dic, mid, side) if hasattr(ar, "generateImageMarker") else ar.drawMarker(dic, mid, side)
        x, y = marker_center(mid)
        px, py = _page_mm(x, y)
        page.paste(Image.fromarray(img), (int(round((px - MARK / 2) * s)), int(round((py - MARK / 2) * s))))
        dr.text(((px - MARK / 2) * s, (py + MARK / 2 + 0.6) * s), "%d (%g,%g)" % (mid, x, y), 140, small)
    # 위 띠: 안내 문구 + 100 mm 눈금 막대 (인쇄 배율 확인용).  아래 변 가운데 눈금 = y 0
    yt = 5.0
    dr.text((8 * s, yt * s), "아래 변을 로봇 쪽으로, 베이스 회전축에서 정면 %.0f mm (가운데 눈금 = y 0) · "
            "좌표 (x 정면, y 왼쪽) mm · 100%% 인쇄" % X_EDGE, 0, font)
    x0, x1 = PAGE_W - 8 - 100, PAGE_W - 8
    dr.rectangle([x0 * s, (yt + 3.0) * s, x1 * s, (yt + 4.2) * s], fill=0)
    for t in range(0, 101, 10):
        dr.line([(x0 + t) * s, (yt + 1.6) * s, (x0 + t) * s, (yt + 3.0) * s], fill=0, width=int(0.25 * s))
    dr.text(((x0 + 42) * s, (yt - 0.6) * s), "100 mm", 0, small)
    dr.line([(PAGE_W / 2) * s, PAGE_H * s, (PAGE_W / 2) * s, (PAGE_H - 4) * s], fill=0, width=int(0.5 * s))
    page.save(path, "PDF", resolution=dpi)
    page.convert("RGB").resize((W // 4, H // 4)).save(path.replace(".pdf", ".png"))
    print("저장:", path, "(%d 개 마커, id %d~%d)" % (len(CORNERS), ID0, ID0 + len(CORNERS) - 1))


if __name__ == "__main__":
    make_pdf()
