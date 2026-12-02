#!/usr/bin/env python3
"""Build a two-page evidence-led project brief from measured results."""

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
W, H = A4
NAVY = colors.HexColor("#14283E")
TEAL = colors.HexColor("#007F80")
GRAY = colors.HexColor("#526172")
LIGHT = colors.HexColor("#EDF3F6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "output/pdf/GOLEM_portfolio.pdf")
    args = ap.parse_args()
    r = json.loads(args.summary.read_text())
    pdfmetrics.registerFont(TTFont("Korean", "/System/Library/Fonts/Supplemental/AppleGothic.ttf"))
    pdfmetrics.registerFont(
        TTFont("LatinBold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(args.out), pagesize=A4)
    c.setTitle("GOLEM - Character Geometry and Robot Walking Adaptation")
    c.setAuthor("GOLEM Project")

    def text(txt, x, y, size=10, color=NAVY, width=W - 84, leading=None):
        style = ParagraphStyle(
            "body",
            fontName="Korean",
            fontSize=size,
            leading=leading or size * 1.55,
            textColor=color,
            wordWrap="CJK",
        )
        p = Paragraph(txt, style)
        _, height = p.wrap(width, 1000)
        p.drawOn(c, x, y - height)
        return y - height

    def footer(page):
        c.setStrokeColor(colors.HexColor("#D7E0E7"))
        c.line(42, 40, W - 42, 40)
        text("GOLEM  |  2026.12.02  |  Simulation prototype  |  Microduck CAD: CC BY-NC-SA 4.0", 42, 31, 8, GRAY)
        c.setFont("Korean", 9)
        c.drawRightString(W - 42, 20, str(page))

    c.setFillColor(TEAL)
    c.rect(0, H - 12, W, 12, fill=1, stroke=0)
    text("ROBOT LEARNING / CHARACTER EMBODIMENT", 42, H - 39, 9, TEAL)
    c.setFillColor(NAVY)
    c.setFont("LatinBold", 38)
    c.drawString(42, H - 101, "GOLEM")
    text("캐릭터의 형상을 보행 로봇의 제약 안으로", 42, H - 116, 18)
    text(
        "이미지로 생성한 골렘을 Microduck의 14개 관절에 맞추고, 달라진 질량·관성에 보행 정책을 적응시키는 프로젝트입니다.",
        42,
        H - 154,
        10.5,
    )
    y = H - 208
    cards = [
        ("14 DOF", "원본 모터·관절 축 유지"),
        (f"{r['mass_kg'] * 1000:.0f} g", "추정 질량 / 실측 전"),
        (r["training_label"], "GPU PPO 추가 학습"),
    ]
    for i, (value, label) in enumerate(cards):
        x = 42 + i * 174
        c.setFillColor(LIGHT)
        c.roundRect(x, y - 54, 163, 54, 5, fill=1, stroke=0)
        text(value, x + 10, y - 7, 15, TEAL, width=145)
        text(label, x + 10, y - 31, 8.5, GRAY, width=145)
    image = ROOT / r["comparison_image"]
    c.drawImage(
        str(image),
        42,
        246,
        width=511,
        height=325,
        preserveAspectRatio=True,
        anchor="c",
        mask="auto",
    )
    text(
        "동일 시점·시점각에서 본 원본과 캐릭터 형상. 아래 행은 텍스처를 제거해 실제 형상 변화를 보여줍니다.",
        42,
        239,
        8.5,
        GRAY,
    )
    text("프로젝트 구현 범위", 42, 198, 14, TEAL)
    text(
        "01  부위별 형상 맞춤, 중공화와 모터·관절 움직임을 고려한 절삭<br/>"
        "02  외장 교체에 따른 질량·관성 및 외부 충돌 모델 구성<br/>"
        "03  공식 정책의 정규화를 보존한 PPO 적응, 고정 명령 평가와 실패 분석",
        42,
        170,
        10.5,
    )
    text(
        "지원 범위: Stone Golem 1종 + Microduck 골격. 부위 매핑은 수동 설정이며 임의 이미지를 자동으로 제작 가능한 로봇으로 바꾸는 완성 제품은 아닙니다.",
        42,
        99,
        9,
        GRAY,
    )
    footer(1)
    c.showPage()

    text("학습 결과를 실제 이동으로 확인", 42, H - 43, 21)
    text(
        "30초 동안 정지 → 0.15 m/s 전진 → ±0.5 rad/s 회전 → 정지. 같은 모델·초기 조건·판정 기준으로 학습 전후를 비교합니다.",
        42,
        H - 87,
        10.5,
    )
    y = H - 142
    col = [42, 240, 370]
    for x, label in zip(col, r.get("result_headers", ["검증 항목", "학습 전", "학습 후"])):
        text(label, x + 8, y, 10, TEAL, width=150)
    y -= 29
    for label, before, after in r["result_rows"]:
        c.setFillColor(LIGHT)
        c.rect(42, y - 28, 511, 29, fill=1, stroke=0)
        for x, val, width in zip(col, [label, before, after], [188, 120, 170]):
            text(str(val), x + 8, y - 4, 10, width=width)
        y -= 35
    y = text(r["result_interpretation"], 42, y - 10, 10.5) - 17
    text("검증 방식과 발견한 문제", 42, y, 13, TEAL)
    y -= 29
    y = text(
        r.get(
            "evaluation_notes",
            "종전 평가기는 제자리 자세 유지도 통과시켰습니다. 전진 평균 0.05 m/s 이상, 좌회전 0.1 rad/s 이상, 우회전 -0.1 rad/s 이하라는 절대 이동 조건을 추가했습니다. 넘어짐·외장 접촉·수치 오류도 함께 검사합니다.",
        ),
        42,
        y,
        10,
    )
    y = text(r["geometry_evidence"], 42, y - 11, 10) - 15
    if r.get("learning_curve"):
        c.drawImage(
            str(ROOT / r["learning_curve"]),
            42,
            y - 133,
            width=511,
            height=133,
            preserveAspectRatio=True,
            anchor="c",
            mask="auto",
        )
        y -= 143
        y = (
            text(
                r.get(
                    "plot_caption",
                    "학습 보상은 최적화 진행 지표입니다. 보행 성공률은 별도 롤아웃으로 판정합니다.",
                ),
                42,
                y,
                8,
                GRAY,
            )
            - 12
        )
    text("현재 한계와 다음 검증", 42, y, 13, TEAL)
    y -= 28
    y = text(r["limitations"], 42, y, 10)
    text(
        "기반 기술: Pollen Robotics Microduck / microduck_rl, Rhoban BAM, mjlab, RSL-RL, Tripo. 기존 골격·정책·강화학습 알고리즘과 본 프로젝트의 형상 변환·통합·검증 기여를 구분합니다.",
        42,
        79,
        8,
        GRAY,
    )
    footer(2)
    c.save()
    print(args.out)


if __name__ == "__main__":
    main()
