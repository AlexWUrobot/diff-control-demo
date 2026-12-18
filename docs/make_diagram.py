"""Generate the Diff-Control architecture diagram (SVG + PNG, English + Chinese).

    python docs/make_diagram.py          # writes docs/diff_control_architecture{,_zh}.{svg,png}
"""
from __future__ import annotations

import os
import re

W_IMG, H_IMG = 1180, 770
FONT = "Helvetica, Arial, 'Noto Sans CJK SC', sans-serif"

C = dict(
    ink="#1f2328", mute="#5b6470", line="#3d4450",
    fro_f="#eaf1fb", fro_s="#3b6cb3", fro_band="#f5f8fd",
    tr_f="#e3f4ea", tr_s="#1b9e5a", tr_band="#f3faf6",
    z_f="#fff3d6", z_s="#c98a00",
    in_f="#f3f4f6", in_s="#6b7280",
    prior="#2f6fdf", new="#1b9e5a",
)

LABELS = {
    "en": dict(
        title="Diff-Control: a diffusion policy made stateful by a ControlNet transition model",
        base="Base diffusion policy  π_{ψ}(a | o)  ·  frozen after stage 1",
        ctrl="ControlNet transition model  ·  trainable copy of encoder + middle",
        noisy=("Noisy actions", "a^{τ}  (W × D window)"),
        prior=("Prior window", "a[W_{t−h}], generated last step"),
        cond=("Condition c", "MLP(o_{t}) + emb(τ)", "→ every block"),
        enc="Enc", mid="Mid", dec="Dec", out=("Conv 1×1", "→ ε_{θ}"),
        eps="predicted noise ε_{θ}",
        zero="zero-conv",
        legend=[("frozen", "fro"), ("trainable", "tr"), ("1×1 conv\ninitialised to 0", "z")],
        note="At initialisation every zero-conv outputs 0, so Diff-Control = base policy exactly; "
             "fine-tuning only learns the temporal correction.",
        tl_title="Receding-horizon execution  (W = 24, h = 12)",
        tl_prior="prior a[W_{t−h}]  (previous window → ControlNet input)",
        tl_exec="executed h steps",
        tl_plan="planned, regenerated at t+h",
        tl_new="new window a[W_{t}]",
        skip="skip",
        steps="steps",
    ),
    "zh": dict(
        title="Diff-Control：用 ControlNet 转移模型让扩散策略具备“状态”",
        base="基础扩散策略  π_{ψ}(a | o)  ·  第一阶段训练后冻结",
        ctrl="ControlNet 转移模型  ·  编码器与中间层的可训练副本",
        noisy=("加噪动作", "a^{τ}（W × D 窗口）"),
        prior=("先验动作窗口", "a[W_{t−h}]，上一步生成"),
        cond=("条件 c", "MLP(o_{t}) + emb(τ)", "→ 输入每个模块"),
        enc="编码", mid="中间", dec="解码", out=("1×1 卷积", "→ ε_{θ}"),
        eps="预测噪声 ε_{θ}",
        zero="零卷积",
        legend=[("冻结", "fro"), ("可训练", "tr"), ("1×1 卷积\n初始化为 0", "z")],
        note="初始化时所有零卷积输出为 0，因此 Diff-Control 与基础策略完全相同；"
             "微调只学习时间上的修正。",
        tl_title="滚动时域执行（W = 24，h = 12）",
        tl_prior="先验 a[W_{t−h}]（上一窗口 → ControlNet 输入）",
        tl_exec="执行 h 步",
        tl_plan="规划部分，在 t+h 重新生成",
        tl_new="新窗口 a[W_{t}]",
        skip="跳连",
        steps="步",
    ),
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rich(s: str, size: float) -> str:
    """'a[W_{t−h}]' / 'a^{τ}' -> SVG tspans with real sub/superscripts (fonts lack ₜ₋ₕ glyphs)."""
    out, pos = [], 0
    small, d = size * 0.72, size * 0.3
    for m in re.finditer(r"([_^])\{([^}]*)\}", s):
        out.append(esc(s[pos:m.start()]))
        dy = d if m.group(1) == "_" else -d * 1.4
        out.append(f'<tspan dy="{dy:.1f}" font-size="{small:.1f}">{esc(m.group(2))}</tspan>'
                   f'<tspan dy="{-dy:.1f}"> </tspan>')
        pos = m.end()
    out.append(esc(s[pos:]))
    return "".join(out)


class SVG:
    def __init__(self):
        self.parts: list[str] = []

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke, rx=8, sw=1.6, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" fill-opacity="{opacity}"{d}/>')

    def text(self, x, y, s, size=13, color=None, weight="normal", anchor="middle", italic=False):
        st = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color or C["ink"]}" font-weight="{weight}" '
                 f'text-anchor="{anchor}"{st}>{rich(s, size)}</text>')

    def path(self, pts, color=None, sw=1.6, arrow=True, dash=None):
        d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
        m = ' marker-end="url(#arr)"' if arrow else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color or C["line"]}" stroke-width="{sw}" '
                 f'stroke-linejoin="round"{m}{ds}/>')

    def plus(self, x, y, r=9):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="{C["line"]}" stroke-width="1.6"/>')
        self.add(f'<path d="M {x - 5} {y} L {x + 5} {y} M {x} {y - 5} L {x} {y + 5}" '
                 f'stroke="{C["line"]}" stroke-width="1.8"/>')

    def block(self, x, y, w, h, kind, title, sub=None):
        f, s = {"fro": (C["fro_f"], C["fro_s"]), "tr": (C["tr_f"], C["tr_s"]),
                "z": (C["z_f"], C["z_s"]), "in": (C["in_f"], C["in_s"])}[kind]
        self.rect(x, y, w, h, f, s, dash="5 3" if kind == "z" else None)
        if sub:
            self.text(x + w / 2, y + h / 2 - 3, title, 14, weight="bold")
            self.text(x + w / 2, y + h / 2 + 15, sub, 11.5, C["mute"])
        else:
            self.text(x + w / 2, y + h / 2 + 5, title, 13, weight="bold")

    def render(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_IMG}" height="{H_IMG}" '
                f'viewBox="0 0 {W_IMG} {H_IMG}" font-family="{FONT}">'
                '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                'markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" '
                f'fill="{C["line"]}"/></marker></defs>'
                f'<rect width="{W_IMG}" height="{H_IMG}" fill="white"/>')
        return head + "".join(self.parts) + "</svg>"


def build(lang: str) -> str:
    L = LABELS[lang]
    s = SVG()
    s.text(W_IMG / 2, 36, L["title"], 19, weight="bold")

    # geometry: encoder on the left, a wider gap, decoder on the right
    BW, BH = 96, 58
    xs = dict(e1=250, e2=370, e3=490, mid=610, d1=790, d2=910, out=1030)
    OW = 110
    yb, yc = 158, 446                      # base row / ControlNet row (top of blocks)
    cx = {k: v + BW / 2 for k, v in xs.items()}
    ymid_b, ymid_c = yb + BH / 2, yc + BH / 2

    # bands
    s.rect(228, 70, 932, 218, C["fro_band"], C["fro_s"], rx=12, sw=1, dash="2 3")
    s.text(244, 94, L["base"], 13.5, C["fro_s"], "bold", "start")
    s.rect(228, 404, 600, 128, C["tr_band"], C["tr_s"], rx=12, sw=1, dash="2 3")
    s.text(244, 427, L["ctrl"], 12.5, C["tr_s"], "bold", "start")

    # ---------------- base row
    for k, lab, sub in [("e1", f'{L["enc"]} 1', f'24 {L["steps"]}'), ("e2", f'{L["enc"]} 2', f'12 {L["steps"]}'),
                        ("e3", f'{L["enc"]} 3', f'6 {L["steps"]}'), ("mid", L["mid"], f'6 {L["steps"]}'),
                        ("d1", f'{L["dec"]} 1', "6 → 12"), ("d2", f'{L["dec"]} 2', "12 → 24")]:
        s.block(xs[k], yb, BW, BH, "fro", lab, sub)
    s.block(xs["out"], yb, OW, BH, "fro", *L["out"])
    for a, b in [("e1", "e2"), ("e2", "e3"), ("e3", "mid")]:
        s.path([(xs[a] + BW, ymid_b), (xs[b], ymid_b)])
    px_mid = xs["mid"] + BW + 42                       # where ControlNet's middle feature is added
    s.path([(xs["mid"] + BW, ymid_b), (px_mid - 9, ymid_b)], arrow=False)
    s.plus(px_mid, ymid_b)
    s.path([(px_mid + 9, ymid_b), (xs["d1"], ymid_b)])
    s.path([(xs["d1"] + BW, ymid_b), (xs["d2"], ymid_b)])
    s.path([(xs["d2"] + BW, ymid_b), (xs["out"], ymid_b)])
    s.path([(xs["out"] + OW / 2, yb + BH), (xs["out"] + OW / 2, yb + BH + 30)])
    s.text(xs["out"] + OW / 2, yb + BH + 50, L["eps"], 13, weight="bold")

    # skip connections: nested arcs above the row
    for a, b, y in [("e3", "d1", 130), ("e2", "d2", 110)]:
        s.path([(cx[a], yb), (cx[a], y), (cx[b] - 20, y), (cx[b] - 20, yb)], color=C["fro_s"], sw=1.4)
    s.text((cx["e3"] + cx["d1"]) / 2, 125, L["skip"], 11, C["fro_s"])

    # ---------------- inputs (left column)
    s.block(30, yb, 160, BH, "in", *L["noisy"])
    s.path([(190, ymid_b), (xs["e1"], ymid_b)])
    s.rect(30, 300, 160, 70, "white", C["mute"], rx=30, sw=1.2)
    s.text(110, 324, L["cond"][0], 13.5, weight="bold")
    s.text(110, 343, L["cond"][1], 11, C["mute"])
    s.text(110, 359, L["cond"][2], 11, C["mute"])
    s.block(30, 540, 160, BH, "in", *L["prior"])
    s.block(62, 456, 96, 38, "z", L["zero"])
    s.path([(110, 540), (110, 496)])
    # a^tau also feeds the ControlNet copy: a^tau + zero_conv(prior)
    s.plus(212, 475)
    s.path([(158, 475), (203, 475)], arrow=False)
    s.path([(160, yb + BH), (160, 280), (212, 280), (212, 464)])
    s.path([(221, 475), (xs["e1"], 475)])

    # ---------------- ControlNet row
    for k, lab, orig in [("e1", f'{L["enc"]} 1′', f'{L["enc"]} 1'), ("e2", f'{L["enc"]} 2′', f'{L["enc"]} 2'),
                         ("e3", f'{L["enc"]} 3′', f'{L["enc"]} 3'), ("mid", f'{L["mid"]}′', L["mid"])]:
        s.block(xs[k], yc, BW, BH, "tr", lab, f"copy of {orig}" if lang == "en" else f"副本：{orig}")
    for a, b in [("e1", "e2"), ("e2", "e3"), ("e3", "mid")]:
        s.path([(xs[a] + BW, ymid_c), (xs[b], ymid_c)])

    # ---------------- zero-convs feeding the frozen decoder
    ZW, ZH, zy = 86, 34, 330
    # Mid' -> zero-conv -> added after the base middle block
    s.block(px_mid - ZW / 2, zy, ZW, ZH, "z", L["zero"])
    s.path([(xs["mid"] + BW, ymid_c), (px_mid, ymid_c), (px_mid, zy + ZH)], color=C["tr_s"])
    s.path([(px_mid, zy), (px_mid, ymid_b + 9)], color=C["z_s"])
    # Enc3' -> Dec1 and Enc2' -> Dec2 (added to the skip features), routed under the band
    for a, b, ylow in [("e3", "d1", 556), ("e2", "d2", 574)]:
        xz = cx[b] + 12
        s.block(xz - ZW / 2, zy, ZW, ZH, "z", L["zero"])
        s.path([(cx[a], yc + BH), (cx[a], ylow), (xz, ylow), (xz, zy + ZH)], color=C["tr_s"])
        s.path([(xz, zy), (xz, yb + BH)], color=C["z_s"])

    # legend
    lx, ly = 1040, 420
    for i, (name, kind) in enumerate(L["legend"]):
        f, st = {"fro": (C["fro_f"], C["fro_s"]), "tr": (C["tr_f"], C["tr_s"]), "z": (C["z_f"], C["z_s"])}[kind]
        s.rect(lx, ly + i * 30, 26, 18, f, st, rx=4, dash="4 2" if kind == "z" else None)
        lines = name.split("\n")
        if len(lines) > 1:
            s.text(lx + 34, ly + i * 30 + 8, lines[0], 12, anchor="start")
            s.text(lx + 34, ly + i * 30 + 23, lines[1], 12, anchor="start")
        else:
            s.text(lx + 34, ly + i * 30 + 14, name, 12, anchor="start")

    # note
    s.text(W_IMG / 2, 616, L["note"], 12.5, C["mute"], italic=lang == "en")

    # ---------------- timeline
    y0, px, x0 = 650, 15, 430   # x of step k: x0 + (k + 12) * px
    X = lambda k: x0 + (k + 12) * px  # noqa: E731
    s.text(30, y0 + 36, L["tl_title"], 13.5, weight="bold", anchor="start")
    s.rect(X(-12), y0, 24 * px, 22, C["prior"], C["prior"], rx=4, opacity=0.22)
    s.text(X(-12) + 8, y0 + 16, L["tl_prior"], 11.5, C["prior"], "bold", "start")
    s.rect(X(0), y0 + 28, 12 * px, 22, C["new"], C["new"], rx=4, opacity=0.9)
    s.text(X(0) + 8, y0 + 44, L["tl_exec"], 11.5, "white", "bold", "start")
    s.rect(X(12), y0 + 28, 12 * px, 22, C["new"], C["new"], rx=4, opacity=0.2, dash="4 2")
    s.text(X(12) + 8, y0 + 44, L["tl_plan"], 11.5, C["new"], "bold", "start")
    s.text(X(24) + 10, y0 + 44, L["tl_new"], 11.5, C["new"], "bold", "start")
    s.path([(X(-14), y0 + 62), (X(30), y0 + 62)])
    for k, lab in [(-12, "t−h"), (0, "t"), (12, "t+h"), (24, "t+W")]:
        s.add(f'<line x1="{X(k)}" y1="{y0 - 4}" x2="{X(k)}" y2="{y0 + 66}" stroke="{C["mute"]}" '
              f'stroke-width="1" stroke-dasharray="2 3"/>')
        s.text(X(k), y0 + 84, lab, 12, C["mute"])
    return s.render()


def to_png(svg_path: str, png_path: str):
    import shutil
    import subprocess
    import tempfile

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}",
                            f"--window-size={W_IMG},{H_IMG}", "--force-device-scale-factor=2",
                            f"--screenshot={os.path.abspath(png_path)}", "file://" + os.path.abspath(svg_path)],
                           check=True, capture_output=True)
    else:  # cairosvg mis-places centred sub/superscripts, but is better than nothing
        import cairosvg

        cairosvg.svg2png(url=svg_path, write_to=png_path, output_width=W_IMG * 2)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    for lang, suffix in [("en", ""), ("zh", "_zh")]:
        p = os.path.join(here, f"diff_control_architecture{suffix}.svg")
        open(p, "w", encoding="utf-8").write(build(lang))
        to_png(p, p[:-4] + ".png")
        print("wrote", p, "and", p[:-4] + ".png")


if __name__ == "__main__":
    main()
