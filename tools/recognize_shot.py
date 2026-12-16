# -*- coding: utf-8 -*-
"""单张数织截图识别入口（不写项目记录，仅打印结果）。

用法：
  python tools/recognize_shot.py                 # 自动取 MuMu 共享截图目录里最新一张 png
  python tools/recognize_shot.py path/to/shot.png

输出顺序固定：
  1) 行线索（左侧行板，从上往下）
  2) 列线索（顶部列板，从左往右）

模板、切割、分组、分类全部复用 run_recognize_v2，不改冻结 src/。
"""
import os
import sys
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import layout
import run_recognize_v2 as V

LATEST_DIR = r"D:\我的文档\MuMu共享文件夹\Screenshots"


def find_latest_screenshot():
    pats = [
        os.path.join(LATEST_DIR, "*.png"),
        os.path.join(LATEST_DIR, "*.jpg"),
        os.path.join(LATEST_DIR, "*.jpeg"),
    ]
    files = []
    for p in pats:
        files.extend(glob.glob(p))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def recognize(path, tpls=None):
    if tpls is None:
        tpls = V.load_templates()
    img = layout.imread_unicode(path)
    if img is None:
        raise RuntimeError("图片读取失败: %s" % path)
    L = layout.detect_layout(img)
    res = {"row": [], "col": [], "warnings": []}
    for kind, axis in (("row", "x"), ("col", "y")):
        plates = L.get(kind + "_plates", []) or []
        if not plates:
            res["warnings"].append("未检测到%s板" % ("行" if kind == "row" else "列"))
        for i, pl in enumerate(plates):
            r = V.run_plate(img, pl, axis, tpls)
            text = " ".join(str(c) for c in r["new_clues"])
            res[kind].append(text)
            # 轻量异常提示：两位数分组但值不在 10~15，或空线索
            for c in r["clues"]:
                val = int(c["text"])
                if c.get("two_digit") and not (10 <= val <= 15):
                    res["warnings"].append(
                        "%s%02d 出现可疑两位数分组 %s" % ("R" if kind == "row" else "C", i, c["text"]))
    res["n_row"] = len(res["row"])
    res["n_col"] = len(res["col"])
    return res


def format_result(res):
    lines = []
    lines.append("行线索:")
    lines.extend(res["row"])
    lines.append("列线索:")
    lines.extend(res["col"])
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    explicit = None
    for a in argv:
        if not a.startswith("-"):
            explicit = a
            break
    path = explicit or find_latest_screenshot()
    if not path:
        sys.stderr.write("未找到截图，请传入图片路径\n")
        return 2
    if not os.path.exists(path):
        sys.stderr.write("图片不存在: %s\n" % path)
        return 2
    res = recognize(path)
    print(format_result(res))
    if res["n_row"] != 15 or res["n_col"] != 15:
        sys.stderr.write("提示: 检测到行板 %d 块 / 列板 %d 块\n" % (res["n_row"], res["n_col"]))
    for w in res["warnings"]:
        sys.stderr.write("提示: %s\n" % w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())