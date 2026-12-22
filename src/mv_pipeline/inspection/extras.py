"""任意の検査（設定の extras）をクリップごとに動かす: ghost（二重写し）・parts（部位の拡大）・reference_shape（設定画との頭身と輪郭）。

どれも既定では動かさない（コマをもう一度読むので時間がかかり、しきい値は合成素材だけで決めた）。動かさなかったことは報告に書く。
"""
import time

from . import video


def measure(clip, cfg, features, palettes, skipped, out, say, no_person_mask):
    """→ 信号の列。クリップの記録（clip["extras"]）と skipped に、見た範囲と見られなかった理由を書く。"""
    fps, signals, record = clip["fps"] or 1.0, [], clip.setdefault("extras", {})

    def skip(name, reason):
        skipped.append({"clip": clip["id"], "check": name, "reason": reason})

    still = video.is_image(clip["path"]) or features.count < 5
    for name in cfg.extras:
        began = time.monotonic()
        if name == "ghost":
            from . import ghost
            if still:
                skip(name, "5 コマ以上の動画でだけ見ます")
                continue
            rows = ghost.series(clip["path"], clip["info"], *clip["inspected"])
            seen, found = ghost.measured(rows), ghost.signals(rows, features, cfg.thresholds, fps)
            record[name] = {"signals": len(found), "frames": len(rows), "measured_frames": seen}
            if seen < len(rows) / 2:                 # 見つからないことを、無いことと取り違えない
                skip(name, f"動きの小さいコマは混ぜた絵と見分けられないので、{len(rows)} コマのうち {seen} コマだけを測りました")
            signals += found
        elif name == "parts":
            from . import parts
            specs = [spec for spec in parts.specs_for(cfg.parts, features) if spec.get("clip") in (None, clip["id"])]
            if still or not specs:
                skip(name, "5 コマ以上の動画でだけ見ます" if still else "このクリップの部位（parts）の指定がありません" if cfg.parts else
                     no_person_mask + "。部位の箱（parts）を書けば見られます")
                continue
            found = parts.measure(clip, features, specs, out)
            for part, data in found.items():
                if data["frames"] < features.count / 2:
                    skip(name, f"部位 {part} は、{features.count} コマのうち箱のある {data['frames']} コマ"
                         + ("だけを見ました" if "boxes" in data else "しかないので、見ていません"))
            signals += parts.signals(clip, features, found, cfg.thresholds, fps)
            record[name] = parts.summary(found)
        else:
            from . import reference_shape
            if not palettes or not features.has_person_mask or not features.present.any():
                skip(name, "設定画（reference）がありません" if not palettes else "人物の見えるコマがありません" if features.has_person_mask else no_person_mask)
                continue
            record[name] = reference_shape.compare(features, palettes)
        say(f"[inspect] {clip['id']}: {name} を見ました（{time.monotonic() - began:.1f} 秒）")
    return signals
