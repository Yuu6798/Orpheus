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
            found = ghost.signals(clip, features, cfg.thresholds, fps)
            record[name] = {"signals": len(found)}
            signals += found
        elif name == "parts":
            from . import parts
            specs = parts.specs_for(cfg.parts, features)
            if still or not specs:
                skip(name, "5 コマ以上の動画でだけ見ます" if still else no_person_mask + "。部位の箱（parts）を書けば見られます")
                continue
            found = parts.measure(clip, features, specs, out)
            for part, data in found.items():
                if "boxes" not in data:
                    skip(name, f"部位 {part} の見えるコマが {data['frames']} コマしかありません")
            signals += parts.signals(clip, features, found, cfg.thresholds, fps)
            record[name] = parts.summary(found)
        else:
            from . import reference_shape
            if not palettes or not features.has_person_mask:
                skip(name, no_person_mask if palettes else "設定画（reference）がありません")
                continue
            record[name] = reference_shape.compare(features, palettes)
        say(f"[inspect] {clip['id']}: {name} を見ました（{time.monotonic() - began:.1f} 秒）")
    return signals
