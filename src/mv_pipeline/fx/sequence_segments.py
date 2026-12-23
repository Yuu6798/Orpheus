"""fx-timeline を区間で描くときの、描き手（別のプロセスでも開ける）と区間の key（segments.py が使う）。

区間の key は、正規化した timeline 全体から、その区間の絵に関わらないと分かっているもの（映らないショット・その間に無い cues・音声・全体の長さなど）
だけを除いて作る。新しい項目を足しても、除く側に書かない限り key に入る（知らない項目で古い絵を返さない）。時刻は timeline の秒のまま入れるので、
前のショットの長さを変えて後ろがずれたときは、ずれた所から後ろを描き直す（粒状感・脈・cues が全体の秒で決まるため）。
hooks は timeline の全体と前後のショットを読めるので、hooks つきの run は timeline 全体が key に入る（どこかを変えたら全部描き直す）。
"""
from ..io import PipelineError
from . import sequence_audio, sequence_cues, timeline
from .segments import key_of, split
from .sequence_effects import echo_times
from .sequence_plan import plan_frame
from .sequence_spec import _overlap_tail

UNSEEN = ("duration_s", "audio", "mix", "x_inspect_stills")       # 絵に関わらない（長さは区間のコマで決まる）


class Source:
    """timeline を読み直して、区間の開始から数えたコマを描く。"""

    def __init__(self, path, digests, scale, hooks, start, faces, deep):
        from .hooks import Hooks
        from .sequence_render import Context
        from .sequence_spec import load_timeline
        timeline_ = load_timeline(path)
        if digests != digests_of(timeline_):
            raise PipelineError("描画の途中で timeline か spec が書き換えられました。もう一度実行してください")
        self.fps, self.start, self.with_faces, self.deep = timeline_.data["output"]["fps"], start, faces, deep
        self.ctx = Context(timeline_, scale, None if hooks is None else Hooks(hooks))

    def notes(self, first, last):
        """その区間に映るショットの注意（timeline の注意は、集める側が足す）。"""
        return self.ctx.notes(seen_shots(self.ctx.data, [timeline.frame_time(i, self.fps, self.start) for i in range(first, last)]))

    def frame(self, i):
        return self.ctx.frame(timeline.frame_time(i, self.fps, self.start), deep=self.deep)

    def extra(self, i):
        """そのコマの顔の枠（mv gate check の faces の行）。"""
        return face_rows(self.ctx, timeline.frame_time(i, self.fps, self.start), self.fps) if self.with_faces else []

    def close(self):
        self.ctx.close()


def face_rows(ctx, t, fps):
    return [{"start": round(t, 6), "end": round(t + 1 / fps, 6), **face} for face in ctx.faces_at(t)]


def digests_of(tl):
    return [tl.sha256, *(None if sp is None else sp.sha256 for sp in tl.specs)]


def open_source(**options):
    return Source(**options)


def seen_shots(data, times):
    """times のどれかで映るショットの番号（つなぎの前のショットと、残像で見える前の時刻のショットを含む）。"""
    return sorted({index for t in times for moment in (t, *echo_times(data, t)) for index, _, _ in plan_frame(data, moment)[0]})


def plan(tl, shots, start, n_frames, common):
    """(区間, key) の並び。shots は sequence_render._shot_records の記録、common は描画全体で同じ入力（コードの指紋・寸法など）。"""
    data, fps = tl.data, tl.data["output"]["fps"]
    times = [timeline.frame_time(i, fps, start) for i in range(n_frames)]
    firsts = [next((i for i, t in enumerate(times) if t >= shot["start"]), n_frames) for shot in data["shots"][1:]]
    chunks = split(n_frames, firsts)
    hooked = common.get("hooks") is not None
    keys = []
    for first, last in chunks:
        seen = seen_shots(data, times[first:last])
        view = {k: v for k, v in data.items() if k not in UNSEEN}
        if hooked:
            view = dict(data)
        else:
            view["output"] = {k: v for k, v in data["output"].items() if k not in ("crf", "format", "encoder", "color")}
            view["shots"] = [{k: v for k, v in data["shots"][i].items() if k not in ("requested", "snap", "beat_exempt", "align")} for i in seen]
            view["cues"] = [c for c in data.get("cues", []) if any(sequence_cues.active_at([c], t) for t in times[first:last])]
            if data["pulse"] is None:
                view["beats"] = None
            # 音の特徴を絵に使うのは emitter だけ（つないだ後の effects と、映るショットの spec）
            if not data.get("effects", {}).get("emitters") and not any(sequence_audio.listens(tl.specs[i].data) for i in seen if tl.specs[i] is not None):
                view.pop("features", None)
        view["records"] = [{**shots[i], "data": None if tl.specs[i] is None else tl.specs[i].data,
                            "tail": _overlap_tail(data["shots"], i)} for i in (range(len(data["shots"])) if hooked else seen)]
        view["first_seen"] = seen
        keys.append(key_of({"kind": "timeline", "view": view, "start": start, "frames": [first, last], **common}))
    return chunks, keys

