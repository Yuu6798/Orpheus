"""何枚もの参照画像を、それぞれの視点から 1 枚のテクスチャへ写す工程（docs/model3d/textures.md の「何枚もの絵を写す」）。"""
from ..io import ToolError, atomic_json
from . import StepResult, execution, number, register, selected
from .parameter_schema import NAME, POSITIVE, array, obj, parameters
from .texture_ops import PROJECTION_PARAMETERS, color_match_settings, projection_settings
from .texture_parameters import PROJECT_REFERENCE

PER_VIEW = [key for key in PROJECTION_PARAMETERS if key not in ("review_note", "occlusion_part")]
VIEW = obj({**{key: PROJECT_REFERENCE["properties"][key] for key in PER_VIEW}, "reference": NAME, "mask": NAME, "weight": {**POSITIVE, "default": 1}},
           ("reference", "view", "alignment"))
PARAMETERS = obj({"views": array(VIEW, minItems=1), "sharpness": {**POSITIVE, "default": 4}}, ("views",))
FIXED_INPUTS = ("mesh", "texture")


def blend(layers, count, sharpness):
    """視点ごとの (画素の番号, 色, 重み, 視点の重み) を 1 枚にする: 画素の番号、色、重み、2 つ以上の視点が写した画素の色の差（いちばん大きい成分。
    視点の並び順によらない）。色は 視点の重み × 重み^sharpness の平均、重みはいちばん大きいもの。"""
    import numpy as np

    total, color, alpha = np.zeros(count), np.zeros((count, 3)), np.zeros(count)
    low, high, seen = np.full((count, 3), np.inf), np.full((count, 3), -np.inf), np.zeros(count, dtype=int)
    for texels, tint, share, weight in layers:
        w = weight * share ** sharpness
        total[texels] += w
        color[texels] += w[:, None] * tint
        alpha[texels] = np.maximum(alpha[texels], share)
        sure = share > .5
        low[texels[sure]], high[texels[sure]] = np.minimum(low[texels[sure]], tint[sure]), np.maximum(high[texels[sure]], tint[sure])
        seen[texels[sure]] += 1
    texels = np.flatnonzero(total > 0)
    shared = seen > 1
    return texels, color[texels] / total[texels, None], alpha[texels], (high[shared] - low[shared]).max(axis=1)


@register("texture.project_views", outputs=("texture", "weights", "report"), selectable=("mesh",),
          capability={**execution.LOCAL, **parameters(PARAMETERS)},
          summary="何枚もの参照画像（正面・横・斜め・背面など。入力の名前は自由）を、それぞれの視点と目印で 1 枚のテクスチャへまとめて写す。"
                  "views ごとに reference（入力の名前）・view・alignment と、texture.project_reference と同じ設定（mask は入力の名前）を書く。"
                  "重なる画素は、面をまっすぐ見ている視点ほど重くして混ぜる（sharpness、既定 4）。2 つ以上の視点が写した画素の色の食い違いを報告する。"
                  "視点は座標軸に沿った正射影・斜めの正射影・遠近のあるカメラ")
def project_views(inputs, parameters, outputs, context):
    import numpy as np

    from .. import texture
    from ..mesh import Mesh
    unknown = set(parameters) - {"views", "sharpness"}
    if unknown:
        raise ToolError(f"texture.project_views の知らないパラメーター: {sorted(unknown)}（使えるのは sharpness, views）")
    missing = [name for name in FIXED_INPUTS if name not in inputs]
    if missing or "texture" not in outputs:
        raise ToolError(f"texture.project_views には入力 mesh・texture と outputs の texture が要ります（無い入力: {missing}）")
    rows = parameters.get("views")
    if not isinstance(rows, list) or not rows:
        raise ToolError("texture.project_views には views（視点ごとの設定の並び）が要ります")
    sharpness = float(number(parameters, "sharpness", 4, minimum=0, exclusive=True))
    plans, used = [], set()
    for k, row in enumerate(rows):
        where = f"views[{k}]"
        if not isinstance(row, dict):
            raise ToolError(f"{where} は表にしてください: {row!r}")
        bad = set(row) - set(PER_VIEW) - {"reference", "mask", "weight"}
        if bad:
            raise ToolError(f"{where} の知らないキー: {sorted(bad)}")
        for key in ("reference", "mask"):
            name = row.get(key)
            if (key == "reference" or name is not None) and (not isinstance(name, str) or name not in inputs or name in FIXED_INPUTS):
                raise ToolError(f"{where}.{key} は、入力の名前（mesh・texture のほか）にしてください: {name!r}（ある入力: {sorted(inputs)}）")
            used |= {name} - {None}
        settings = {key: value for key, value in row.items() if key in PER_VIEW}
        try:
            view, fitted, options, _ = projection_settings(settings)
        except ToolError as error:
            raise ToolError(f"{where}: {error}") from error
        plans.append((row, view, fitted, options, color_match_settings(settings), float(number(row, "weight", 1, minimum=0, exclusive=True))))
    unused = set(inputs) - set(FIXED_INPUTS) - used
    if unused:
        raise ToolError(f"texture.project_views の入力 {sorted(unused)} が views で使われていません")
    mesh, base = Mesh.load(inputs["mesh"]), texture.load_texture(inputs["texture"])
    chosen = selected(context, "mesh", parameters, "texture.project_views")
    faces = chosen["faces"] if chosen else None
    layers, reports = [], []
    for row, view, (matrix, offset, fitted), options, matching, weight in plans:
        reference, matched = texture.load_image(inputs[row["reference"]], alpha=True), None
        if matching is not None:
            reference, matched = texture.color_match(reference, texture.render_view(mesh, base, view)[0], matching["model"], matching["reference"], None)
        mask = texture.load_mask(inputs[row["mask"]]) if row.get("mask") is not None else None
        texels, color, alpha, report = texture.projected_texels(mesh, base.shape, reference, view, matrix, offset, faces=faces, mask=mask, **options)
        layers.append((texels, color, alpha, weight))
        reports.append({"reference": row["reference"], "weight": weight, **report, "alignment": fitted, **({"color_match": matched} if matched else {})})
    texels, color, alpha, spread = blend(layers, base.shape[0] * base.shape[1], sharpness)
    new, weights = texture.paint_texels(base, texels, color, alpha)
    texture.save_image(outputs["texture"], new)
    if "weights" in outputs:
        texture.save_image(outputs["weights"], weights * 255.0)
    disagreement = {"texels": int(len(spread)), "median": round(float(np.median(spread)), 2) if len(spread) else None,
                    "p95": round(float(np.percentile(spread, 95)), 2) if len(spread) else None}
    summary = {"schema_version": "model3d-project-views/0.1", "views": reports, "painted_texels": int(len(texels)), "sharpness": sharpness,
               "shared_color_difference": disagreement, "units": mesh.units}
    if "report" in outputs:
        atomic_json(outputs["report"], summary)
    unresolved = [f"参照画像 {r['reference']} の色が 1 画素も写りませんでした（視点・目印・マスクを確かめてください）" for r in reports if not r["painted_texels"]]
    return StepResult(observations=[{"kind": "project_views", "views": len(reports), "painted_texels": len(texels), "shared_color_difference": disagreement,
                                     "max_residual_px": max(r["alignment"].get("max_residual_px", 0.0) for r in reports)}],
                      unresolved=unresolved, review=bool(unresolved))
