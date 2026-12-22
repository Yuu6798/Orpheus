"""動きの台本で、どのアーマチュアのどの骨を使うかを決める（motion.retarget・twist_split・ground_feet・push_hands が共通で使う）。

何も指定しなければ従来どおり: ファイルの最初のアーマチュアと、前置き（bone_prefix）+ Mixamo の名前。
- --armature: アーマチュアの名前。1 つの .blend に何人もいるときに選ぶ。メッシュも、そのアーマチュアで動く物だけを見る。
- --bone-map: {"Hips": "腰の骨の名前", …} の JSON。Mixamo 式でないリグの骨の名前。書いていない骨は、前置き + Mixamo の名前で探す。
"""
import json


def add_arguments(ap):
    ap.add_argument("--armature", default="", help="アーマチュアの名前（既定はファイルの最初の 1 つ）")
    ap.add_argument("--bone-map", default="", help="Mixamo の名前（前置きなし）→ リグの骨の名前 の JSON")


class BoneNames:
    """前置きの文字列の代わりに使う骨の名前の引き方。`names + "Hips"` で、対応表にあればその名前、無ければ 前置き + 名前。"""

    def __init__(self, prefix, table=None):
        self.prefix, self.table = prefix, dict(table or {})
        if len(set(self.table.values())) != len(self.table):
            raise SystemExit("骨の対応表（bone_map）で、同じ骨が 2 つの役割に使われています")
        self.back = {bone: name for name, bone in self.table.items()}

    def __add__(self, name):
        return self.table.get(name, self.prefix + name)

    def mixamo(self, bone):
        """リグの骨の名前 → Mixamo の名前（前置きなし）。"""
        return self.back[bone] if bone in self.back else bone.replace(self.prefix, "")


def bone_names(a):
    """引数（bone_prefix・bone_map）から BoneNames を作る。"""
    if not a.bone_map:
        return BoneNames(a.bone_prefix)
    with open(a.bone_map, encoding="utf-8") as stream:
        return BoneNames(a.bone_prefix, json.load(stream))


def pick_armature(objects, name):
    """名前のアーマチュア。名前が空なら最初の 1 つ。"""
    armatures = [o for o in objects if o.type == "ARMATURE"]
    if not armatures:
        raise SystemExit("アーマチュアがありません")
    if not name:
        return armatures[0]
    found = next((o for o in armatures if o.name == name), None)
    if found is None:
        raise SystemExit(f"アーマチュア {name} がありません（ある物: {sorted(o.name for o in armatures)}）")
    return found


def moved_by(obj, armature):
    """メッシュ obj が armature で動く（モディファイアか親子）か。"""
    if any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers):
        return True
    parent = obj.parent
    while parent is not None:
        if parent == armature:
            return True
        parent = parent.parent
    return False


def meshes_of(objects, armature, named):
    """見るメッシュ。アーマチュアを名指ししたときは、その物で動くメッシュだけ（ほかの人の同じ名前の骨を混ぜない）。"""
    return [o for o in objects if o.type == "MESH" and (not named or moved_by(o, armature))]
