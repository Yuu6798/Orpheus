"""Select the evaluated rig. The file can also contain inactive copies of it."""


def select_armature(view_layer, name):
    candidates = [obj for obj in view_layer.objects if obj.type == "ARMATURE" and (name is None or obj.name == name)]
    if name is not None and not candidates:
        raise SystemExit(f"現在のビューレイヤーに指定したアーマチュアがありません: {name}")
    if len(candidates) != 1:
        raise SystemExit(f"現在のビューレイヤーのアーマチュアは {len(candidates)} 個です。"
                         "対象を 1 個にするか armature で名前を指定してください")
    return candidates[0]


def _shares_slot(user, source):
    """Animation data, NLA tracks and nested meta strips can all reference the keys."""
    if (getattr(user, "action", None) == source.action
            and getattr(user, "action_slot", None) == getattr(source, "action_slot", None)):
        return True
    return any(_shares_slot(child, source) for child in getattr(user, "strips", ()))


def check_action(arm, objects):
    """Inserting keys must not change another rig using the same action slot."""
    anim = arm.animation_data
    if not anim or not anim.action:
        return
    for obj in objects:
        if obj == arm or obj.type != "ARMATURE":
            continue
        other = obj.animation_data
        if other and (_shares_slot(other, anim)
                      or any(_shares_slot(track, anim) for track in getattr(other, "nla_tracks", ()))):
            raise SystemExit(f"{arm.name} と {obj.name} が動きのキーを共有しています。対象のアクションを複製してください")


def other_rig(mesh, arm):
    """An explicit link to a different rig must not feed this rig's collision fit."""
    if mesh.parent and mesh.parent.type == "ARMATURE" and mesh.parent != arm:
        return True
    return any(m.type == "ARMATURE" and m.object is not None and m.object != arm for m in mesh.modifiers)
