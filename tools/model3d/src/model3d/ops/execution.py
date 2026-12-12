"""各操作が実行時に使うもの。登録のある操作だけに明示し、未登録の動作は推定しない。"""

LOCAL = {"network_mode": "never", "external_process_mode": "never"}

BLENDER = {
    "tools": ["blender"], "network_mode": "never", "external_process_mode": "always",
    "network_note": "同梱の処理は通信しない。追加するアドオンや Blender の実行環境は別に確認する。",
    "external_process_note": "指定した Blender で同梱の処理を実行する。",
}

BLENDER_SHOW = {
    **BLENDER, "network_mode": "recipe-defined",
    "network_note": "入力 hooks を指定すると Python の台本を読み込んで実行する。通信はその台本、読み込む処理、アドオンの実装次第。",
}

BLENDER_SCRIPT = {
    "tools": ["blender"], "network_mode": "recipe-defined", "external_process_mode": "always",
    "network_note": "指定されたスクリプトとアドオンの実装次第。",
    "external_process_note": "指定した Blender で指定された Python スクリプトを実行する。",
}

_FFMPEG = {
    "name": "ffmpeg", "resolution": "parameter-or-context-or-bundled-or-path",
    "parameter": "ffmpeg", "context_tool": "ffmpeg", "required_on_path": False,
    "bundled_by": "imageio-ffmpeg",
}

VIDEO = {
    "tools": ["ffmpeg"], "tool_requirements": [_FFMPEG], "network_mode": "never",
    "external_process_mode": "always",
}

COLORS = {
    "tools": ["ffmpeg"], "tool_requirements": [{**_FFMPEG, "required": False}], "network_mode": "never",
    "external_process_mode": "opt-in",
    "external_process_note": "左右いずれかの比較元に動画を指定したときだけ FFmpeg でコマを取り出す。",
}
