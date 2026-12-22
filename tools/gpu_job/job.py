"""実際の GPU ジョブの入口。手順は docs/recipes/gpu-rehearsal.md。中身は同じフォルダーの gpujob/。"""

import sys

from gpujob.cli import main

if __name__ == "__main__":
    sys.exit(main())
