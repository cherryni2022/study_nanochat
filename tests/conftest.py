"""
PyTest 层的轻量替身，避免在本地仅测试 tokenizer 时引入对 torch 的硬依赖。

作用：
- 仅覆盖 `nanochat.common`（提供 `get_base_dir()`），不影响 `nanochat.tokenizer` 等真实包的导入；
- 保证从仓库根路径能够正常导入 `nanochat`；
- 不修改项目源码，仅在测试进程内生效。
"""

import os
import sys
import types
import importlib


def _ensure_repo_on_syspath():
    """将仓库根路径加入 sys.path，确保 `import nanochat` 能够找到真实包。"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return repo_root


def _install_nanochat_common_shim():
    """
    注入一个仅包含 get_base_dir() 的 `nanochat.common` 轻量模块；
    如果真实 `nanochat` 可导入，则不创建父模块替身，直接挂载子模块覆盖；
    否则，创建一个最小父模块替身，并仅提供 `common` 子模块。
    """
    # 已存在则不重复覆盖
    if "nanochat.common" in sys.modules:
        return

    # 先确保仓库根路径在 sys.path 中
    repo_root = _ensure_repo_on_syspath()

    # 尝试导入真实包
    nanochat_mod = None
    try:
        nanochat_mod = importlib.import_module("nanochat")
    except ModuleNotFoundError:
        # 创建一个最小父模块替身，提供 __path__ 便于子模块注册
        nanochat_mod = types.ModuleType("nanochat")
        nanochat_mod.__path__ = [os.path.join(repo_root, "nanochat")]  # 指向真实包路径
        sys.modules["nanochat"] = nanochat_mod

    # 创建子模块：nanochat.common，仅提供 get_base_dir()
    common_mod = types.ModuleType("nanochat.common")

    def get_base_dir():
        """
        返回缓存根目录：默认 ~/.cache/nanochat，可用环境变量 NANOCHAT_BASE_DIR 覆盖。
        """
        base_dir = os.environ.get("NANOCHAT_BASE_DIR") or os.path.join(
            os.path.expanduser("~"), ".cache", "nanochat"
        )
        os.makedirs(base_dir, exist_ok=True)
        return base_dir

    common_mod.get_base_dir = get_base_dir

    # 将子模块注册到 sys.modules，并作为属性挂到父模块上（覆盖真实 common）
    sys.modules["nanochat.common"] = common_mod
    setattr(nanochat_mod, "common", common_mod)


# 在测试加载阶段安装替身
_install_nanochat_common_shim()