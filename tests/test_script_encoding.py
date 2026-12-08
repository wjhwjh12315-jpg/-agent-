"""脚本编码守卫。

为什么需要这个测试
------------------
Windows PowerShell 5.1 读取 **无 BOM 的 UTF-8** 脚本时按 ANSI(GBK) 解析，
中文注释会变成乱码，进而触发语法错误（`run.ps1` 曾因此完全起不来）。

`cmd.exe` 同理：`.bat` 按 OEM 代码页解析，含中文的行会被拆错，
表现为 `'（内部转调run.ps1）setlocal' 不是内部或外部命令`。

这两类问题只在 Windows 上出现，Linux CI 跑代码不会发现——所以用**字节级断言**
把它们钉住，谁改坏了谁红。
"""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
PS1_FILES = sorted(ROOT.glob("*.ps1")) + sorted((ROOT / "scripts").glob("*.ps1"))
BAT_FILES = sorted(ROOT.glob("*.bat")) + sorted(ROOT.glob("*.cmd"))

BOM = b"\xef\xbb\xbf"


def test_found_scripts():
    """确保 glob 没写错（否则这个测试形同虚设）。"""
    assert PS1_FILES, "没有找到 .ps1 文件"
    assert BAT_FILES, "没有找到 .bat 文件"


def test_ps1_has_utf8_bom():
    """PowerShell 脚本必须带 UTF-8 BOM，否则 5.1 会把中文读成乱码。"""
    missing = [
        str(path.relative_to(ROOT)) for path in PS1_FILES if not path.read_bytes().startswith(BOM)
    ]
    assert not missing, (
        f"以下脚本缺少 UTF-8 BOM（PowerShell 5.1 会解析失败）：{missing}"
    )


def test_bat_is_ascii_only():
    """.bat 必须纯 ASCII：cmd 按 OEM 代码页读，中文会拆坏命令行。"""
    offenders = []
    for path in BAT_FILES:
        data = path.read_bytes()
        if any(byte > 127 for byte in data):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"以下批处理含非 ASCII 字符（cmd 会解析出错）：{offenders}"


def test_run_bat_forwards_arguments():
    """run.bat 必须把参数透传给 run.ps1（否则 --port 之类改了没反应）。"""
    content = (ROOT / "run.bat").read_text(encoding="ascii", errors="replace")
    assert "%*" in content
    assert "run.ps1" in content
    assert "ExecutionPolicy Bypass" in content
