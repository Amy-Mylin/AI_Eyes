"""旧 owner 的结果目录预检；此模块导入不创建目录或接触设备。"""
from pathlib import Path, PureWindowsPath


def validate_run_directory(run_id: str, script_file: str | Path) -> Path:
    """返回安全结果路径；调用方须在导入焦点脚本、mkdir、开相机前调用。"""
    if (not isinstance(run_id, str) or not run_id or run_id in ('.', '..') or
            any(ch in run_id for ch in '/\\<>:"|?*') or
            any(ord(ch) < 32 for ch in run_id) or
            run_id[-1] in ' .' or PureWindowsPath(run_id).drive or
            PureWindowsPath(run_id).is_reserved()):
        raise ValueError('run_id 必须是单个安全目录名，不能含路径、盘符或系统保留字符')
    script = Path(script_file).absolute()
    module = script.parents[1]
    eyes = script.parents[2]
    expected_module = eyes.resolve(strict=True) / 'camera-imx708-validation'
    expected_results = expected_module / 'results'
    expected_root = expected_results / 'rgb-depth-check'
    expected_out = expected_root / run_id
    results = module / 'results'
    root = results / 'rgb-depth-check'
    out = root / run_id
    if (script.is_symlink() or module.resolve() != expected_module or
            results.resolve() != expected_results or root.resolve() != expected_root or
            out.resolve() != expected_out):
        raise ValueError('run_id 或 results 路径经链接偏离预期模块目录')
    return out
