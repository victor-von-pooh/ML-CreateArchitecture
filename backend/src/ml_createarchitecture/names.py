"""
ほかの段階のライブラリが持つ画面の名前を読む部品

名前はここに書き写さず, 持ち主の表から受け取る (写すと, 持ち主が変えたときに
画面の間で食い違うため)
"""
import importlib


def library_names(module_name: str, table: str) -> dict[str, str]:
    """
    ライブラリの名前の表を読む関数

    Parameters
    ----------
    module_name: str
        表を持つライブラリ (ml_quest か ml_eda)
    table: str
        表の名前 (TASK_NAMES など)

    Returns
    ----------
    names: dict[str, str]
        キーから画面の名前. ライブラリか表が無ければ空 (画面はキーをそのまま
        出す)
    """
    # 追加の依存 project で入れるので, 無くても他の画面は動くようにする
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return {}
    names = {
        str(key): str(value)
        for key, value in getattr(module, table, {}).items()
    }

    return names
