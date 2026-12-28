"""
画面で選べる入力の型が, ML-ModelControl の定義の確認が受け取る型と同じかを確認する
テスト

画面に無い型の入力は, 型の欄が空に見え, 選び直すと元に戻せない
"""

import re
from pathlib import Path

from ml_modelcontrol.validate import DTYPES

# 画面の型の一覧
SCREEN = (
    Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"
    / "dtypes.ts"
)


def test_screen_has_all_input_dtypes() -> None:
    """
    画面の選択肢に, 定義に書ける型が 1 つずつ並ぶ
    """
    shown = re.findall(r"^  '(\w+)',$", SCREEN.read_text("utf-8"), re.M)

    assert sorted(shown) == sorted(DTYPES)
