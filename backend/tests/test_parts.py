from pathlib import Path
from urllib.parse import quote

import ml_quest
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ml_createarchitecture.parts import CURRENT_PART, PartMiddleware
from ml_createarchitecture.project import read_problem


def chained_file(tmp_path: Path) -> Path:
    """
    2 つの段に分けた問題の設定を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    path: Path
        problem.yaml
    """
    # 見本に段を足す (1 段目は「1 段目」の名前になる)
    name = ml_quest.find_example("scratch", "predict", "forecasting")
    problem = ml_quest.add_part(ml_quest.example_problem(name), "判定")
    ml_quest.save_problem(problem, tmp_path)
    path = tmp_path / "problem.yaml"

    return path


def test_read_chosen_part(tmp_path: Path) -> None:
    """
    段に分けた問題を, 選んだ段だけを持つ問題の設定として読み, 段を選ばない
    ときは止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段を選ばない, 無い段, 選んだ段
    path = chained_file(tmp_path)
    with pytest.raises(HTTPException) as caught:
        read_problem(path)
    assert caught.value.status_code == 422 and "段" in caught.value.detail
    token = CURRENT_PART.set("無い段")
    with pytest.raises(HTTPException):
        read_problem(path)
    CURRENT_PART.reset(token)
    token = CURRENT_PART.set("1 段目")
    try:
        problem = read_problem(path)
    finally:
        CURRENT_PART.reset(token)
    assert len(problem["ml"]["parts"]) == 1
    assert problem["ml"]["parts"][0]["task"] == "forecasting"


def test_middleware() -> None:
    """
    ヘッダーの段の名前を, リクエストの間の値にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 読んだ値を返すだけのエンドポイント
    app = FastAPI()

    @app.get("/part")
    def get_part() -> dict[str, object]:
        return {"part": CURRENT_PART.get()}

    app.add_middleware(PartMiddleware)
    client = TestClient(app)
    assert client.get("/part").json() == {"part": None}
    assert client.get(
        "/part", headers={"x-ml-part": quote("天気")}
    ).json() == {"part": "天気"}
    assert CURRENT_PART.get() is None
