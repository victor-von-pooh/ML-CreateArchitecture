"""
正解が数値の配列の課題 (計算の結果や観測の場) で, 書き出したデータセットの
形に合う雛形を開き, 出力の形を正解の配列と比べるテスト
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_modelcontrol import load_example

from ml_createarchitecture.app import create_app

# 役割の場所 (ML-Quest の問題の設定の部品)
PART = "ml.parts.0"

@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    トークンを Cookie に持つテスト用のクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        API を呼ぶクライアント
    """
    # 一時ディレクトリを保存場所にして, トークンの URL を開いた状態に設定
    app = create_app(
        data_dir=tmp_path / "home", token="secret",
        allowed_hosts=["testserver"]
    )
    client = TestClient(app)
    client.get("/api/auth?token=secret", follow_redirects=False)

    return client


def write_fields(
    path: Path, given: tuple[int, ...], target: tuple[int, ...]
) -> Path:
    """
    入力の場と正解の場の組を, 1 つの .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル (x が入力, y が正解)
    given: tuple[int, ...]
        入力の 1 件の形 (チャンネルの軸を含む)
    target: tuple[int, ...]
        正解の 1 件の形 (チャンネルの軸を含む)

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # 件ごとに違う値 (学習用と検証用に分けられる件数)
    generator = np.random.default_rng(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, x=generator.standard_normal((40, *given)).astype("float32"),
        y=generator.standard_normal((40, *target)).astype("float32")
    )

    return path


def array_problem(
    root: Path, given: tuple[int, ...], target: tuple[int, ...],
    export: bool = True, **options: str
) -> tuple[Path, Path]:
    """
    数値の配列から数値の配列を出す問題の設定とプロジェクトを作り, 条件が
    そろえばデータセットを書き出す関数 (本物の ML-Quest と ML-EDA)

    Parameters
    ----------
    root: Path
        データ, 問題の設定とプロジェクトを置く場所
    given: tuple[int, ...]
        入力の 1 件の形
    target: tuple[int, ...]
        正解の 1 件の形
    export: bool = True
        データセットを書き出すか (False は問題の設定の段階のまま)
    **options: str
        データの読み込みの設定 (input_axis, target_axis)

    Returns
    ----------
    found: tuple[Path, Path]
        問題の設定のファイルと, 書き出したデータセットの場所
    """
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    source = write_fields(root / "fields.npz", given, target)

    # 問題の設定の段階: 正解も出力も数値の配列, 一から学習
    problem = quest.example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        problem = quest.answer(problem, f"{PART}.{key}", "array")
    problem = quest.attach_data(
        problem, str(source), copy_to=str(root / "copies")
    )
    for key, value in [("method", "scratch"), ("target.source", "files"),
                       ("evaluation.metric", "rmse")]:
        problem = quest.answer(problem, f"{PART}.{key}", value)
    project = root / "project"
    quest.make_project(problem, project)
    start = quest.recipe_from(problem)
    start["recipe"]["split"].update(valid=0.2, test=0.2)
    problem = quest.record_project(problem, project)
    place = Path(problem["project"]["dataset"])

    # データの分析の段階: 読み込みの設定を替えて書き出す
    if export:
        load = start["load"]
        data = eda.load_data(
            load["path"], loader=load["loader"],
            **{**(load["options"] or {}), **options}
        )
        eda.export_dataset(data, start["recipe"], place)
    path = root / "store" / "heat.yaml"
    quest.save_problem(problem, path)

    return path, place


def fit_from(client: TestClient, path: Path, place: Path) -> dict[str, Any]:
    """
    データセットの入力と出力の API が返す, 数値の配列の形と雛形を読む関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    path: Path
        問題の設定のファイル
    place: Path
        書き出したデータセットの場所

    Returns
    ----------
    fit: dict[str, Any]
        array の項目 (input_shape, target_shape, example, values, note)
    """
    response = client.post("/api/dataset/inputs", json={
        "path": str(place), "problem": str(path)
    })
    assert response.status_code == 200, response.text
    fit: dict[str, Any] = response.json()["array"]

    return fit


@pytest.mark.parametrize(
    ("given", "target", "example", "values"),
    [
        pytest.param(
            (1, 16, 16), (1, 16, 16), "field_to_field_2d",
            {"channels_in": 1, "channels_out": 1, "height": 16, "width": 16},
            id="same"
        ),
        pytest.param(
            (1, 8, 8), (2, 16, 12), "field_to_field_2d",
            {"channels_in": 1, "channels_out": 2, "height": 16, "width": 12},
            id="finer"
        ),
        pytest.param(
            (1, 32), (1, 32), "field_to_field_1d",
            {"channels_in": 1, "channels_out": 1, "length": 32}, id="line"
        ),
    ]
)
def test_array_example_and_values(
    client: TestClient, tmp_path: Path, given: tuple[int, ...],
    target: tuple[int, ...], example: str, values: dict[str, int]
) -> None:
    """
    書き出した数値の配列のデータセットの形に合う雛形が, 保存先の API と
    データセットの入力の API で同じになり, 引数の値を形から求めて返し,
    その値で書き換えた定義が保存できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    given: tuple[int, ...]
        入力の 1 件の形
    target: tuple[int, ...]
        正解の 1 件の形
    example: str
        形に合う雛形
    values: dict[str, int]
        形から求めた引数の値

    Returns
    ----------
    None
    """
    path, place = array_problem(tmp_path, given, target)

    # 保存先の API は雛形を勧め, 案内は出さない
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == example
    assert response.json()["example_note"] is None

    # データセットの入力の API は同じ雛形と, 形から求めた引数の値を返す
    fit = fit_from(client, path, place)
    assert fit == {
        "input_shape": list(given), "target_shape": list(target),
        "example": example, "values": values, "note": None
    }

    # 値で書き換えた雛形は, 入力の形を入れ直せば保存できる
    spec = load_example(example)
    response = client.post("/api/templates/adapt", json={
        "spec": spec, "name": example, "values": values
    })
    assert response.status_code == 200, response.text
    spec = response.json()["spec"]
    info = client.post("/api/dataset/inputs", json={
        "path": str(place), "problem": str(path)
    }).json()
    spec["inputs"]["x"]["shape"] = info["inputs"][0]["shape"]
    response = client.put(
        "/api/project/model", json={"path": str(path), "spec": spec}
    )
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []


def test_array_example_follows_exported_dataset(
    client: TestClient, tmp_path: Path
) -> None:
    """
    データの分析の段階でチャンネルの軸の読み方を替えると, 受け渡しの
    model.example でなく, 書き出したデータセットの形で雛形を決め直すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 4 × 64 の配列は, 既定の読み方では 4 チャンネルの 64 点 (空間が 1 次元).
    # チャンネルの軸を無しにして書き出すと, 1 チャンネルの 4 × 64 (2 次元)
    quest = pytest.importorskip("ml_quest")
    path, place = array_problem(
        tmp_path, (4, 64), (4, 64), input_axis="none", target_axis="none"
    )
    assert quest.handoff(quest.load_problem(path))["model"]["example"] == (
        "field_to_field_1d"
    )
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "field_to_field_2d"
    fit = fit_from(client, path, place)
    assert fit["input_shape"] == [1, 4, 64]
    assert fit["values"] == {
        "channels_in": 1, "channels_out": 1, "height": 4, "width": 64
    }


def test_array_example_before_export(
    client: TestClient, tmp_path: Path
) -> None:
    """
    データセットを書き出す前は, 受け渡しの model.example の雛形を勧める
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き出していなければ, 保存先の API は ML-Quest が元のデータから決めた
    # 雛形をそのまま返す
    path, _ = array_problem(tmp_path, (1, 16, 16), (1, 16, 16), export=False)
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "field_to_field_2d"
    assert response.json()["example_note"] is None


def test_array_without_example(client: TestClient, tmp_path: Path) -> None:
    """
    形に合う雛形が無い数値の配列 (1 次元の入力から 2 次元の場を出す) では,
    雛形を勧めず, 自分で組めば使えることを案内し, 組んだ定義を保存できる
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    path, place = array_problem(tmp_path, (1, 32), (1, 16, 16))
    note = (
        "入力の空間は 1 次元、正解の空間は 2 次元で、次元の数が違うので、"
        "選べる雛形がありません。正解と同じ形の配列を出すモデルを自分で"
        "組み立てれば、学習と推論に使えます。"
    )
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] is None
    assert response.json()["example_note"] == note
    fit = fit_from(client, path, place)
    assert fit["example"] is None
    assert fit["values"] is None
    assert fit["note"] == note

    # 1 次元の入力を全結合で 16 × 16 に並べ直した定義は, 保存できる
    def fitted(width: int) -> dict[str, Any]:
        spec = {
            "format_version": 1, "name": "line_to_field",
            "inputs": {"x": {"shape": [4, 1, 32]}},
            "nodes": {
                "flat": {"unit": "nn.Flatten", "inputs": "x"},
                "fc": {
                    "unit": "nn.Linear",
                    "params": {"in_features": 32, "out_features": 16 * width},
                    "inputs": "flat"
                },
                "field": {
                    "unit": "op.Reshape",
                    "params": {"shape": [1, 16, width]}, "inputs": "fc"
                },
            },
            "outputs": {"y": "field"},
        }
        return spec

    response = client.put("/api/project/model", json={
        "path": str(path), "spec": fitted(16)
    })
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
