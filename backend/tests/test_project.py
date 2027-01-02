import copy
import json
import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from ml_modelcontrol import load_example, load_spec
from samples import (
    CLASSIFICATION_SAMPLE,
    EFFECT_SAMPLE,
    FORECAST_SAMPLE,
)

from ml_createarchitecture import project as project_module
from ml_createarchitecture.app import create_app
from ml_createarchitecture.project import (
    DatasetInput,
    DatasetInputs,
    DatasetOutline,
    PretrainedRef,
    dataset_output_findings,
    ignores_case,
    input_findings,
    input_kind,
    make_parents,
    output_pairs,
    output_shape,
    positive_int,
    pretrained_findings,
    pretrained_ref,
    recommended_example,
    same_file,
    unchecked_widths,
)

# 全結合だけの小さなモデルの定義
SPEC = {
    "format_version": 1,
    "name": "head",
    "inputs": {"x": {"shape": [4, 3]}},
    "nodes": {
        "fc": {
            "unit": "nn.Linear",
            "params": {"in_features": 3, "out_features": 2},
            "inputs": "x"
        }
    },
    "outputs": {"y": "fc"}
}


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


def stub_inputs(path: Any) -> dict[str, Any]:
    """
    ML-EDA の model_inputs の代わりに, 決まった結果を返す関数

    Parameters
    ----------
    path: Any
        データセットのディレクトリ (dataset.yaml の中のバージョンで振る舞いを
        変える)

    Returns
    ----------
    result: dict[str, Any]
        model_inputs と同じ形の結果
    """
    # 知らないバージョンと説明の無い場合は ML-EDA と同じ例外
    description = Path(path) / "dataset.yaml"
    if not description.is_file():
        raise FileNotFoundError(str(description))
    info = yaml.safe_load(description.read_text())
    version = info["format_version"]
    if version != 1:
        raise ValueError(f"format_version {version} は読めません")
    result = {
        "inputs": [{"name": "x", "shape": [None, 7], "dtype": "float32"}],
        "task": "classification", "target": "label",
        "classes": ["a", "b", "c"], "outputs": 3
    }
    # 説明に vocabulary があれば文の語の番号の入力 (語彙の大きさ付き)
    if "vocabulary" in info:
        result["inputs"] = [{"name": "x", "shape": [None, 16],
                             "dtype": "int64",
                             "vocabulary": info["vocabulary"]}]

    return result


def write_dataset(path: Path, version: int) -> Path:
    """
    バージョンだけを書いたデータセットの説明を作る関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    version: int
        説明のバージョン

    Returns
    ----------
    path: Path
        データセットのディレクトリ
    """
    path.mkdir(parents=True)
    (path / "dataset.yaml").write_text(f"format_version: {version}\n")

    return path


def test_dataset_inputs_stub(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データセットの入力と出す値の数を ML-EDA から読み, バッチの次元を例の
    大きさにすることを, 代わりの ML-EDA で確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 代わりの ML-EDA
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=stub_inputs)
    )
    dataset = write_dataset(tmp_path / "ds", 1)
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inputs"] == [
        {"name": "x", "shape": [4, 7], "dtype": "float32",
         "dataset_shape": [None, 7], "vocabulary": None,
         "tokenizer": None, "feature_extractor": None,
         "image_processor": None}
    ]
    assert body["target_kind"] is None
    assert body["outputs"] == 3 and body["task"] == "classification"
    assert body["classes"] == ["a", "b", "c"]
    assert body["path"] == str(dataset.resolve())

    # 知らないバージョンは ML-EDA のエラーメッセージで 422, 説明が無い場合は
    # 404
    other = write_dataset(tmp_path / "ds9", 9)
    response = client.post("/api/dataset/inputs", json={"path": str(other)})
    assert response.status_code == 422
    assert "format_version 9" in response.json()["detail"]
    empty = tmp_path / "empty"
    empty.mkdir()
    response = client.post("/api/dataset/inputs", json={"path": str(empty)})
    assert response.status_code == 404
    assert response.json()["detail"].startswith(f"データセット {empty} が見つかりません")
    assert "dataset.yaml" in response.json()["detail"]

    # 無いディレクトリは 404, 相対のパスは 422
    response = client.post(
        "/api/dataset/inputs", json={"path": str(tmp_path / "none")}
    )
    assert response.status_code == 404
    assert response.json()["detail"] == (
        f"フォルダ {tmp_path / 'none'} が見つかりません。絶対パスを確認してください。"
    )
    response = client.post("/api/dataset/inputs", json={"path": "ds"})
    assert response.status_code == 422


def test_dataset_inputs_missing_library(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-EDA が無い場合と古い場合に, 入れ方を 501 で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 入っていない場合 (import できない)
    dataset = write_dataset(tmp_path / "ds", 1)
    monkeypatch.setitem(sys.modules, "ml_eda", None)
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 501
    assert "make setup" in response.json()["detail"]

    # model_inputs の無い古いバージョン
    monkeypatch.setitem(sys.modules, "ml_eda", SimpleNamespace())
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 501
    assert "model_inputs" in response.json()["detail"]


def test_dataset_inputs_real(client: TestClient, tmp_path: Path) -> None:
    """
    本物の ML-EDA で書き出した表のデータセットから, 入力と出す値の数を
    読むことを確かめる関数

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
    # model_inputs のある ML-EDA だけ
    ml_eda = pytest.importorskip("ml_eda")
    if not hasattr(ml_eda, "model_inputs"):
        pytest.skip("ML-EDA に model_inputs がありません")

    # 3 クラスの分類の表を書き出し
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "a": rng.normal(size=60), "b": rng.normal(size=60),
        "c": rng.normal(size=60),
        "label": np.array(["x", "y", "z"] * 20)
    })
    source = tmp_path / "data.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "target": "label", "task": "classification", "steps": [],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }
    ml_eda.export_dataset(
        ml_eda.load_data(source), recipe, tmp_path / "ds"
    )

    # 入力は学習に使う列の数, 出す値の数はクラスの数
    response = client.post(
        "/api/dataset/inputs", json={"path": str(tmp_path / "ds")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["shape"] for item in body["inputs"]] == [[4, 3]]
    assert body["outputs"] == 3 and body["target"] == "label"


def test_dataset_inputs_items(client: TestClient, tmp_path: Path) -> None:
    """
    本物の ML-EDA で書き出した画像と領域のデータセット (バージョン 3) から,
    入力の形とクラスの数を読むことを確かめる関数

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
    # ファイルの組の model_inputs のある ML-EDA だけ
    ml_eda = pytest.importorskip("ml_eda")
    if not hasattr(ml_eda.pipeline, "items_model_inputs"):
        pytest.skip("ML-EDA の model_inputs がファイルの組を読みません")

    # 32 x 32 にそろえた画像と, 値 0, 1, 2 の領域の説明 (バージョン 3.
    # model_inputs は説明だけを読む)
    dataset = tmp_path / "ds"
    dataset.mkdir()
    (dataset / "dataset.yaml").write_text(yaml.safe_dump({
        "format_version": 3, "role": "predict",
        "target": {"kind": "mask", "entries": ["mask"]},
        "entries": {
            "image": {"kind": "image", "role": "input",
                      "shape": [32, 32, 3], "dtype": "uint8",
                      "steps": [{"op": "resize", "width": 32,
                                 "height": 32}]},
            "mask": {"kind": "mask", "role": "target", "shape": [32, 32],
                     "dtype": "uint8", "values": [0, 1, 2],
                     "classes": [{"value": 1, "name": "circle"},
                                 {"value": 2, "name": "square"}]},
        },
    }))

    # 入力は (バッチ, チャンネル, 高さ, 幅), 出す値は背景を含むクラスの数
    response = client.post(
        "/api/dataset/inputs", json={"path": str(tmp_path / "ds")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inputs"] == [{
        "name": "image", "shape": [4, 3, 32, 32], "dtype": "float32",
        "dataset_shape": [None, 3, 32, 32], "vocabulary": None,
        "tokenizer": None, "feature_extractor": None,
        "image_processor": None
    }]
    assert body["target_kind"] == "mask" and body["task"] is None
    assert body["outputs"] == 3 and len(body["classes"]) == 3


def make_project_dir(path: Path) -> Path:
    """
    問題の設定の無い, 学習のプロジェクトの形のディレクトリを作る関数

    Parameters
    ----------
    path: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    path: Path
        プロジェクトのディレクトリ
    """
    config = path / "configs" / "default" / "train.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "data:\n  dataset: outputs/dataset\n"
        "model:\n  spec: models/model.yaml\n"
    )

    return path


def test_project_dir_save(client: TestClient, tmp_path: Path) -> None:
    """
    記録の無いプロジェクトでは骨組みの既定の場所に保存し, 既にある場合は
    上書きを確かめることを確かめる関数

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
    # 保存先は models/model.yaml (まだ無い)
    project = make_project_dir(tmp_path / "proj")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 200, response.text
    target = response.json()
    expected = project.resolve() / "models" / "model.yaml"
    assert target["path"] == str(expected)
    assert target["source"] == "project" and target["exists"] is False

    # データセットの候補は config の data.dataset (プロジェクトから)
    assert target["dataset"] == str(project.resolve() / "outputs" / "dataset")

    # 保存 (models/ を作る) すると定義として読める
    body = {"path": str(project), "spec": SPEC}
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["path"] == str(expected)
    assert load_spec(expected)["nodes"]["fc"]["unit"] == "nn.Linear"
    assert not list(expected.parent.glob("*.tmp"))

    # 既にある場合は上書きの許しが要る (409)
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409
    changed = {**SPEC, "outputs": {"z": "fc"}}
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": changed, "overwrite": True}
    )
    assert response.status_code == 200
    assert load_spec(expected)["outputs"] == {"z": "fc"}
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.json()["exists"] is True

    # 定義として読めないものは書かない
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": {"format_version": 99},
              "overwrite": True}
    )
    assert response.status_code == 422
    assert load_spec(expected)["outputs"] == {"z": "fc"}


def test_project_target_errors(client: TestClient, tmp_path: Path) -> None:
    """
    プロジェクトでないディレクトリ, 無い場所, ファイルでない保存先を
    断ることを確かめる関数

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
    # config の無いディレクトリは 422, 無い場所は 404
    plain = tmp_path / "plain"
    plain.mkdir()
    response = client.post("/api/project/target", json={"path": str(plain)})
    assert response.status_code == 422
    assert "configs/default/train.yaml" in response.json()["detail"]
    response = client.post(
        "/api/project/target", json={"path": str(tmp_path / "none")}
    )
    assert response.status_code == 404
    assert response.json()["detail"] == (
        f"ファイルかフォルダ {tmp_path / 'none'} が見つかりません。"
    )

    # 保存先にディレクトリがある場合は 422
    project = make_project_dir(tmp_path / "proj")
    (project / "models" / "model.yaml").mkdir(parents=True)
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": SPEC, "overwrite": True}
    )
    assert response.status_code == 422


def test_project_named_target(client: TestClient, tmp_path: Path) -> None:
    """
    models/ の下の名前で保存先を選び, config を書き換えず, 規則に合わない
    名前とリンクを断ることを確かめる関数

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
    # 名前を書くと models/<名前>.yaml. 空白だけなら既定の保存先
    project = make_project_dir(tmp_path / "proj")
    config = project / "configs" / "default" / "train.yaml"
    before = config.read_text()
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "mlp"}
    )
    assert response.status_code == 200, response.text
    target = response.json()
    expected = project.resolve() / "models" / "mlp.yaml"
    assert target["path"] == str(expected)
    assert target["source"] == "name" and target["exists"] is False
    assert target["dataset"] == str(project.resolve() / "outputs" / "dataset")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "  "}
    )
    assert response.json()["source"] == "project"

    # 2 つの候補を並べて保存でき, config の model.spec は変わらない
    for name in ("mlp", "wide"):
        response = client.put(
            "/api/project/model",
            json={"path": str(project), "name": name, "spec": SPEC}
        )
        assert response.status_code == 200, response.text
    assert sorted(item.name for item in (project / "models").iterdir()) == [
        "mlp.yaml", "wide.yaml"
    ]
    assert config.read_text() == before

    # 既にある名前は上書きの許しが要る (409)
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "name": "mlp", "spec": SPEC}
    )
    assert response.status_code == 409
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "mlp"}
    )
    assert response.json()["exists"] is True

    # 規則に合わない名前 (中のディレクトリ, 外, 拡張子, 隠しファイル) は 422
    for name in ("a/b", "../x", "x.yaml", ".hidden", "a" * 65):
        response = client.put(
            "/api/project/model",
            json={"path": str(project), "name": name, "spec": SPEC}
        )
        assert response.status_code == 422, name
    assert not (tmp_path / "x.yaml").exists()

    # models/ のファイルがリンクなら 422 (中を指すリンクも)
    (project / "models" / "link.yaml").symlink_to(
        project / "models" / "wide.yaml"
    )
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "name": "link", "spec": SPEC,
              "overwrite": True}
    )
    assert response.status_code == 422
    assert "リンク" in response.json()["detail"]

    # models/ がリンクなら 422 (外のディレクトリに書かない)
    other = make_project_dir(tmp_path / "proj2")
    outside = tmp_path / "outside"
    outside.mkdir()
    (other / "models").symlink_to(outside, target_is_directory=True)
    response = client.put(
        "/api/project/model",
        json={"path": str(other), "name": "mlp", "spec": SPEC}
    )
    assert response.status_code == 422
    assert not list(outside.iterdir())


def test_project_named_sibling(client: TestClient, tmp_path: Path) -> None:
    """
    同じ名前の .yml か, 大文字と小文字だけ違うファイルがあればそこに書き,
    既定の保存先と同じ名前に目印を付けることを確かめる関数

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
    # a.yml があれば名前 a は a.yml (既にある扱い. a.yaml は作らない)
    project = make_project_dir(tmp_path / "proj").resolve()
    models = project / "models"
    models.mkdir()
    (models / "a.yml").write_text("old\n")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "a"}
    )
    assert response.status_code == 200, response.text
    target = response.json()
    assert target["path"] == str(models / "a.yml") and target["exists"]
    assert target["default"] is False
    body = {"path": str(project), "name": "a", "spec": SPEC}
    assert client.put("/api/project/model", json=body).status_code == 409
    response = client.put(
        "/api/project/model", json={**body, "overwrite": True}
    )
    assert response.status_code == 200, response.text
    assert sorted(item.name for item in models.iterdir()) == ["a.yml"]
    assert load_spec(models / "a.yml")["nodes"]["fc"]["unit"] == "nn.Linear"

    # 大文字と小文字だけ違うファイルは, 区別しないファイルシステムなら実際の
    # 名前で出す (区別するなら別のファイル)
    (models / "Wide.yaml").write_text("old\n")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "wide"}
    )
    target = response.json()
    if (models / "wide.yaml").exists():
        assert target["path"] == str(models / "Wide.yaml")
        assert target["exists"] is True
    else:
        assert target["path"] == str(models / "wide.yaml")
        assert target["exists"] is False

    # config の model.spec と同じ名前は既定の保存先と同じ目印
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "model"}
    )
    assert response.json()["default"] is True


def test_project_save_bound_target(client: TestClient, tmp_path: Path) -> None:
    """
    確かめた保存先と, 書くときに決め直した保存先が違えば, 上書きの許しが
    あっても書かない (409) ことを確かめる関数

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
    # a.yml を確かめた後に, 他から a.yaml が作られた場合
    project = make_project_dir(tmp_path / "proj").resolve()
    models = project / "models"
    models.mkdir()
    (models / "a.yml").write_text("old\n")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "a"}
    )
    checked = response.json()["path"]
    assert checked == str(models / "a.yml")
    (models / "a.yaml").write_text("other\n")
    body = {
        "path": str(project), "name": "a", "spec": SPEC, "overwrite": True,
        "target": checked
    }
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409
    assert "変わりました" in response.json()["detail"]
    assert (models / "a.yaml").read_text() == "other\n"
    assert (models / "a.yml").read_text() == "old\n"

    # 確かめ直した保存先なら書く
    response = client.put(
        "/api/project/model",
        json={**body, "target": str(models / "a.yaml")}
    )
    assert response.status_code == 200, response.text
    assert load_spec(models / "a.yaml")["nodes"]["fc"]["unit"] == "nn.Linear"

    # 確かめた後に config の model.spec が変わった場合も同じ
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    checked = response.json()["path"]
    assert checked == str(models / "model.yaml")
    (project / "configs" / "default" / "train.yaml").write_text(
        "model:\n  spec: models/a.yaml\n"
    )
    body = {"path": str(project), "spec": SPEC, "target": checked}
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409
    assert not (models / "model.yaml").exists()


def test_same_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    まだ無いファイルの同じかの判定が, 大文字と小文字を区別しない保存場所で
    大小だけ違う名前を同じとみなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        保存場所の見分けを替える

    Returns
    ----------
    None
    """
    # 保存場所の見分けは, 実際に大小を入れ替えた名前で探した結果と同じ
    folder = tmp_path / "Models"
    folder.mkdir()
    swapped = tmp_path / "mODELS"
    assert ignores_case(folder / "a.yaml") == swapped.exists()

    # 両方無く大小だけ違う名前は, 保存場所の見分けで決める
    first, second = folder / "Model.yaml", folder / "model.yaml"
    monkeypatch.setattr(project_module, "ignores_case", lambda path: True)
    assert same_file(first, second) is True
    monkeypatch.setattr(project_module, "ignores_case", lambda path: False)
    assert same_file(first, second) is False

    # 名前の違うものと, 片方だけあるものは区別する保存場所の別のファイル
    monkeypatch.setattr(project_module, "ignores_case", lambda path: True)
    assert same_file(folder / "a.yaml", second) is False
    first.write_text("x\n")
    if not second.exists():
        assert same_file(first, second) is False


def test_project_upper_suffix(client: TestClient, tmp_path: Path) -> None:
    """
    大文字の拡張子の保存先 (ML-Dashboard の候補に出ない) を断ることを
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
    # config の model.spec の拡張子が大文字
    project = make_project_dir(tmp_path / "proj").resolve()
    (project / "configs" / "default" / "train.yaml").write_text(
        "model:\n  spec: models/Net.YAML\n"
    )
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422
    assert "小文字" in response.json()["detail"]
    response = client.put(
        "/api/project/model", json={"path": str(project), "spec": SPEC}
    )
    assert response.status_code == 422
    assert not (project / "models").exists()

    # 名前の保存先が大文字の拡張子の既にあるファイルになる場合 (区別しない
    # 保存場所) も断り, 区別する保存場所なら小文字の別のファイル
    models = project / "models"
    models.mkdir()
    (models / "wide.YML").write_text("old\n")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "wide"}
    )
    if (models / "wide.yml").exists():
        assert response.status_code == 422
        assert "小文字" in response.json()["detail"]
    else:
        assert response.status_code == 200, response.text
        assert response.json()["path"] == str(models / "wide.yaml")


class StubQuest:
    def __init__(self, record: dict[str, Any]):
        # handoff が返す値を保存
        self.record = record

    def load_problem(self, path: Any) -> dict[str, Any]:
        """
        問題の設定の YAML をそのまま読む関数

        Parameters
        ----------
        path: Any
            問題の設定のファイル

        Returns
        ----------
        problem: dict[str, Any]
            読んだ値
        """
        problem: dict[str, Any] = yaml.safe_load(Path(path).read_text())

        return problem

    def column_model_example(self, problem: Any, kind: Any) -> None:
        # 列の予測のテンプレートは, このダミーでは決めない
        return None

    def column_model_applies(self, problem: Any) -> bool:
        # 列の予測のテンプレートは, このダミーでは当たらない
        return False

    def handoff(self, problem: dict[str, Any]) -> dict[str, Any]:
        """
        決まった受け渡しの値を返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)

        Returns
        ----------
        record: dict[str, Any]
            保存した値
        """
        record = self.record

        return record

    def recipe_decoding(self, recipe: Any) -> str:
        """
        文の戻し方を既定の autoregressive とみなす関数

        Parameters
        ----------
        recipe: Any
            データセットのレシピ (使わない)

        Returns
        ----------
        decoding: str
            autoregressive
        """
        decoding = "autoregressive"

        return decoding

    def recipe_model_example(self, example: Any, recipe: Any) -> Any:
        """
        受け渡しのテンプレートを替えずに返す関数

        Parameters
        ----------
        example: Any
            受け渡しの model.example
        recipe: Any
            データセットのレシピ (使わない)

        Returns
        ----------
        example: Any
            受け取ったテンプレート
        """
        return example

    def model_contract(
        self, problem: dict[str, Any], decoding: Any = None
    ) -> None:
        """
        骨組みの約束が無いとみなす関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)
        decoding: Any = None
            文の戻し方 (使わない)

        Returns
        ----------
        contract: None
            約束無し
        """
        contract = None

        return contract

    def check_model_contract(
        self, problem: dict[str, Any], spec: Any, widths: Any = None,
        decoding: Any = None
    ) -> list[dict[str, Any]]:
        """
        約束の無い骨組みの確認 (合わない所無し) を返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)
        spec: Any
            定義 (使わない)
        widths: Any = None
            最後の大きさの数 (使わない)
        decoding: Any = None
            文の戻し方 (使わない)

        Returns
        ----------
        found: list[dict[str, Any]]
            空の並び
        """
        found: list[dict[str, Any]] = []

        return found


def test_problem_record(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の設定の記録 (model.project_model_spec) の保存先に書き, プロジェ
    クトの外と記録の無い問題の設定を断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 記録の保存先 (config の既定と違う名前) とデータセットの場所を返す
    project = make_project_dir(tmp_path / "proj").resolve()
    problem = tmp_path / "store" / "sales.yaml"
    problem.parent.mkdir()
    problem.write_text("name: sales\n")
    spec_path = project / "models" / "custom.yaml"
    record = {
        "model": {"project_model_spec": str(spec_path)},
        "data": {"project_dataset": str(project / "outputs" / "dataset")},
        "project": {"path": str(project)}
    }
    monkeypatch.setitem(sys.modules, "ml_quest", StubQuest(record))
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 200, response.text
    target = response.json()
    assert target["path"] == str(spec_path) and target["source"] == "problem"
    assert target["dataset"] == str(project / "outputs" / "dataset")
    assert target["problem"] == "sales"
    assert target["problem_path"] == str(problem.resolve())
    assert target["example"] is None
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": SPEC}
    )
    assert response.status_code == 200 and spec_path.is_file()

    # プロジェクトの中の problem.yaml の記録も同じ保存先
    (project / "problem.yaml").write_text("name: sales\n")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.json()["path"] == str(spec_path)
    assert response.json()["problem_path"] == str(project / "problem.yaml")

    # 名前を書くと, 記録のプロジェクトの models/<名前>.yaml
    response = client.post(
        "/api/project/target", json={"path": str(problem), "name": "cnn"}
    )
    assert response.json()["path"] == str(project / "models" / "cnn.yaml")
    assert response.json()["problem"] == "sales"

    # 役割に合うテンプレートの名前を渡す (名前の保存先でも. 異常の検知の
    # 自己符号化器も). 同梱の例に無い名前と名前でない値は渡さない (開けない
    # テンプレートを出さないため)
    for example in ("unet_segmentation", "tabular_autoencoder"):
        record["model"]["example"] = example
        for name, path in ((None, spec_path),
                           ("cnn", project / "models" / "cnn.yaml")):
            response = client.post(
                "/api/project/target",
                json={"path": str(problem), "name": name}
            )
            assert response.json()["example"] == example
            assert response.json()["path"] == str(path)
    for value in ("no_such_example", 3, ["unet_segmentation"]):
        record["model"]["example"] = value
        response = client.post(
            "/api/project/target", json={"path": str(problem)}
        )
        assert response.status_code == 200, response.text
        assert response.json()["example"] is None
    record["model"].pop("example")

    # プロジェクトの外を指す記録は 422
    record["model"]["project_model_spec"] = str(tmp_path / "other.yaml")
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 422
    assert "外" in response.json()["detail"]
    response = client.post(
        "/api/project/target", json={"path": str(problem), "name": "cnn"}
    )
    assert response.status_code == 422

    # 記録の無い問題の設定のファイルは 422. プロジェクトの中の記録の無い
    # problem.yaml は骨組みの既定
    record["model"] = {}
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 422
    assert "書き出してありますが" in response.json()["detail"]
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.json()["path"] == str(project / "models" / "model.yaml")


def test_problem_real(client: TestClient, tmp_path: Path) -> None:
    """
    本物の ML-Quest が書き出した骨組みのプロジェクトに保存することを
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
    # 例の問題の設定から骨組みを書き出し
    ml_quest = pytest.importorskip("ml_quest")
    problem = ml_quest.example_problem(next(iter(ml_quest.EXAMPLES)))
    project = tmp_path / "proj"
    ml_quest.make_project(problem, project)

    # 保存先は config の model.spec (記録があればそれも同じ場所)
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 200, response.text
    expected = project.resolve() / "models" / "model.yaml"
    assert response.json()["path"] == str(expected)
    response = client.put(
        "/api/project/model", json={"path": str(project), "spec": SPEC}
    )
    assert response.status_code == 200 and expected.is_file()


def test_dataset_inputs_odd_values(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数の目的の列の名前は文字列にし, 形の崩れた値は 422 にすることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 目的の列の名前が数, クラスがリストでない結果
    result: dict[str, Any] = {
        "inputs": [{"name": "x", "shape": [None, 2], "dtype": "float32"}],
        "task": "regression", "target": 0, "classes": "a",
        "outputs": 1
    }
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=StubInputs(result))
    )
    dataset = write_dataset(tmp_path / "ds", 1)
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["target"] == "0"
    assert response.json()["classes"] is None

    # 形が数でない場合は 422
    result["inputs"] = [{"name": "x", "shape": ["a"], "dtype": "float32"}]
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 422


class StubInputs:
    def __init__(self, result: dict[str, Any]):
        # 返す結果を保存
        self.result = result

    def __call__(self, path: Any) -> dict[str, Any]:
        """
        決まった結果を返す関数

        Parameters
        ----------
        path: Any
            データセットのディレクトリ (使わない)

        Returns
        ----------
        result: dict[str, Any]
            保存した結果
        """
        result = self.result

        return result


def test_project_symlink_and_mode(client: TestClient, tmp_path: Path) -> None:
    """
    プロジェクトの外を指す models のリンクを断り, 書いたファイルが普通の
    権限になることを確かめる関数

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
    # 外を指すリンクの models は 422
    project = make_project_dir(tmp_path / "proj")
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / "models").symlink_to(outside, target_is_directory=True)
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422
    assert "外" in response.json()["detail"]

    # 普通のプロジェクトでは, 本人以外も読める権限で書く
    other = make_project_dir(tmp_path / "proj2")
    response = client.put(
        "/api/project/model", json={"path": str(other), "spec": SPEC}
    )
    assert response.status_code == 200
    mode = (other / "models" / "model.yaml").stat().st_mode & 0o777
    assert mode & 0o044


@pytest.mark.parametrize(
    "text",
    ["model:\n  spec: models/model.yaml\n", "data: [1, 2\n", "data: 3\n"]
)
def test_project_dir_without_dataset(
    client: TestClient, tmp_path: Path, text: str
) -> None:
    """
    config に data.dataset が無いか読めない記録の無いプロジェクトでは,
    データセットの候補を出さずに保存先を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    text: str
        config の中身

    Returns
    ----------
    None
    """
    project = make_project_dir(tmp_path / "proj")
    (project / "configs" / "default" / "train.yaml").write_text(text)
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["dataset"] is None


def test_problem_record_guards(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    記録のプロジェクトが学習のプロジェクトでない場合と, 消したプロジェ
    クトの場合に書かないこと, 記録の無いプロジェクトでは config の
    model.spec に書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # config の無い場所を指す記録 (手で書いた問題の設定など) は 422
    other = (tmp_path / "home").resolve()
    (other / ".config").mkdir(parents=True)
    victim = other / ".config" / "x.yaml"
    victim.write_text("keep: true\n")
    problem = tmp_path / "store" / "p.yaml"
    problem.parent.mkdir()
    problem.write_text("name: p\n")
    record = {
        "model": {"project_model_spec": str(victim)},
        "data": {},
        "project": {"path": str(other)}
    }
    monkeypatch.setitem(sys.modules, "ml_quest", StubQuest(record))
    response = client.put(
        "/api/project/model",
        json={"path": str(problem), "spec": SPEC, "overwrite": True}
    )
    assert response.status_code == 422
    assert victim.read_text() == "keep: true\n"

    # 消したプロジェクトの場所を作り直さない
    gone = (tmp_path / "gone").resolve()
    record["model"] = {"project_model_spec": str(gone / "models" / "m.yaml")}
    record["project"] = {"path": str(gone)}
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": SPEC}
    )
    assert response.status_code == 422 and not gone.exists()

    # 記録の無いプロジェクトは config の model.spec に書く
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    config.write_text(
        "data:\n  dataset: outputs/dataset\n"
        "model:\n  spec: models/other.yaml\n"
    )
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.json()["path"] == str(project / "models" / "other.yaml")


@pytest.mark.parametrize(
    "spec", [
        "configs/default/train.yaml", "configs/other.yaml",
        "Configs/new/model.yaml"
    ]
)
def test_project_refuses_configs(
    client: TestClient, tmp_path: Path, spec: str
) -> None:
    """
    config の model.spec が学習の設定のディレクトリ (configs/) を指す
    場合に, 確認も保存も断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    spec: str
        config の model.spec

    Returns
    ----------
    None
    """
    # config そのものも, configs/ の下の別のファイルも 422 で書かない
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    text = f"data:\n  dataset: outputs/dataset\nmodel:\n  spec: {spec}\n"
    config.write_text(text)
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422
    assert "configs/" in response.json()["detail"]
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": SPEC, "overwrite": True}
    )
    assert response.status_code == 422
    assert config.read_text() == text
    assert sorted(path.name for path in project.iterdir()) == ["configs"]


@pytest.mark.parametrize(
    "spec, word", [
        ("problem.yaml", "problem.yaml"), ("Problem.YAML", "problem.yaml"),
        ("data/model.yaml", "data/"), ("DATA/new/model.yaml", "data/"),
        ("outputs/dataset/dataset.yaml", "outputs/"),
        ("outputs/model.yml", "outputs/")
    ]
)
def test_project_refuses_reserved(
    client: TestClient, tmp_path: Path, spec: str, word: str
) -> None:
    """
    config の model.spec がプロジェクトの直下の problem.yaml か, data/
    か outputs/ の中を指す場合に, 確認も保存も断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    spec: str
        config の model.spec
    word: str
        断る理由に出る名前

    Returns
    ----------
    None
    """
    # 確認の時点で理由を付けて断り, 何も書かない
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    config.write_text(f"model:\n  spec: {spec}\n")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422
    assert word in response.json()["detail"]
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": SPEC, "overwrite": True}
    )
    assert response.status_code == 422
    assert sorted(path.name for path in project.iterdir()) == ["configs"]


def test_project_reserved_names_elsewhere(
    client: TestClient, tmp_path: Path
) -> None:
    """
    直下でない problem.yaml と, data か outputs で始まる別の名前には
    書けることを確かめる関数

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
    # 断るのは直下の problem.yaml と, data/ と outputs/ の中だけ
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    for spec in ("models/problem.yaml", "data.yaml", "outputs2/m.yaml"):
        config.write_text(f"model:\n  spec: {spec}\n")
        response = client.put(
            "/api/project/model", json={"path": str(project), "spec": SPEC}
        )
        assert response.status_code == 200, response.text
        assert (project / spec).is_file()


@pytest.mark.parametrize(
    "spec, blocker", [
        ("models/a/model.yaml", "models"),
        ("models/a/b/model.yaml", "models/a"),
    ]
)
def test_project_parent_is_file(
    client: TestClient, tmp_path: Path, spec: str, blocker: str
) -> None:
    """
    保存先までの途中の名前がファイルの場合に, 確認の時点で断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    spec: str
        config の model.spec
    blocker: str
        途中に置くファイル

    Returns
    ----------
    None
    """
    # 途中のファイルを理由に出し, 保存も 500 でなく 422 にする
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    config.write_text(f"model:\n  spec: {spec}\n")
    (project / blocker).parent.mkdir(parents=True, exist_ok=True)
    (project / blocker).write_text("x")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422
    assert str(project / blocker) in response.json()["detail"]
    response = client.put(
        "/api/project/model",
        json={"path": str(project), "spec": SPEC, "overwrite": True}
    )
    assert response.status_code == 422
    assert (project / blocker).read_text() == "x"

    # 壊れたリンクも同じ
    (project / blocker).unlink()
    (project / blocker).symlink_to(tmp_path / "missing")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 422


def test_project_named_models_file(client: TestClient, tmp_path: Path) -> None:
    """
    名前で選ぶ保存先で models がファイルの場合に, 確認の時点で断る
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
    # models/<名前>.yaml の途中の models がファイル
    project = make_project_dir(tmp_path / "proj").resolve()
    (project / "models").write_text("x")
    response = client.post(
        "/api/project/target", json={"path": str(project), "name": "cand"}
    )
    assert response.status_code == 422
    assert "フォルダではありません" in response.json()["detail"]


def test_project_deep_spec(client: TestClient, tmp_path: Path) -> None:
    """
    2 段以上の深さの保存先では, プロジェクトの中の無いディレクトリだけを
    作り, 外には作らないことを確かめる関数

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
    # models/a/b/ を順に作って書く
    project = make_project_dir(tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    config.write_text("model:\n  spec: models/a/b/model.yaml\n")
    response = client.put(
        "/api/project/model", json={"path": str(project), "spec": SPEC}
    )
    assert response.status_code == 200, response.text
    expected = project / "models" / "a" / "b" / "model.yaml"
    assert response.json()["path"] == str(expected)
    assert load_spec(expected)["nodes"]["fc"]["unit"] == "nn.Linear"

    # プロジェクトの外の場所と, 無いプロジェクトには作らない
    outside = tmp_path / "outside" / "x" / "m.yaml"
    with pytest.raises(HTTPException) as caught:
        make_parents(outside, str(project))
    assert caught.value.status_code == 422
    gone = tmp_path / "gone"
    with pytest.raises(HTTPException):
        make_parents(gone / "models" / "m.yaml", str(gone))
    assert not (tmp_path / "outside").exists() and not gone.exists()


def save_problem(
    quest: Any, home: Path, name: str, problem: dict[str, Any]
) -> Path:
    """
    問題の設定を, ML-Pathfinder の保存場所の形で保存する関数

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール
    home: Path
        ML-Pathfinder の保存場所
    name: str
        問題の設定の識別子 (ディレクトリの名前)
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    path: Path
        保存した problem.yaml
    """
    path = home / "problems" / name / "problem.yaml"
    quest.save_problem(problem, path)

    return path


def test_list_problems(client: TestClient, tmp_path: Path) -> None:
    """
    ML-Pathfinder の保存場所の問題の設定を並べ, プロジェクトを書き出した
    ものだけを使えるとし, 他は理由を付けることを確かめる関数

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
    # 保存場所が無ければ空
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "root": str(home.resolve() / "problems"), "problems": [],
        "error": None
    }

    # 書き出したもの, 書き出していないもの, 読めないもの, 問題の設定で
    # ないもの
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    recorded = save_problem(
        quest, home, "a", quest.record_project(problem, project)
    )
    save_problem(quest, home, "b", problem)
    no_spec = quest.record_project(problem, project)
    no_spec["project"]["model_spec"] = None
    save_problem(quest, home, "f", no_spec)
    broken = home / "problems" / "c" / "problem.yaml"
    broken.parent.mkdir()
    broken.write_text("name: [\n")
    other = home / "problems" / "d" / "problem.yaml"
    other.parent.mkdir()
    other.write_text("format_version: 2\n")
    (home / "problems" / "e").mkdir()
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert sorted(entries) == ["a", "b", "c", "d", "f"]

    # 書き出したものは保存先, プロジェクト, データセットの場所を持ち,
    # 「プロジェクトに保存」で確かめるのと同じ保存先
    first = entries["a"]
    assert first["usable"] is True and first["reason"] is None
    assert first["name"] == problem["name"] and first["created_at"]
    assert first["project"] == str(project.resolve())
    assert first["dataset"] == str(project.resolve() / "outputs" / "dataset")
    assert first["composed"] is False
    response = client.post(
        "/api/project/target", json={"path": str(recorded)}
    )
    assert response.json()["path"] == first["target"]
    assert first["target"].endswith("models/model.yaml")

    # 他は使えず, 理由が付く
    assert entries["b"]["usable"] is False
    assert "書き出していません" in entries["b"]["reason"]

    # 書き出してあり, 定義の保存場所の記録だけが無いものは, その理由
    assert entries["f"]["usable"] is False
    assert "書き出していません" not in entries["f"]["reason"]
    assert "書き出してありますが" in entries["f"]["reason"]
    assert str(project.resolve()) in entries["f"]["reason"]
    response = client.post(
        "/api/project/target",
        json={"path": entries["f"]["path"]}
    )
    assert response.status_code == 422
    assert "書き出してありますが" in response.json()["detail"]
    response = client.post(
        "/api/project/target", json={"path": entries["b"]["path"]}
    )
    assert response.status_code == 422
    assert "書き出していません" in response.json()["detail"]
    assert "読めません" in entries["c"]["reason"]
    assert "問題のファイルではありません" in entries["d"]["reason"]
    assert entries["d"]["name"] == "d"

    # config に networks があれば, 式で組み立てる課題
    config = project / "configs" / "default" / "train.yaml"
    config.write_text(
        config.read_text() + "networks:\n  u: {spec: models/u.yaml}\n"
    )
    response = client.get("/api/problems")
    assert [entry["composed"] for entry in response.json()["problems"]
            if entry["path"] == str(recorded)] == [True]

    # 記録のプロジェクトを消すと, 使えなくなり理由が付く
    config.unlink()
    response = client.get("/api/problems")
    first = next(
        entry for entry in response.json()["problems"]
        if entry["path"] == str(recorded)
    )
    assert first["usable"] is False and "問題の設定の段階" in first["reason"]


def test_list_problems_with_chained(
    client: TestClient, tmp_path: Path
) -> None:
    """
    保存場所に段に分けた問題があっても一覧を返し, その問題は理由を付けて
    使えないとすることを確かめる関数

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
    # 書き出した段が 1 つの問題と, 段に分けた問題
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    save_problem(quest, home, "a", quest.record_project(problem, project))
    save_problem(quest, home, "b", quest.add_part(problem, "判定"))

    # 段を選ばないときも, 別の問題の段を選んだときも, 一覧は止まらない
    for headers in ({}, {"x-ml-part": quote("無い段")}):
        response = client.get("/api/problems", headers=headers)
        assert response.status_code == 200, response.text
        entries = {
            Path(entry["path"]).parent.name: entry
            for entry in response.json()["problems"]
        }
        assert entries["a"]["usable"] is True
        assert entries["b"]["usable"] is False
        assert entries["b"]["reason"] == (
            "段に分けた問題です。ML-Studio でこの問題を選ぶと開けます。"
        )


def test_list_problems_reads_each_file_once(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の一覧が, 変わらない problem.yaml を読み直さず, 変えたファイルは
    読み直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 3 つの問題を置き, 読み込みの回数を数える
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    recorded = quest.record_project(problem, project)
    paths = [save_problem(quest, home, name, recorded) for name in "abc"]
    reads: list[Path] = []
    original = quest.load_problem

    def counting(path: Any) -> Any:
        reads.append(Path(path))
        return original(path)

    monkeypatch.setattr(quest, "load_problem", counting)
    first = client.get("/api/problems").json()
    # 1 つの問題を 1 回だけ読む (一覧の 1 件の読み込みと保存先の確認で 2
    # 回読まない)
    assert sorted(reads) == sorted(paths)

    # 変えていなければ読み直さず, 同じ結果
    reads.clear()
    assert client.get("/api/problems").json() == first
    assert reads == []

    # 1 つ書き換えたら, そのファイルだけ読み直す
    renamed = dict(recorded, name="書き換えた問題")
    quest.save_problem(renamed, paths[1])
    again = client.get("/api/problems").json()
    assert reads == [paths[1]]
    assert "書き換えた問題" in [item["name"] for item in again["problems"]]


def test_problem_cache_reuses_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の設定の記憶が handoff も使い回し, 上限を超えたら全て捨て, 読めない
    問題と読む間に変わった問題をキャッシュしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_createarchitecture import project as module

    quest = pytest.importorskip("ml_quest")
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    path = save_problem(quest, tmp_path / "pathfinder", "a", problem)
    monkeypatch.setattr(module, "PROBLEM_CACHE", {})
    loads: list[int] = []
    handoffs: list[int] = []
    load, handoff = quest.load_problem, quest.handoff

    def counting_load(target: Any) -> Any:
        loads.append(1)
        return load(target)

    def counting_handoff(value: Any) -> Any:
        handoffs.append(1)
        return handoff(value)

    monkeypatch.setattr(quest, "load_problem", counting_load)
    monkeypatch.setattr(quest, "handoff", counting_handoff)

    # handoff は 1 回求めたら使い回す (読み込みも 1 回)
    first = module.read_cached_problem(quest, path, with_stages=True)
    second = module.read_cached_problem(quest, path, with_stages=True)
    assert first == second and first[1]
    assert first[0] is not second[0] and first[1] is not second[1]
    assert (len(loads), len(handoffs)) == (1, 1)
    # 先に問題だけ読んでいても, 後から handoff を足せる
    other = save_problem(quest, tmp_path / "pathfinder", "b", problem)
    module.read_cached_problem(quest, other)
    assert module.read_cached_problem(quest, other, with_stages=True)[1]
    assert (len(loads), len(handoffs)) == (2, 2)

    # 返した物を書き換えても, 次に読んだ物は元のまま (キャッシュした物のコピーを返す)
    again = module.read_cached_problem(quest, path, with_stages=True)
    again[0]["name"] = "書き換えた"
    again[1].clear()
    fresh = module.read_cached_problem(quest, path, with_stages=True)
    assert fresh[0]["name"] != "書き換えた" and fresh[1]
    assert (len(loads), len(handoffs)) == (2, 2)

    # 上限を超えたら全て捨てる
    monkeypatch.setattr(module, "PROBLEM_CACHE_LIMIT", 2)
    third = save_problem(quest, tmp_path / "pathfinder", "c", problem)
    module.read_cached_problem(quest, third)
    assert len(module.PROBLEM_CACHE) == 1

    # 読めない問題はキャッシュしない
    broken = tmp_path / "pathfinder" / "problems" / "d" / "problem.yaml"
    broken.parent.mkdir(parents=True)
    broken.write_text("{ 壊れた", encoding="utf-8")
    before = len(module.PROBLEM_CACHE)
    for _ in range(2):
        with pytest.raises(module.READ_ERRORS):
            module.read_cached_problem(quest, broken)
    assert len(module.PROBLEM_CACHE) == before

    # 読む間にファイルが変わったらキャッシュしない
    monkeypatch.setattr(module, "PROBLEM_CACHE", {})

    def changing(target: Any) -> Any:
        result = load(target)
        Path(target).write_text(
            Path(target).read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )
        return result

    monkeypatch.setattr(quest, "load_problem", changing)
    module.read_cached_problem(quest, path)
    assert module.PROBLEM_CACHE == {}


def rank_problem(quest: Any) -> dict[str, Any]:
    """
    見本の課題から, 並べる役割を一から学習する問題の設定を作る関数

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (テンプレートは two_tower_retrieval. 反応の表の列は member,
        item_id, ts, qty)
    """
    # 見本の役割を作り直す (ML-Quest のテストの役割の入れ替えと同じ)
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = quest.answer(
        problem, "information.columns", ["member", "item_id", "ts", "qty"]
    )
    answers = [
        ("role", "rank"), ("what", "試しの出力"),
        ("baseline", "今のやり方"),
        ("unit", "query"), ("output", "ranking"),
        ("target.source", "feedback"), ("method", "scratch"),
        ("evaluation.metric", "ndcg"), ("rank.user", "member"),
        ("rank.item", "item_id"), ("rank.time", "ts"),
        ("rank.reaction", "qty"), ("rank.k", 5)
    ]
    for key, value in answers:
        problem = quest.answer(problem, f"ml.parts.0.{key}", value)

    return problem


def test_problem_example(client: TestClient, tmp_path: Path) -> None:
    """
    本物の ML-Quest の受け渡しのテンプレートの名前を, 一覧と保存先に渡すことを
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
    # 並べるを一から学習するものと, 見本 (表の列の予測. テンプレート無し)
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    example = quest.example_problem(next(iter(quest.EXAMPLES)))
    project = tmp_path / "proj"
    quest.make_project(example, project)
    rank = save_problem(
        quest, home, "rank",
        quest.record_project(rank_problem(quest), project)
    )
    save_problem(quest, home, "column", quest.record_project(example, project))
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert entries["rank"]["usable"] is True
    assert entries["rank"]["example"] == "two_tower_retrieval"
    assert entries["column"]["example"] is None

    # 保存先の確認でも同じ名前 (保存先と出力の大きさの受け取りは変えない)
    response = client.post("/api/project/target", json={"path": str(rank)})
    assert response.status_code == 200, response.text
    target = response.json()
    assert target["example"] == "two_tower_retrieval"
    assert target["path"] == entries["rank"]["target"]
    assert target["source"] == "problem" and target["exists"] is False



def test_column_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    一から学習する列の予測のテンプレートを, データセットの入力で選ぶことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の入力の求め方を差し替える

    Returns
    ----------
    None
    """
    # 入力の形を返すだけの ML-EDA (読めない場合は ValueError)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    inputs: list[dict[str, Any]] = []

    def model_inputs(path: Path) -> dict[str, Any]:
        if not inputs:
            raise ValueError("読めません")
        return {"inputs": inputs}

    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=model_inputs)
    )
    quest = pytest.importorskip("ml_quest")
    classification = quest.example_problem(CLASSIFICATION_SAMPLE)

    def stages(**changes: Any) -> dict[str, Any]:
        return {
            "model": {"example": None},
            "data": {"project_dataset": str(dataset)},
            **changes,
        }

    # 画像の分類は cnn_classifier, 表の分類は mlp (判定は ML-Quest の
    # column_model_example. 表の回帰の例は ML-Quest の見本に無いので, 判定の
    # 表は ML-Quest のテストで確かめる)
    inputs[:] = [{"name": "image", "shape": [None, 1, 28, 28]}]
    assert recommended_example(classification, stages()) == "cnn_classifier"
    inputs[:] = [{"name": "x", "shape": [None, 5]}]
    assert recommended_example(classification, stages()) == "mlp"

    # 重みを元に学ぶ作り方では, 画像の分類と音声の分類は学習済みの重みを読む
    # テンプレート (pretrained_image_classifier, pretrained_audio_classifier). 表の
    # 分類はテンプレート無し
    for method in ("head", "partial", "finetune"):
        based = quest.answer(classification, f"{quest.PART}.method", method)
        inputs[:] = [{"name": "image", "shape": [None, 3, 32, 32]}]
        assert recommended_example(based, stages()) == (
            "pretrained_image_classifier"
        )
        inputs[:] = [{"name": "x", "shape": [None, 5]}]
        assert recommended_example(based, stages()) is None
        # 学習済みのモデルの特徴の抽出で書き出した音声は, 音声の分類のテンプレート
        inputs[:] = [{"name": "input_features", "shape": [None, 80, 3000],
                      "feature_extractor": {"model": "openai/whisper-tiny"}}]
        assert recommended_example(based, stages()) == (
            "pretrained_audio_classifier"
        )
    # 一から学習の音声の分類はテンプレート無し (ML-Quest の表に無い)
    assert recommended_example(classification, stages()) is None

    # 学習済みのモデルの画像の前処理器で書き出した画像は, 同じモデルを読む
    # テンプレート (torchvision のテンプレートは前処理と重みのモデルが合わないため).
    # 一から学習では替えない
    recipe = dataset / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "item_steps": [{"op": "pretrained_image_processor",
                        "model": "google/vit-base-patch16-224"}]
    }))
    inputs[:] = [{"name": "pixel_values", "shape": [None, 3, 224, 224],
                  "image_processor": {"model": "google/vit-base-patch16-224"}}]
    for method in ("head", "partial", "finetune"):
        based = quest.answer(classification, f"{quest.PART}.method", method)
        assert recommended_example(based, stages()) == "hf_image_classifier"
        based = quest.answer(based, f"{quest.PART}.task", "regression")
        assert recommended_example(based, stages()) == "hf_image_regressor"
    assert recommended_example(classification, stages()) == "cnn_classifier"
    recipe.unlink()
    inputs[:] = [{"name": "x", "shape": [None, 5]}]

    # タスクを回帰にした問題: 表の回帰は mlp, 画像の回帰はテンプレート無し
    regression = quest.answer(classification, f"{quest.PART}.task", "regression")
    assert recommended_example(regression, stages()) == "mlp"
    inputs[:] = [{"name": "image", "shape": [None, 1, 28, 28]}]
    assert recommended_example(regression, stages()) is None
    inputs[:] = [{"name": "x", "shape": [None, 5]}]

    # 時系列の予測 (総菜を作る量) は表なら mlp, 画像ならテンプレート無し
    forecast = quest.example_problem(FORECAST_SAMPLE)
    assert recommended_example(forecast, stages()) == "mlp"
    inputs[:] = [{"name": "image", "shape": [None, 1, 28, 28]}]
    assert recommended_example(forecast, stages()) is None
    inputs[:] = [{"name": "x", "shape": [None, 5]}]

    # 列でない正解はテンプレート無し
    assert recommended_example(
        quest.example_problem(EFFECT_SAMPLE), stages()
    ) is None

    # 選べなくなった作り方 (学習済みのモデルをそのまま) の答えが残る古い問題も
    # テンプレート無し (答える関数は選べない作り方を断るので, 値を直接書く)
    retired = copy.deepcopy(classification)
    retired["ml"]["parts"][0]["method"] = "pretrained"
    assert recommended_example(retired, stages()) is None

    # 自前の語彙の文は ML-Quest の文のテンプレート (lstm_classifier) を引く
    vocabulary = [{"name": "tokens", "shape": [None, 5], "vocabulary": 9}]
    inputs[:] = vocabulary
    assert recommended_example(classification, stages()) == "lstm_classifier"

    # 学習済みのモデルの tokenizer の文は, 一から学習ではテンプレート無し (2 つの入力
    # を lstm_classifier が読まないため)
    tokenized = [
        {"name": "input_ids", "shape": [None, 8], "dtype": "int64", "row": 0,
         "tokenizer": {"model": "bert-base-uncased", "revision": "main"}},
        {"name": "attention_mask", "shape": [None, 8], "dtype": "int64",
         "row": 1},
    ]
    inputs[:] = tokenized
    assert recommended_example(classification, stages()) is None

    # 学習済みの重みを元に学ぶ作り方では, tokenizer の文に ML-Quest の学習済みの
    # 重みの文のテンプレートを勧め, 自前の語彙の文には勧めない (学習済みのモデルは
    # 自前の語彙の番号を読めないため)
    text_example = quest.column_model_example(
        quest.answer(classification, f"{quest.PART}.method", "head"), "text"
    )
    assert text_example == "bert_classifier"
    for method in ("head", "partial", "finetune"):
        based = quest.answer(classification, f"{quest.PART}.method", method)
        inputs[:] = tokenized
        assert recommended_example(based, stages()) == text_example
        inputs[:] = vocabulary
        assert recommended_example(based, stages()) is None

    # 入力が 2 つ, 読めない, データセットが無い場合はテンプレート無し
    inputs[:] = [{"name": "a", "shape": [None, 5]},
                 {"name": "b", "shape": [None, 5]}]
    assert recommended_example(classification, stages()) is None
    inputs.clear()
    assert recommended_example(classification, stages()) is None
    inputs[:] = [{"name": "x", "shape": [None, 5]}]
    missing = stages()
    missing["data"]["project_dataset"] = str(tmp_path / "none")
    assert recommended_example(classification, missing) is None
    missing["data"]["project_dataset"] = "relative/dataset"
    assert recommended_example(classification, missing) is None

    # ML-Quest のテンプレートを先に使う
    record = stages()
    record["model"]["example"] = "unet_segmentation"
    assert recommended_example(classification, record) == "unet_segmentation"

    # 文字起こしのテンプレートは, 記録のデータセットのレシピの文の戻し方で ML-Quest
    # の recipe_model_example が決め直す (CTC なら CTC の例. レシピが無い
    # か, 1 語ずつ生成する戻し方なら受け渡しの例のまま)
    record["model"]["example"] = "pretrained_speech_to_text"
    assert recommended_example(classification, record) == (
        "pretrained_speech_to_text"
    )
    for decoding, expected in (
        ("ctc", "pretrained_speech_to_text_ctc"),
        ("autoregressive", "pretrained_speech_to_text"),
    ):
        (dataset / "recipe.yaml").write_text(yaml.safe_dump({
            "target_steps": [{"op": "pretrained_tokenizer",
                              "state": {"decoding": decoding}}]
        }))
        assert recommended_example(classification, record) == expected
    # 読めないレシピは無いものとみなす
    (dataset / "recipe.yaml").write_text("[壊れた")
    assert recommended_example(classification, record) == (
        "pretrained_speech_to_text"
    )


def test_pretrained_ref() -> None:
    """
    model_inputs の前処理 (tokenizer, feature_extractor, image_processor)
    を, 名前のあるものだけモデルの名前と revision にすることを確かめる関数

    Returns
    ----------
    None
    """
    # 名前と revision があればそのまま. revision が無いか空なら無し
    ref = pretrained_ref({"model": "bert-base-uncased", "revision": "v1"})
    assert ref is not None
    assert (ref.model, ref.revision) == ("bert-base-uncased", "v1")
    ref = pretrained_ref({"model": "bert-base-uncased", "revision": ""})
    assert ref is not None and ref.revision is None

    # 名前の無いものと辞書でないものは無し
    for value in (None, {}, {"model": ""}, {"model": 3}, "bert"):
        assert pretrained_ref(value) is None, value

    # 応答の入力に入る (画面が部品の model_name をそろえるため)
    item = DatasetInput(
        name="input_ids", shape=[4, 8], dtype="int64",
        tokenizer=pretrained_ref({"model": "bert-base-uncased"})
    )
    assert item.model_dump()["tokenizer"] == {
        "model": "bert-base-uncased", "revision": None
    }
    item = DatasetInput(
        name="input_features", shape=[4, 80, 3000], dtype="float32",
        feature_extractor=pretrained_ref({"model": "openai/whisper-tiny"})
    )
    assert item.model_dump()["feature_extractor"] == {
        "model": "openai/whisper-tiny", "revision": None
    }
    item = DatasetInput(
        name="pixel_values", shape=[4, 3, 224, 224], dtype="float32",
        image_processor=pretrained_ref({"model": VIT_GPT2.model})
    )
    assert item.model_dump()["image_processor"] == {
        "model": VIT_GPT2.model, "revision": None
    }


def test_input_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データセットの入力の形から, 画像, 文, 点群, 音声, 表を見分けることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の入力の求め方を差し替える

    Returns
    ----------
    None
    """
    # 入力の形を返すだけの ML-EDA
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    inputs: list[dict[str, Any]] = []
    monkeypatch.setitem(
        sys.modules, "ml_eda",
        SimpleNamespace(model_inputs=lambda path: {"inputs": inputs})
    )

    # (バッチ, 点の数, 3) の float32 は点群. 他の 3 次元は見分けない
    cases = [
        ({"shape": [None, 1024, 3], "dtype": "float32"}, "pointcloud"),
        ({"shape": [None, 1024, 6], "dtype": "float32"}, None),
        ({"shape": [None, 1024, 3], "dtype": "int64"}, None),
        ({"shape": [None, 1, 28, 28], "dtype": "float32"}, "image"),
        ({"shape": [None, 5], "dtype": "int64", "vocabulary": 9}, "text"),
        ({"shape": [None, 5], "dtype": "float32"}, "table"),
    ]
    for item, kind in cases:
        inputs[:] = [{"name": "x", **item}]
        assert input_kind(dataset) == kind, item

    # 学習済みのモデルの tokenizer の文 (input_ids と attention_mask の 2 つで,
    # input_ids が tokenizer を持つ). tokenizer が無いか名前が違えば見分けない
    ids = {"name": "input_ids", "shape": [None, 8], "dtype": "int64",
           "tokenizer": {"model": "bert-base-uncased", "revision": "main"}}
    mask = {"name": "attention_mask", "shape": [None, 8], "dtype": "int64"}
    inputs[:] = [ids, mask]
    assert input_kind(dataset) == "pretrained_text"
    inputs[:] = [{**ids, "tokenizer": None}, mask]
    assert input_kind(dataset) is None
    inputs[:] = [mask, ids]
    assert input_kind(dataset) is None
    inputs[:] = [ids, "attention_mask"]
    assert input_kind(dataset) is None

    # 学習済みのモデルの特徴の抽出で書き出した音声 (feature_extractor を持つ
    # 入力 1 つ). 形に依らない. 名前の無い feature_extractor は見分けない
    whisper = {"name": "input_features", "shape": [None, 80, 3000],
               "dtype": "float32",
               "feature_extractor": {"model": "openai/whisper-tiny",
                                     "revision": "main"}}
    inputs[:] = [whisper]
    assert input_kind(dataset) == "audio"
    inputs[:] = [{**whisper, "name": "input_values", "shape": [None, 2, 9]}]
    assert input_kind(dataset) == "audio"
    # 表と同じ 2 次元や, 画像と同じ 4 次元でも, feature_extractor があれば音声
    inputs[:] = [{**whisper, "name": "input_values", "shape": [None, 9]}]
    assert input_kind(dataset) == "audio"
    inputs[:] = [{**whisper, "shape": [None, 1, 80, 3000]}]
    assert input_kind(dataset) == "audio"
    inputs[:] = [{**whisper, "feature_extractor": {"model": ""}}]
    assert input_kind(dataset) is None

    # 学習済みのモデルの画像の前処理器で書き出した画像 (image_processor を持つ
    # 入力 1 つ) は, 4 次元なら画像. 平らにしたパッチのような 4 次元でない
    # 値は見分けない. 名前の無い image_processor は形で見分ける
    pixels = {"name": "pixel_values", "shape": [None, 3, 224, 224],
              "dtype": "float32",
              "image_processor": VIT_GPT2.model_dump()}
    inputs[:] = [pixels]
    assert input_kind(dataset) == "image"
    inputs[:] = [{**pixels, "shape": [None, 196, 768]}]
    assert input_kind(dataset) is None
    inputs[:] = [{**pixels, "image_processor": {"model": ""},
                  "shape": [None, 3, 224]}]
    assert input_kind(dataset) is None


def test_problem_column_example(
    client: TestClient, tmp_path: Path
) -> None:
    """
    本物の ML-Quest と ML-EDA で, 表の分類の問題に mlp を渡すことを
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
    # 解約の引き止めの見本 (表の分類) と, 記録の場所に書き出した表
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    home = tmp_path / "pathfinder"
    problem = quest.example_problem(CLASSIFICATION_SAMPLE)
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    recorded = quest.record_project(problem, project)
    saved = save_problem(quest, home, "churn", recorded)

    # データセットを書き出す前はテンプレート無し
    response = client.post("/api/project/target", json={"path": str(saved)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] is None

    # 書き出した後は mlp (一覧と保存先の確認の両方)
    frame = pd.DataFrame({
        "months": np.arange(20), "fee": np.arange(20) * 2.0,
        "churned": ["yes", "no"] * 10
    })
    source = tmp_path / "churn.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "target": "churned", "task": "classification", "steps": [],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }
    eda.export_dataset(
        eda.load_data(source), recipe, recorded["project"]["dataset"]
    )
    response = client.post("/api/project/target", json={"path": str(saved)})
    assert response.json()["example"] == "mlp"
    entries = client.get("/api/problems").json()["problems"]
    assert [entry["example"] for entry in entries] == ["mlp"]

def test_positive_int() -> None:
    """
    語彙の大きさなどの値を, 正の整数だけ通すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 正の整数だけ. 真偽, 0, 負, 小数, 文字, None は None
    assert positive_int(21) == 21
    for value in (True, 0, -3, 2.0, "21", None):
        assert positive_int(value) is None


def test_dataset_inputs_vocabulary(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    文の語の番号の入力の語彙の大きさを応答に通し, 正の整数でなければ null
    にすることを, 代わりの ML-EDA で確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 代わりの ML-EDA と, 語彙の大きさの値ごとの応答
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=stub_inputs)
    )
    for index, (value, expected) in enumerate(
        [(21, 21), ("21", None), (0, None), (True, None)]
    ):
        dataset = write_dataset(tmp_path / f"text{index}", 1)
        (dataset / "dataset.yaml").write_text(
            yaml.safe_dump({"format_version": 1, "vocabulary": value})
        )
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset)}
        )
        assert response.status_code == 200, response.text
        item = response.json()["inputs"][0]
        assert item["dtype"] == "int64" and item["shape"] == [4, 16]
        assert item["vocabulary"] == expected


def test_dataset_inputs_text_vocabulary(
    client: TestClient, tmp_path: Path
) -> None:
    """
    本物の ML-EDA で書き出した文のデータセットから, 語彙の大きさが API の
    応答に出ることを確かめる関数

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
    # 固定した ML-EDA (語彙の大きさを返すバージョン)
    ml_eda = pytest.importorskip("ml_eda")

    # 2 クラスの短い文を語の番号の並びで書き出す
    for label, words in (("pos", "good great"), ("neg", "bad awful")):
        (tmp_path / "texts" / label).mkdir(parents=True)
        for index in range(5):
            (tmp_path / "texts" / label / f"{index}.txt").write_text(
                f"this is {words} {index}", encoding="utf-8"
            )
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [{"op": "vocabulary", "length": 6}],
        "split": {"method": "stratified", "valid": 0.2},
    }
    dataset = tmp_path / "ds"
    ml_eda.export_dataset(ml_eda.load_data(tmp_path / "texts"), recipe,
                          dataset)
    steps = ml_eda.load_dataset(dataset).recipe["item_steps"]
    size = len(steps[0]["state"]["vocabulary"])

    # 応答の入力は語の番号 (int64) で, 語彙の大きさ付き
    response = client.post("/api/dataset/inputs", json={"path": str(dataset)})
    assert response.status_code == 200, response.text
    item = response.json()["inputs"][0]
    assert item["dtype"] == "int64" and item["vocabulary"] == size
    # 埋め草と語彙に無い語と, 学習用の文の語 (共通の this, is, クラスの語,
    # 番号) の数の範囲
    assert 2 + 2 < size <= 2 + 2 + 4 + 5

    # 問題の設定を渡すと, 作り方が学習済みの重みを元に学ぶときだけ作り方を返す
    # (画面が文のテンプレートを勧めずに作り方を変える案内を出すため)
    quest = pytest.importorskip("ml_quest")
    example = quest.example_problem(next(iter(quest.EXAMPLES)))
    labels = {item["value"]: item["label"] for item in quest.METHODS}
    for method, expected in (("head", "head"), ("partial", "partial"),
                             ("finetune", "finetune"), ("scratch", None)):
        problem = quest.answer(example, "ml.parts.0.method", method)
        path = save_problem(quest, tmp_path / "home", method, problem)
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(dataset), "problem": str(path)}
        )
        assert response.status_code == 200, response.text
        based = response.json()["based"]
        if expected is None:
            assert based is None
        else:
            # 文の入力で勧める例は ML-Quest の対応表から引く
            assert based == {
                "value": expected, "label": labels[expected],
                "text_example": quest.column_model_example(problem, "text")
            }


def table_generation_problem(ml_quest: Any) -> dict[str, Any]:
    """
    見本の課題から, 表の生成 (生成で正解の種類が表) の問題の設定を作る関数

    Parameters
    ----------
    ml_quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        役割を表の生成に答え直した問題の設定
    """
    # 役割の答えだけを作り直す
    problem = ml_quest.example_problem(FORECAST_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key, value in [("role", "generate"), ("unit", "row"),
                       ("output", "table"), ("target.source", "self"),
                       ("target.kind", "table"), ("method", "scratch")]:
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)

    return problem


def test_dataset_inputs_table_generation(
    client: TestClient, tmp_path: Path
) -> None:
    """
    表の生成の問題の設定を渡すと, 入力と出す値の数を符号化した行の幅に
    することを確かめる関数 (ML-EDA と table_encoding のある ML-Quest が
    無ければ飛ばす)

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
    # 読み込みに要るライブラリ
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "table_encoding"):
        pytest.skip("ML-Quest に table_encoding がありません")

    # 数の列 2 つと, 値の種類 3 と 2 の種類の列 (列の数 4, 幅 7) を, 目的の
    # 列の無いレシピで書き出し
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "age": rng.normal(40, 10, 60), "visits": rng.integers(0, 9, 60),
        "city": np.array(["a", "b", "c"] * 20),
        "member": np.array(["yes", "no"] * 30)
    })
    source = tmp_path / "table.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }
    dataset = tmp_path / "ds"
    ml_eda.export_dataset(ml_eda.load_data(source), recipe, dataset)
    problem = tmp_path / "problem.yaml"
    ml_quest.save_problem(table_generation_problem(ml_quest), problem)

    # 問題の設定を渡すと, 入力の列の次元と出す値の数が符号化した行の幅
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(problem)}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inputs"][0]["shape"] == [4, 7]
    assert body["inputs"][0]["dataset_shape"] == [None, 7]
    assert body["outputs"] == 7
    assert body["table"] == {
        "width": 7, "numbers": 2, "categories": 2, "values": 5,
        "columns": 4, "problem": FORECAST_SAMPLE
    }

    # 渡さないか, 表の生成でない問題の設定なら列の数のまま
    other = tmp_path / "other.yaml"
    ml_quest.save_problem(ml_quest.example_problem(FORECAST_SAMPLE), other)
    for extra in ({}, {"problem": str(other)}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset), **extra}
        )
        assert response.status_code == 200, response.text
        assert response.json()["inputs"][0]["shape"] == [4, 4]
        assert response.json()["table"] is None

    # 問題の設定が無い場所は 404, 幅を求められない (目的の列のある)
    # データセットは 422
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(tmp_path / "none.yaml")}
    )
    assert response.status_code == 404
    assert response.json()["detail"] == (
        f"問題 {tmp_path / 'none.yaml'} が見つかりません。"
    )
    labeled = tmp_path / "labeled"
    ml_eda.export_dataset(
        ml_eda.load_data(source),
        {**recipe, "task": "regression", "target": "age"}, labeled
    )
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(labeled), "problem": str(problem)}
    )
    assert response.status_code == 422
    assert "目的変数" in response.json()["detail"]


def test_dataset_inputs_rank(client: TestClient, tmp_path: Path) -> None:
    """
    ランキングの問題の設定と反応の表を渡すと, 入力 user と item の大きさを
    学習用のユーザーと品物の数にし, 割合はプロジェクトの config から読む
    ことを確かめる関数 (ML-EDA と rank_encoding のある ML-Quest が無ければ
    飛ばす)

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
    # 読み込みに要るライブラリ
    pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "rank_encoding"):
        pytest.skip("ML-Quest に rank_encoding がありません")

    # ユーザー 6 人と品物 4 つの 40 行 (時刻の順で, 新しい 4 行だけに出る
    # ユーザー m9 と品物 i9. 反応の強さ 0 の行を 1 つ)
    rows = [
        {"member": f"m{number % 6}", "item_id": f"i{number % 4}",
         "ts": number, "qty": 0 if number == 3 else 1}
        for number in range(36)
    ] + [{"member": "m9", "item_id": "i9", "ts": 36 + number, "qty": 1}
         for number in range(4)]
    source = tmp_path / "reactions.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    problem = ml_quest.attach_data(
        rank_problem(ml_quest), str(source), copy_to=str(tmp_path / "copies")
    )
    project = tmp_path / "proj"
    ml_quest.make_project(problem, project)
    problem = ml_quest.record_project(problem, project)
    place = tmp_path / "problem.yaml"
    ml_quest.save_problem(problem, place)
    dataset = problem["project"]["dataset"]

    # 骨組みの config の割合 (検証用とテスト用が 1 割ずつ) では m9 と i9
    # は学習用にいない
    response = client.post(
        "/api/dataset/inputs", json={"path": dataset, "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [(item["name"], item["shape"], item["dataset_shape"])
            for item in body["inputs"]] == [
        ("user", [4, 6], [None, 6]), ("item", [4, 4], [None, 4])
    ]
    assert body["outputs"] is None and body["table"] is None
    rank = body["rank"]
    assert (rank["users"], rank["items"]) == (6, 4)
    assert (rank["valid"], rank["test"]) == (0.1, 0.1)
    assert sum(rank["rows"].values()) == 39
    assert rank["problem"] == problem["name"]
    assert any("反応の強さ" in note for note in rank["notes"])

    # config の割合を小さくすると, 学習用に m9 と i9 も入る
    config_path = project / "configs" / "default" / "train.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["data"].update(valid=0.02, test=0.0)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    response = client.post(
        "/api/dataset/inputs", json={"path": dataset, "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    rank = response.json()["rank"]
    assert (rank["users"], rank["items"]) == (7, 5)
    assert (rank["valid"], rank["test"]) == (0.02, 0.0)
    assert set(rank["rows"]) == {"train", "valid"}

    # config に割合が無ければ学習のスクリプトの既定 (無し と返す)
    del config["data"]["valid"], config["data"]["test"]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    response = client.post(
        "/api/dataset/inputs", json={"path": dataset, "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    rank = response.json()["rank"]
    assert (rank["users"], rank["items"]) == (6, 4)
    assert (rank["valid"], rank["test"]) == (None, None)

    # 反応の表の無い場所は 404, 分けられない割合は 422
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(tmp_path / "none.csv"), "problem": str(place)}
    )
    assert response.status_code == 404
    assert response.json()["detail"].startswith("反応の表")
    assert "が見つかりません" in response.json()["detail"]
    config["data"].update(valid=0.0)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    response = client.post(
        "/api/dataset/inputs", json={"path": dataset, "problem": str(place)}
    )
    assert response.status_code == 422
    assert "data.valid" in response.json()["detail"]

    # 学習の設定が壊れていて読めなければ, 既定の割合に戻して知らせる
    config_path.write_text("data: [", encoding="utf-8")
    response = client.post(
        "/api/dataset/inputs", json={"path": dataset, "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    rank = response.json()["rank"]
    assert (rank["users"], rank["items"]) == (6, 4)
    assert (rank["valid"], rank["test"]) == (None, None)
    assert rank["notes"][0] == (
        "学習の設定 (configs/default/train.yaml) を読めないため、データを"
        "分ける割合は既定の値にしました。"
    )


def group_problem(quest: Any) -> dict[str, Any]:
    """
    見本の課題から, まとめる役割を一から学習する問題の設定を作る関数

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (テンプレートは contrastive_encoder. 表の列は customer, spend,
        visits, region で, 群を作る列は spend, visits, region)
    """
    # 見本の役割を作り直す (ML-Quest のテストの役割の入れ替えと同じ)
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = quest.answer(
        problem, "information.columns",
        ["customer", "spend", "visits", "region"]
    )
    answers = [
        ("role", "group"), ("unit", "row"), ("output", "cluster"),
        ("target.source", "none"), ("method", "scratch"),
        ("what", "顧客の群"),
        ("baseline", "今の区分 (地域)"),
        ("evaluation.metric", "silhouette"),
        ("group.columns", ["spend", "visits", "region"]),
        ("group.id", "customer"), ("group.k", 3),
        ("group.stability", "seed")
    ]
    for key, value in answers:
        problem = quest.answer(problem, f"ml.parts.0.{key}", value)

    return problem


def write_group_rows(path: Path) -> None:
    """
    群を作る顧客の表の CSV を書く関数

    Parameters
    ----------
    path: Path
        書き出すファイル (customer, spend, visits, region. 30 行で, 地域は
        3 つと欠けた値)

    Returns
    ----------
    None
    """
    # 欠けた数の値と欠けた地域を 1 つずつ (地域の欠損も 1 つの値)
    rows = [
        {"customer": f"c{number}", "spend": 100.0 * (number % 3 + 1),
         "visits": number % 5,
         "region": ("north", "south", "east")[number % 3]}
        for number in range(30)
    ]
    rows[0]["spend"] = None
    rows[1]["region"] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_dataset_inputs_group(client: TestClient, tmp_path: Path) -> None:
    """
    クラスタリングの問題の設定と群を作る表のファイルを渡すと, 入力 x の幅を
    ML-EDA の make_encoding と同じ数え方の符号化した行の幅にすることを
    確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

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
    # 読み込みに要るライブラリ
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    groups = pytest.importorskip("ml_eda.groups")

    # 群を作る表のファイルを写した問題の設定
    source = tmp_path / "customers.csv"
    write_group_rows(source)
    problem = ml_quest.attach_data(
        group_problem(ml_quest), str(source),
        copy_to=str(tmp_path / "copies")
    )
    place = tmp_path / "problem.yaml"
    ml_quest.save_problem(problem, place)

    # 幅は ML-EDA の符号化 (数の列 2 つと, 地域の 3 つと欠損の 4 つ)
    frame = ml_eda.load_data(source).frame[["spend", "visits", "region"]]
    encoding = groups.make_encoding(frame)
    width = len(encoding["numeric"]) + sum(
        len(values) for values in encoding["categories"].values()
    )
    assert width == 6
    response = client.post(
        "/api/dataset/inputs", json={"path": str(source), "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [(item["name"], item["shape"], item["dataset_shape"])
            for item in body["inputs"]] == [("x", [4, width], [None, width])]
    assert body["outputs"] is None and body["rank"] is None
    assert body["group"] == {
        "width": width, "numbers": 2, "categories": 1, "values": 4,
        "columns": 3, "problem": problem["name"]
    }

    # 群を作る表の無い場所は 404, 表に無い列は 422
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(tmp_path / "none.csv"), "problem": str(place)}
    )
    assert response.status_code == 404
    assert response.json()["detail"].startswith("クラスタリングする表")
    other = tmp_path / "other.csv"
    pd.DataFrame({"customer": ["c0", "c1"], "spend": [1.0, 2.0]}).to_csv(
        other, index=False
    )
    response = client.post(
        "/api/dataset/inputs", json={"path": str(other), "problem": str(place)}
    )
    assert response.status_code == 422
    assert "エンコード後の列数" in response.json()["detail"]


def test_dataset_inputs_group_all_rows(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    クラスタリングの幅は, 1 行にだけ出る種類の値 (学習用と検証用に分けると
    検証用にだけ出うる値) も数えた全ての行の幅になり, 幅を求める所の
    READ_ERRORS の外のエラーは 500 でなく 422 になることを確かめる関数 (ML-EDA
    と ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の describe_groups を差し替える

    Returns
    ----------
    None
    """
    # 最後の 1 行にだけ出る地域 west
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    source = tmp_path / "customers.csv"
    write_group_rows(source)
    frame = pd.read_csv(source)
    frame.loc[len(frame) - 1, "region"] = "west"
    frame.to_csv(source, index=False)
    problem = ml_quest.attach_data(
        group_problem(ml_quest), str(source),
        copy_to=str(tmp_path / "copies")
    )
    place = tmp_path / "problem.yaml"
    ml_quest.save_problem(problem, place)

    # 数の列 2 つと, 地域の 4 つと欠損の 5 つ
    response = client.post(
        "/api/dataset/inputs", json={"path": str(source), "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    group = response.json()["group"]
    assert (group["width"], group["values"]) == (7, 5)

    # メモリの不足と, ライブラリの中の他のエラーは 422
    for error in (MemoryError(), RuntimeError("k-means のエラー")):
        def describe_groups(*args: Any, error: Exception = error,
                            **kwargs: Any) -> None:
            raise error

        monkeypatch.setattr(ml_eda, "describe_groups", describe_groups)
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(source), "problem": str(place)}
        )
        assert response.status_code == 422, response.text
        assert "エンコード後の列数" in response.json()["detail"]


def test_dataset_inputs_without_rank_encoding(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    rank_encoding の無い古い ML-Quest でも, 並べる以外の問題の設定は 501
    にならず, ランキングの問題の設定だけが 501 になることを確かめる関数
    (ML-EDA と ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest の rank_encoding を外す

    Returns
    ----------
    None
    """
    # 目的の列の無い表のデータセットと, 表の生成, 列の予測, ランキングの
    # 問題の設定
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    frame = pd.DataFrame({"age": np.arange(30.0), "city": ["a", "b"] * 15})
    source = tmp_path / "table.csv"
    frame.to_csv(source, index=False)
    dataset = tmp_path / "ds"
    ml_eda.export_dataset(ml_eda.load_data(source), {
        "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }, dataset)
    places = {}
    for name, problem in (
        ("table", table_generation_problem(ml_quest)),
        ("column", ml_quest.example_problem(FORECAST_SAMPLE)),
        ("rank", rank_problem(ml_quest)),
    ):
        places[name] = tmp_path / f"{name}.yaml"
        ml_quest.save_problem(problem, places[name])

    # rank_encoding が無くても, 並べる以外はそのまま読む
    monkeypatch.delattr(ml_quest, "rank_encoding")
    for name in ("table", "column"):
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(dataset), "problem": str(places[name])}
        )
        assert response.status_code == 200, response.text
        assert response.json()["rank"] is None
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(places["rank"])}
    )
    assert response.status_code == 501
    assert "rank_encoding" in response.json()["detail"]


def anomaly_problem(
    ml_quest: Any, source: str = "few", score: str = "autoencoder"
) -> dict[str, Any]:
    """
    見本の課題から, 異常の検知の問題の設定を作る関数

    Parameters
    ----------
    ml_quest: Any
        ML-Quest のモジュール
    source: str = "few"
        正解の出どころ (few か none)
    score: str = "autoencoder"
        度合いの決め方 (autoencoder か distance)

    Returns
    ----------
    problem: dict[str, Any]
        予測で正解の種類が異常の問題の設定 (度合いに使う列は temp,
        vibration, current. ML-Quest のテストの役割の入れ替えと同じ)
    """
    # 見本の役割の作り直し
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = ml_quest.answer(
        problem, "information.columns",
        ["reading_id", "temp", "vibration", "current", "is_anomaly"]
    )
    answers: list[tuple[str, Any]] = [
        ("role", "predict"), ("unit", "row"), ("output", "value"),
        ("target.source", source), ("method", "scratch"),
        ("target.kind", "anomaly"), ("what", "機械の異常の度合い"),
        ("baseline", "決まった値を超えたら"),
        ("anomaly.id", "reading_id"),
        ("anomaly.columns", ["temp", "vibration", "current"]),
        ("anomaly.score", score), ("anomaly.capacity", 5)
    ]
    if source == "few":
        answers.append(("anomaly.label", "is_anomaly"))
    if score == "autoencoder":
        answers += [
            ("evaluation.metric",
             "average_precision" if source == "few" else "loss")
        ]
    for key, value in answers:
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)

    return problem


def write_anomaly_dataset(
    ml_eda: Any, root: Path, labeled: bool
) -> Path:
    """
    センサの 3 列の異常の検知の表 (task: anomaly) を書き出す関数

    Parameters
    ----------
    ml_eda: Any
        ML-EDA のモジュール
    root: Path
        書き出す場所の親
    labeled: bool
        異常の行にだけ目印のある正解の列 is_anomaly を持つか

    Returns
    ----------
    dataset: Path
        書き出したデータセット (学習に使う列は temp, vibration, current)
    """
    # 学習に使う列から外す正解の列と行の id の列
    rng = np.random.default_rng(0)
    rows = 40
    frame = pd.DataFrame({
        "reading_id": [f"r{number:02d}" for number in range(rows)],
        "temp": rng.normal(size=rows), "vibration": rng.normal(size=rows),
        "current": rng.normal(size=rows)
    })
    recipe: dict[str, Any] = {
        "task": "anomaly", "id": "reading_id", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }
    if labeled:
        frame["is_anomaly"] = [
            1 if number >= rows - 4 else None for number in range(rows)
        ]
        recipe["target"] = "is_anomaly"
        recipe["split"]["unlabeled"] = "normal"
    name = "labeled" if labeled else "unlabeled"
    source = root / f"{name}.csv"
    frame.to_csv(source, index=False)
    dataset = root / name
    ml_eda.export_dataset(ml_eda.load_data(source), recipe, dataset)

    return dataset


def test_dataset_inputs_anomaly(client: TestClient, tmp_path: Path) -> None:
    """
    異常の検知のデータセットでは, 入力と出す値の数を学習に使う列の数 (正解
    の列を除く) にし, 問題の設定の度合いの決め方を返すことを確かめる関数
    (ML-EDA と ML-Quest が無ければ飛ばす)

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
    # 正解が少しある表と無い表, 自己符号化器と距離に基づく度合いの問題の
    # 設定
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    places = {}
    for name, problem in (
        ("few", anomaly_problem(ml_quest)),
        ("none", anomaly_problem(ml_quest, source="none")),
        ("distance", anomaly_problem(ml_quest, score="distance")),
        ("column", ml_quest.example_problem(FORECAST_SAMPLE)),
    ):
        places[name] = tmp_path / f"{name}.yaml"
        ml_quest.save_problem(problem, places[name])
    labeled = write_anomaly_dataset(ml_eda, tmp_path, labeled=True)
    unlabeled = write_anomaly_dataset(ml_eda, tmp_path, labeled=False)

    # 正解が少しある表と無い表のどちらも, 入力と出す値の数は 3 列
    for dataset, problem, target in (
        (labeled, "few", "is_anomaly"), (unlabeled, "none", None)
    ):
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(dataset), "problem": str(places[problem])}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["task"] == "anomaly"
        assert body["inputs"] == [{
            "name": "x", "shape": [4, 3], "dtype": "float32",
            "dataset_shape": [None, 3], "vocabulary": None, "tokenizer": None,
            "feature_extractor": None,
            "image_processor": None
        }]
        assert body["outputs"] == 3
        assert body["anomaly"] == {
            "columns": 3, "target": target, "score": "autoencoder",
            "problem": CLASSIFICATION_SAMPLE
        }

        # テンプレート tabular_autoencoder の入力と出力の幅に入れた定義の形の推定
        # (エラー無し. 再構成は入力と同じ形で, 縮めた幅はそのまま)
        spec = client.get("/api/examples/tabular_autoencoder").json()["spec"]
        spec["inputs"]["x"]["shape"] = body["inputs"][0]["shape"]
        spec["nodes"]["enc1"]["params"]["in_features"] = body["outputs"]
        spec["nodes"]["dec2"]["params"]["out_features"] = body["outputs"]
        result = client.post("/api/check", json={"spec": spec}).json()
        assert result["issues"] == [] and result["inferred"]
        assert result["nodes"]["dec2"]["outputs"]["out"]["shape"] == [4, 3]
        assert result["nodes"]["enc2"]["outputs"]["out"]["shape"] == [4, 4]

    # 距離に基づく度合いは決め方だけを返し, 問題の設定を渡さないか異常の
    # 検知でない問題の設定なら, 決め方は無し
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(labeled), "problem": str(places["distance"])}
    )
    assert response.status_code == 200, response.text
    assert response.json()["anomaly"]["score"] == "distance"
    for extra in ({}, {"problem": str(places["column"])}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(labeled), **extra}
        )
        assert response.status_code == 200, response.text
        assert response.json()["anomaly"] == {
            "columns": 3, "target": "is_anomaly", "score": None,
            "problem": None
        }

    # 異常の検知でないデータセットは決め方が無く, 異常の検知の問題の設定を
    # 渡すと 422
    frame = pd.DataFrame({"age": np.arange(30.0), "visits": np.arange(30.0)})
    frame.to_csv(tmp_path / "table.csv", index=False)
    other = tmp_path / "other"
    ml_eda.export_dataset(ml_eda.load_data(tmp_path / "table.csv"), {
        "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }, other)
    response = client.post("/api/dataset/inputs", json={"path": str(other)})
    assert response.status_code == 200, response.text
    assert response.json()["anomaly"] is None
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(other), "problem": str(places["few"])}
    )
    assert response.status_code == 422
    assert "異常の検知として書き出した表ではありません" in (
        response.json()["detail"]
    )


def test_problem_anomaly(client: TestClient, tmp_path: Path) -> None:
    """
    異常の検知の問題の設定は, 自己符号化器ならテンプレート tabular_autoencoder を
    返し, 距離に基づく度合いなら定義が要らない理由で選べなくすることを
    確かめる関数 (ML-Quest が無ければ飛ばす)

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
    # 骨組みを書き出したプロジェクトの記録を持つ 2 つの問題の設定
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    places = {}
    for score in ("autoencoder", "distance"):
        problem = anomaly_problem(quest, score=score)
        project = tmp_path / score
        quest.make_project(problem, project)
        places[score] = save_problem(
            quest, home, score, quest.record_project(problem, project)
        )
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert entries["autoencoder"]["usable"] is True
    assert entries["autoencoder"]["example"] == "tabular_autoencoder"
    distance = entries["distance"]
    assert distance["usable"] is False and distance["example"] is None
    assert "モデルの定義は必要ありません" in distance["reason"]

    # 保存先の確認も同じ理由で 422
    response = client.post(
        "/api/project/target", json={"path": str(places["distance"])}
    )
    assert response.status_code == 422
    assert "モデルの定義は必要ありません" in response.json()["detail"]


def test_dataset_inputs_anomaly_one_hot(
    client: TestClient, tmp_path: Path
) -> None:
    """
    種類の列を one_hot にした異常の検知の表では, 入力と出す値の数が one_hot
    で増えた列を数えた学習に使う列の数になることを確かめる関数 (ML-EDA が
    無ければ飛ばす)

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
    # 数の列 2 つと, 値の種類 3 の種類の列 (学習に使う列は 2 + 3 = 5)
    ml_eda = pytest.importorskip("ml_eda")
    rows = 30
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "reading_id": [f"r{number:02d}" for number in range(rows)],
        "temp": rng.normal(size=rows), "current": rng.normal(size=rows),
        "line": np.array(["a", "b", "c"] * 10)
    })
    source = tmp_path / "lines.csv"
    frame.to_csv(source, index=False)
    dataset = tmp_path / "lines"
    ml_eda.export_dataset(ml_eda.load_data(source), {
        "task": "anomaly", "id": "reading_id",
        "steps": [{"op": "one_hot", "columns": ["line"]}],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }, dataset)

    # 種類の列の 1 列でなく, one_hot の 3 列を数える
    response = client.post("/api/dataset/inputs", json={"path": str(dataset)})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inputs"][0]["shape"] == [4, 5]
    assert body["outputs"] == 5
    assert body["anomaly"]["columns"] == 5


def uplift_problem(ml_quest: Any) -> dict[str, Any]:
    """
    見本の課題から, 今ある記録から効果を見積もる問題の設定を作る関数

    Parameters
    ----------
    ml_quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        効果の見積もりで方策でなく, 今ある記録から集める問題の設定 (処置の
        列は coupon, 結果の列は purchased, 行の id の列は customer_id,
        学習に使う列は age, visits, region. ML-Quest のテストの役割の
        入れ替えと同じ)
    """
    # 見本の役割の作り直し
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = ml_quest.answer(
        problem, "information.columns",
        ["customer_id", "age", "visits", "region", "coupon", "purchased"]
    )
    answers: list[tuple[str, Any]] = [
        ("role", "effect"), ("unit", "row"), ("output", "effect"),
        ("target.source", "intervention"), ("method", "scratch"),
        ("autonomous", False), ("collect", "log"),
        ("what", "クーポンで買う確率がどれだけ上がるか"),
        ("baseline", "全員に配る"),
        ("uplift.treatment", "coupon"), ("uplift.outcome", "purchased"),
        ("uplift.outcome_kind", "binary"), ("uplift.id", "customer_id"),
        ("uplift.columns", ["age", "visits", "region"]), ("uplift.k", 0.3),
        ("evaluation.metric", "qini")
    ]
    for key, value in answers:
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
    problem = ml_quest.answer(
        problem, "action.decision", {"type": "treat", "budget": 10}
    )

    return problem


def write_uplift_dataset(ml_eda: Any, root: Path) -> Path:
    """
    無作為にクーポンを配った記録を, 介入の記録の表 (task: uplift) として
    書き出す関数

    Parameters
    ----------
    ml_eda: Any
        ML-EDA のモジュール
    root: Path
        書き出す場所の親

    Returns
    ----------
    dataset: Path
        書き出したデータセット (学習に使う列は age, visits と, one_hot に
        した region の 3 つの値の 5 列)
    """
    # 学習に使う列から外す列 (処置の列, 結果の列, 行の id の列)
    rng = np.random.default_rng(0)
    rows = 60
    frame = pd.DataFrame({
        "customer_id": [f"c{number:02d}" for number in range(rows)],
        "age": rng.uniform(20, 60, size=rows),
        "visits": rng.uniform(0, 10, size=rows),
        "region": np.array(["east", "west", "north"] * 20),
        "coupon": np.array([0, 1] * 30),
        "purchased": rng.integers(0, 2, size=rows)
    })
    source = root / "log.csv"
    frame.to_csv(source, index=False)
    dataset = root / "log"
    ml_eda.export_dataset(ml_eda.load_data(source), {
        "task": "uplift", "target": "purchased", "treatment": "coupon",
        "id": "customer_id",
        "steps": [{"op": "one_hot", "columns": ["region"]}],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }, dataset)

    return dataset


def test_dataset_inputs_uplift(client: TestClient, tmp_path: Path) -> None:
    """
    介入の記録の表では, 入力 x の幅を処置の列を除いた学習に使う列の数にし,
    出す値の数を 1 にし, 問題の設定の処置の列と行の id の列を返すことを
    確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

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
    # 効果の見積もりと列の予測の問題の設定
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    places = {}
    for name, problem in (
        ("uplift", uplift_problem(ml_quest)),
        ("column", ml_quest.example_problem(FORECAST_SAMPLE)),
    ):
        places[name] = tmp_path / f"{name}.yaml"
        ml_quest.save_problem(problem, places[name])
    dataset = write_uplift_dataset(ml_eda, tmp_path)

    # ML-Fathom と同じく表は parquet (追加の依存 project の pyarrow)
    splits = yaml.safe_load((dataset / "dataset.yaml").read_text())["splits"]
    assert all(
        item["file"].endswith(".parquet") for item in splits.values()
    ), splits

    # 入力 x の 5 列 (処置の列, 結果の列, 行の id の列を除く) と, 出す値の
    # 数 1
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(places["uplift"])}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "uplift" and body["target"] == "purchased"
    assert body["inputs"] == [{
        "name": "x", "shape": [4, 5], "dtype": "float32",
        "dataset_shape": [None, 5], "vocabulary": None, "tokenizer": None,
        "feature_extractor": None,
        "image_processor": None
    }]
    assert body["outputs"] == 1
    assert body["uplift"] == {
        "columns": 5, "outcome": "purchased", "treatment": "coupon",
        "id": "customer_id", "problem": CLASSIFICATION_SAMPLE
    }

    # テンプレート tabular_uplift の入力の幅に入れた定義の形の推定 (エラー無し. 2 つの
    # 出力はどちらも (バッチ, 1). 隠れ層の幅はそのまま)
    spec = client.get("/api/examples/tabular_uplift").json()["spec"]
    spec["inputs"]["x"]["shape"] = body["inputs"][0]["shape"]
    for node in ("treated1", "control1"):
        spec["nodes"][node]["params"]["in_features"] = 5
    result = client.post("/api/check", json={"spec": spec}).json()
    assert result["issues"] == [] and result["inferred"]
    for node in ("treated2", "control2"):
        assert result["nodes"][node]["outputs"]["out"]["shape"] == [4, 1]
    assert result["nodes"]["treated1"]["outputs"]["out"]["shape"] == [4, 32]

    # 問題の設定を渡さないか効果の見積もりでない問題の設定でも, データ
    # セットの説明の処置の列と行の id の列 (問題の設定の名前は無し)
    for extra in ({}, {"problem": str(places["column"])}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset), **extra}
        )
        assert response.status_code == 200, response.text
        assert response.json()["uplift"] == {
            "columns": 5, "outcome": "purchased", "treatment": "coupon",
            "id": "customer_id", "problem": None
        }

    # 介入の記録の表でないデータセットの uplift の無しと, 効果の見積もりの
    # 問題の設定を渡した場合の 422
    frame = pd.DataFrame({"age": np.arange(30.0), "visits": np.arange(30.0)})
    frame.to_csv(tmp_path / "table.csv", index=False)
    other = tmp_path / "other"
    ml_eda.export_dataset(ml_eda.load_data(tmp_path / "table.csv"), {
        "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2}
    }, other)
    response = client.post("/api/dataset/inputs", json={"path": str(other)})
    assert response.status_code == 200, response.text
    assert response.json()["uplift"] is None
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(other), "problem": str(places["uplift"])}
    )
    assert response.status_code == 422
    assert "介入の記録の表として書き出したものではありません" in (
        response.json()["detail"]
    )


# 表を読む部品の欠落 (例外と, 文に出る欠けた部品の名前)
MISSING_READERS = [
    (ImportError("Unable to find a usable engine; tried 'pyarrow'"),
     "pyarrow"),
    (ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow"),
     "pyarrow"),
    (ModuleNotFoundError(
        "No module named 'fastparquet'", name="fastparquet"
    ), "fastparquet"),
]

# 表を読む部品の欠落でない import のエラー (ライブラリの中のエラー)
OTHER_IMPORT_ERRORS = [
    ModuleNotFoundError("No module named 'ml_eda.gone'", name="ml_eda.gone"),
    ImportError("cannot import name 'gone' from 'ml_quest'"),
]


def missing_reader_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: ImportError
) -> tuple[Path, Path]:
    """
    parquet で書き出した介入の記録の表と効果の見積もりの問題の設定を作り,
    parquet を読むと error を出すようにする関数 (ML-EDA と ML-Quest が無け
    れば飛ばす)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pandas の parquet の読み込みを差し替えるツール
    error: ImportError
        parquet を読むときに出す例外

    Returns
    ----------
    dataset: Path
        書き出したデータセット
    place: Path
        問題の設定のファイル
    """
    # 書き出しは本物の pyarrow で行い, 読み込みだけを差し替える
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    place = tmp_path / "uplift.yaml"
    ml_quest.save_problem(uplift_problem(ml_quest), place)
    dataset = write_uplift_dataset(ml_eda, tmp_path)

    def no_reader(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(pd, "read_parquet", no_reader)

    return dataset, place


@pytest.mark.parametrize(("error", "name"), MISSING_READERS)
def test_dataset_inputs_missing_reader(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    error: ImportError, name: str
) -> None:
    """
    表を読む部品 (parquet の pyarrow か fastparquet) が無い場合に, 500 では
    なく欠けた部品の名前を書いた 501 を返すことを, API と dataset_section
    の道で確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pandas の parquet の読み込みを差し替えるツール
    error: ImportError
        parquet を読むときに出す例外
    name: str
        文に出る欠けた部品の名前

    Returns
    ----------
    None
    """
    # 問題の設定の有無によらず 501 と, 欠けた部品と入れ方
    dataset, place = missing_reader_case(tmp_path, monkeypatch, error)
    for extra in ({}, {"problem": str(place)}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset), **extra}
        )
        assert response.status_code == 501, response.text
        detail = response.json()["detail"]
        assert f"parquet の表を読む {name} がインストールされていません" in detail
        assert "make setup" in detail

    # データセットの説明を読む dataset_section も, 空にせず 501
    with pytest.raises(HTTPException) as caught:
        project_module.dataset_section(dataset, "uplift")
    assert caught.value.status_code == 501
    assert name in str(caught.value.detail)


@pytest.mark.parametrize("error", OTHER_IMPORT_ERRORS)
def test_dataset_inputs_other_import_error(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    error: ImportError
) -> None:
    """
    表を読む部品の欠落でない import のエラーは, 501 にも 422 にもせず, 握り
    つぶさずにそのまま出すことを確かめる関数 (ML-EDA と ML-Quest が無けれ
    ば飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pandas の parquet の読み込みを差し替えるツール
    error: ImportError
        parquet を読むときに出す例外

    Returns
    ----------
    None
    """
    # API は同じ例外で止まり, 一番外のミドルウェアが 500 と例外の文にする
    # (ImportError はユーザーの環境を指す想定どおりの例外). dataset_section
    # も空にしない
    dataset, place = missing_reader_case(tmp_path, monkeypatch, error)
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(place)}
    )
    assert response.status_code == 500
    assert response.json() == {"detail": str(error)}
    with pytest.raises(type(error)) as caught:
        project_module.dataset_section(dataset, "uplift")
    assert caught.value is error


@pytest.mark.parametrize(
    ("error", "name"),
    [*MISSING_READERS, *((error, None) for error in OTHER_IMPORT_ERRORS)]
)
def test_rank_size_missing_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    error: ImportError, name: str | None
) -> None:
    """
    ランキングの反応の表を読む rank_encoding の道でも, 表を読む部品の欠落は
    501, 他の import のエラーはそのまま出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest の読み込みとランキングの見分けを差し替えるツール
    error: ImportError
        rank_encoding が出す例外
    name: str | None
        文に出る欠けた部品の名前 (部品の欠落でなければ None)

    Returns
    ----------
    None
    """
    # ランキングの問題の設定として扱い, rank_encoding が error を出す
    def rank_encoding(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(project_module, "is_rank", lambda problem: True)
    monkeypatch.setattr(
        project_module, "split_rates", lambda problem: ({}, [])
    )
    monkeypatch.setattr(
        project_module, "load_library",
        lambda module, attribute: SimpleNamespace(rank_encoding=rank_encoding)
    )

    # 部品の欠落は 501, 他はそのまま
    if name is None:
        with pytest.raises(type(error)) as other:
            project_module.rank_size({}, tmp_path / "events.csv")
        assert other.value is error
        return
    with pytest.raises(HTTPException) as caught:
        project_module.rank_size({}, tmp_path / "events.csv")
    assert caught.value.status_code == 501
    assert f"{name} がインストールされていません" in str(caught.value.detail)


def test_problem_uplift(client: TestClient, tmp_path: Path) -> None:
    """
    骨組みを書き出した効果の見積もりの問題の設定が選べて, テンプレート
    tabular_uplift を返すことを確かめる関数 (ML-Quest が無ければ飛ばす)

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
    # 骨組みを書き出したプロジェクトの記録を持つ問題の設定
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    problem = uplift_problem(quest)
    project = tmp_path / "uplift"
    quest.make_project(problem, project)
    save_problem(quest, home, "uplift", quest.record_project(problem, project))
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert entries["uplift"]["usable"] is True, entries["uplift"]
    assert entries["uplift"]["example"] == "tabular_uplift"


def price_problem(ml_quest: Any) -> dict[str, Any]:
    """
    見本の課題から, 試しに値段を変えた記録から値段を選ぶ問題の設定を作る
    関数

    Parameters
    ----------
    ml_quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        効果の見積もりで方策でなく, 今ある記録で値段を変えた問題の設定 (値段
        の列は price, 売れた数の列は units, 原価の列は unit_cost, 商品の id
        の列は product_id, 行の id の列は record_id, 売れ行きの予測に使う
        列は category と weekday. ML-Quest のテストの役割の入れ替えと
        同じ)
    """
    # 見本の役割の作り直し
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = ml_quest.answer(
        problem, "information.columns",
        ["record_id", "product_id", "category", "weekday", "price", "units",
         "unit_cost"]
    )
    answers: list[tuple[str, Any]] = [
        ("role", "effect"), ("unit", "row"), ("output", "effect"),
        ("target.source", "intervention"), ("method", "scratch"),
        ("autonomous", False), ("collect", "log"), ("varied", "price"),
        ("what", "値段を変えたときの売れた数"),
        ("baseline", "今の値段のまま"),
        ("price.price", "price"), ("price.units", "units"),
        ("price.cost", "unit_cost"), ("price.product", "product_id"),
        ("price.id", "record_id"),
        ("price.columns", ["category", "weekday"]),
        ("evaluation.metric", "mae")
    ]
    for key, value in answers:
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
    problem = ml_quest.answer(problem, "action.decision", {
        "type": "price", "candidates": [-0.1, 0, 0.1], "max_change": 0.1
    })

    return problem


def write_price_dataset(
    ml_eda: Any, root: Path, name: str = "sales", cost: bool = True
) -> Path:
    """
    試しに値段を変えた売れ行きの記録を, 値段を変えた記録の表 (task: price)
    として書き出す関数

    Parameters
    ----------
    ml_eda: Any
        ML-EDA のモジュール
    root: Path
        書き出す場所の親
    name: str
        書き出すデータセットの名前
    cost: bool
        原価の列と商品の id の列を書くか (偽なら, 2 つの列の無い表)

    Returns
    ----------
    dataset: Path
        書き出したデータセット (学習に使う列は weekday と, one_hot にした
        category の 3 つの値と, 最後の値段の 5 列)
    """
    # 学習に使う列から外す列 (売れた数, 原価, 商品の id, 行の id の列)
    rows = 60
    frame = pd.DataFrame({
        "record_id": [f"r{number:03d}" for number in range(rows)],
        "category": np.array(["a", "b", "c"] * 20),
        "weekday": np.arange(rows) % 7,
        "price": 100 * (1 + 0.1 * (np.arange(rows) % 5 - 2)),
        "units": 20 - np.arange(rows) % 5
    })
    recipe: dict[str, Any] = {
        "task": "price", "target": "units", "price": "price",
        "id": "record_id",
        "steps": [{"op": "one_hot", "columns": ["category"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }
    if cost:
        frame["product_id"] = [f"p{number % 6}" for number in range(rows)]
        frame["unit_cost"] = 60.0
        recipe.update(cost="unit_cost", product="product_id")
    source = root / f"{name}.csv"
    frame.to_csv(source, index=False)
    dataset = root / name
    ml_eda.export_dataset(ml_eda.load_data(source), recipe, dataset)

    return dataset


def test_dataset_inputs_price(client: TestClient, tmp_path: Path) -> None:
    """
    値段を変えた記録の表では, 入力 x の幅を特徴の列と値段の列の数にし,
    出す値の数を 1 にし, 値段, 売れた数, 原価, 商品の id と行の id の列を
    返すことを確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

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
    # 価格の最適化, 効果の見積もりと列の予測の問題の設定
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    places = {}
    for name, problem in (
        ("price", price_problem(ml_quest)),
        ("uplift", uplift_problem(ml_quest)),
        ("column", ml_quest.example_problem(FORECAST_SAMPLE)),
    ):
        places[name] = tmp_path / f"{name}.yaml"
        ml_quest.save_problem(problem, places[name])
    dataset = write_price_dataset(ml_eda, tmp_path)

    # 入力 x の 5 列 (売れた数, 原価, 商品の id, 行の id の列を除き, 値段の
    # 列を含む) と, 出す値の数 1
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(places["price"])}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "price" and body["target"] == "units"
    assert body["inputs"] == [{
        "name": "x", "shape": [4, 5], "dtype": "float32",
        "dataset_shape": [None, 5], "vocabulary": None, "tokenizer": None,
        "feature_extractor": None,
        "image_processor": None
    }]
    assert body["outputs"] == 1
    assert body["uplift"] is None
    assert body["price"] == {
        "columns": 5, "price": "price", "units": "units",
        "cost": "unit_cost", "product": "product_id", "id": "record_id",
        "problem": CLASSIFICATION_SAMPLE
    }

    # テンプレート tabular_price の入力の幅に入れた定義の形の推定 (エラー無し. 出力
    # は (バッチ, 1). 隠れ層の幅はそのまま)
    spec = client.get("/api/examples/tabular_price").json()["spec"]
    spec["inputs"]["x"]["shape"] = body["inputs"][0]["shape"]
    spec["nodes"]["units1"]["params"]["in_features"] = 5
    result = client.post("/api/check", json={"spec": spec}).json()
    assert result["issues"] == [] and result["inferred"]
    assert result["nodes"]["units_softplus"]["outputs"]["out"]["shape"] == [
        4, 1
    ]
    assert result["nodes"]["units1"]["outputs"]["out"]["shape"] == [4, 32]

    # 問題の設定を渡さないか価格の最適化でない問題の設定でも, データ
    # セットの説明の列の名前 (問題の設定の名前は無し)
    for extra in ({}, {"problem": str(places["column"])}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset), **extra}
        )
        assert response.status_code == 200, response.text
        assert response.json()["price"] == {
            "columns": 5, "price": "price", "units": "units",
            "cost": "unit_cost", "product": "product_id", "id": "record_id",
            "problem": None
        }

    # 原価と商品の id の列の無い表の, 問題の設定の答えに依らない原価と商品
    # の id の無し (説明の null は列が無い目印)
    bare = write_price_dataset(ml_eda, tmp_path, "bare", cost=False)
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(bare), "problem": str(places["price"])}
    )
    assert response.status_code == 200, response.text
    assert response.json()["price"] == {
        "columns": 5, "price": "price", "units": "units", "cost": None,
        "product": None, "id": "record_id", "problem": CLASSIFICATION_SAMPLE
    }

    # 価格の最適化の問題の設定に介入の記録の表を渡した場合と, 効果の
    # 見積もりの問題の設定に値段を変えた記録の表を渡した場合の 422
    uplift = write_uplift_dataset(ml_eda, tmp_path)
    for path, problem, message in (
        (uplift, "price", "値段を変えた記録の表として書き出したものでは"),
        (dataset, "uplift", "介入の記録の表として書き出したものでは"),
    ):
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(path), "problem": str(places[problem])}
        )
        assert response.status_code == 422
        assert message in response.json()["detail"]


def test_dataset_inputs_price_answers(
    client: TestClient, tmp_path: Path
) -> None:
    """
    説明に値段を変えた記録の項目が無いデータセットでは, 列の名前を問題の
    設定の答えから出すことを確かめる関数 (ML-EDA と ML-Quest が無ければ
    飛ばす)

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
    # 説明の price を消したデータセット (model_inputs で読める形)
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    place = tmp_path / "price.yaml"
    ml_quest.save_problem(price_problem(ml_quest), place)
    dataset = write_price_dataset(ml_eda, tmp_path)
    info = yaml.safe_load((dataset / "dataset.yaml").read_text())
    info.pop("price")
    (dataset / "dataset.yaml").write_text(yaml.safe_dump(info))

    # 問題の設定の答え
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(place)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["price"] == {
        "columns": 5, "price": "price", "units": "units",
        "cost": "unit_cost", "product": "product_id", "id": "record_id",
        "problem": CLASSIFICATION_SAMPLE
    }


def test_problem_price(client: TestClient, tmp_path: Path) -> None:
    """
    骨組みを書き出した価格の最適化の問題の設定が選べて, テンプレート
    tabular_price を返すことを確かめる関数 (ML-Quest が無ければ飛ばす)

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
    # 骨組みを書き出したプロジェクトの記録を持つ問題の設定
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    problem = price_problem(quest)
    project = tmp_path / "price"
    quest.make_project(problem, project)
    save_problem(quest, home, "price", quest.record_project(problem, project))
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert entries["price"]["usable"] is True, entries["price"]
    assert entries["price"]["example"] == "tabular_price"


def demand_problem(ml_quest: Any) -> dict[str, Any]:
    """
    見本の課題から, 商品ごとの日ごとの売れた数の記録から発注の数を決める
    問題の設定を作る関数

    Parameters
    ----------
    ml_quest: Any
        ML-Quest のモジュール

    Returns
    ----------
    problem: dict[str, Any]
        予測で正解の種類が先の期間の需要の問題の設定 (商品の id の列は
        product_id, 日付の列は date, 売れた数の列は units, 在庫の数の列は
        stock, 行の id の列は record_id, 商品の特徴の列は size. 学ぶ水準の
        答えは 0.1 と 0.9 で, 品切れの損 3 と売れ残りの損 1 の水準 τ 0.75
        と 0.5 を足した 4 つを学ぶ. ML-Quest のテストの役割の入れ替えと
        同じ)
    """
    # 見本の役割の作り直し
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = ml_quest.answer(
        problem, "information.columns",
        ["record_id", "product_id", "date", "size", "units", "stock"]
    )
    answers: list[tuple[str, Any]] = [
        ("role", "predict"), ("unit", "row"), ("output", "distribution"),
        ("target.kind", "demand"), ("target.source", "column"),
        ("method", "scratch"), ("what", "先の 7 日の売れる数"),
        ("baseline", "前の 7 日と同じ数を発注する"),
        ("demand.product", "product_id"), ("demand.date", "date"),
        ("demand.units", "units"), ("demand.stock", "stock"),
        ("demand.id", "record_id"), ("demand.columns", ["size"]),
        ("demand.levels", [0.1, 0.9]),
        ("evaluation.metric", "loss")
    ]
    for key, value in answers:
        problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
    problem = ml_quest.answer(problem, "action.decision", {
        "type": "order", "shortage_cost": 3, "holding_cost": 1,
        "max_order": 60
    })

    return problem


def write_demand_dataset(
    ml_eda: Any, root: Path, name: str = "demand", stock: bool = True
) -> Path:
    """
    商品ごとの日ごとの売れた数の記録を, 需要の記録の表 (task: demand) と
    して書き出す関数

    Parameters
    ----------
    ml_eda: Any
        ML-EDA のモジュール
    root: Path
        書き出す場所の親
    name: str
        書き出すデータセットの名前
    stock: bool
        在庫の数の列を書くか (偽なら, 在庫の数の列の無い表)

    Returns
    ----------
    dataset: Path
        書き出したデータセット (学習に使う列は size, 過去の売れた数の 1 日
        前と 7 日前と 7 日の移動平均, 曜日の 5 列)
    """
    # 学習に使う列から外す列 (売れた数, 商品の id, 日付, 在庫の数, 行の id
    # の列)
    days, products = 84, 3
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    frame = pd.DataFrame({
        "record_id": [f"r{number:04d}" for number in range(days * products)],
        "product_id": [f"p{number // days}"
                       for number in range(days * products)],
        "date": list(dates) * products,
        "size": [float(number // days) for number in range(days * products)],
        "units": [5 + (number % 7) for number in range(days * products)]
    })
    recipe: dict[str, Any] = {
        "task": "demand", "target": "units", "product": "product_id",
        "date": "date", "horizon": 7, "id": "record_id",
        "steps": [
            {"op": "lag", "columns": ["units"], "lags": [1, 7],
             "windows": [7], "by": ["product_id"], "time": "date",
             "freq": "1D"},
            {"op": "datetime_parts", "columns": ["date"],
             "parts": ["weekday"]},
            {"op": "standardize", "columns": "auto"}
        ],
        "split": {"method": "time", "valid": 0.2, "test": 0.2}
    }
    if stock:
        frame["stock"] = 3.0
        recipe["stock"] = "stock"
    source = root / f"{name}.csv"
    frame.to_csv(source, index=False)
    dataset = root / name
    ml_eda.export_dataset(ml_eda.load_data(source), recipe, dataset)

    return dataset


def test_dataset_inputs_demand(client: TestClient, tmp_path: Path) -> None:
    """
    需要の記録の表では, 入力 x の幅を学習に使う列の数にし, 需要の予測と
    発注の問題の設定なら出す値の数を学ぶ分位点の水準の数にし, 数えない列を
    返すことを確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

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
    # 需要の予測と発注, 価格の最適化と列の予測の問題の設定
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    places = {}
    for name, problem in (
        ("demand", demand_problem(ml_quest)),
        ("price", price_problem(ml_quest)),
        ("column", ml_quest.example_problem(FORECAST_SAMPLE)),
    ):
        places[name] = tmp_path / f"{name}.yaml"
        ml_quest.save_problem(problem, places[name])
    dataset = write_demand_dataset(ml_eda, tmp_path)

    # 入力 x の 5 列と, 出す値の数は問題の設定の学ぶ水準の数 4 (答えた
    # 0.1 と 0.9 に, 0.5 と水準 τ 0.75 を足したもの)
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(dataset), "problem": str(places["demand"])}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "demand" and body["target"] == "demand"
    assert body["inputs"] == [{
        "name": "x", "shape": [4, 5], "dtype": "float32",
        "dataset_shape": [None, 5], "vocabulary": None, "tokenizer": None,
        "feature_extractor": None,
        "image_processor": None
    }]
    assert body["outputs"] == 4
    assert body["price"] is None
    assert body["demand"] == {
        "columns": 5, "units": "units", "product": "product_id",
        "date": "date", "stock": "stock", "id": "record_id",
        "levels": [0.1, 0.5, 0.75, 0.9], "levels_from": "problem",
        "notes": [], "problem": CLASSIFICATION_SAMPLE
    }

    # テンプレート tabular_demand の入力の幅と水準の数に入れた定義の形の推定 (エラー
    # 無し. 出力は (バッチ, 水準の数). 隠れ層の幅はそのまま)
    spec = client.get("/api/examples/tabular_demand").json()["spec"]
    spec["inputs"]["x"]["shape"] = body["inputs"][0]["shape"]
    spec["nodes"]["demand1"]["params"]["in_features"] = 5
    spec["nodes"]["demand2"]["params"]["out_features"] = 4
    result = client.post("/api/check", json={"spec": spec}).json()
    assert result["issues"] == [] and result["inferred"]
    assert result["nodes"]["demand_cumsum"]["outputs"]["out"]["shape"] == [
        4, 4
    ]
    assert result["nodes"]["demand1"]["outputs"]["out"]["shape"] == [4, 32]

    # 問題の設定を渡さないか需要の予測と発注でない問題の設定では, 水準
    # が分からないので出す値の数は無し (列の名前はデータセットの説明)
    for extra in ({}, {"problem": str(places["column"])}):
        response = client.post(
            "/api/dataset/inputs", json={"path": str(dataset), **extra}
        )
        assert response.status_code == 200, response.text
        assert response.json()["outputs"] is None
        assert response.json()["demand"] == {
            "columns": 5, "units": "units", "product": "product_id",
            "date": "date", "stock": "stock", "id": "record_id",
            "levels": None, "levels_from": None, "notes": [],
            "problem": None
        }

    # 在庫の数の列の無い表の, 問題の設定の答えに依らない在庫の数の無し
    # (説明の null は列が無い目印)
    bare = write_demand_dataset(ml_eda, tmp_path, "bare", stock=False)
    response = client.post(
        "/api/dataset/inputs",
        json={"path": str(bare), "problem": str(places["demand"])}
    )
    assert response.status_code == 200, response.text
    assert response.json()["demand"]["stock"] is None

    # 需要の予測と発注の問題の設定に値段を変えた記録の表を渡した場合と,
    # 価格の最適化の問題の設定に需要の記録の表を渡した場合の 422
    price = write_price_dataset(ml_eda, tmp_path)
    for path, problem, message in (
        (price, "demand", "需要の記録の表として書き出したものでは"),
        (dataset, "price", "値段を変えた記録の表として書き出したものでは"),
    ):
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(path), "problem": str(places[problem])}
        )
        assert response.status_code == 422
        assert message in response.json()["detail"]


def test_dataset_inputs_demand_levels(
    client: TestClient, tmp_path: Path
) -> None:
    """
    需要の予測と発注の学ぶ水準を, 記録のプロジェクトの学習の設定から
    先に読み, 問題の設定と数が違うか, 学習の設定を読めないか, 問題の設定を
    受け渡しにできない場合に知らせることを確かめる関数 (ML-EDA と ML-Quest
    が無ければ飛ばす)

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
    # 骨組みを書き出したプロジェクトの記録を持つ問題の設定 (学習の設定の
    # demand.levels は受け渡しの水準)
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    problem = demand_problem(ml_quest)
    project = tmp_path / "project"
    ml_quest.make_project(problem, project)
    place = tmp_path / "problem.yaml"
    recorded = ml_quest.record_project(problem, project)
    ml_quest.save_problem(recorded, place)
    dataset = write_demand_dataset(ml_eda, tmp_path)
    config_path = project / "configs" / "default" / "train.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert config["demand"]["levels"] == [0.1, 0.5, 0.75, 0.9]

    def read() -> dict[str, Any]:
        response = client.post(
            "/api/dataset/inputs",
            json={"path": str(dataset), "problem": str(place)}
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        return body

    # 同じ水準は学習の設定から, 通知無し
    body = read()
    assert body["outputs"] == 4
    assert body["demand"]["levels"] == [0.1, 0.5, 0.75, 0.9]
    assert body["demand"]["levels_from"] == "config"
    assert body["demand"]["notes"] == []

    # 数の違う学習の設定の水準は, 学習の設定の数にして食い違いを知らせる
    config["demand"]["levels"] = [0.25, 0.5, 0.75]
    config_path.write_text(yaml.safe_dump(config))
    body = read()
    assert body["outputs"] == 3
    assert body["demand"]["levels"] == [0.25, 0.5, 0.75]
    assert body["demand"]["levels_from"] == "config"
    assert body["demand"]["notes"] == [
        "学習の設定 (configs/default/train.yaml) の分位点の水準の数は 3 個で、"
        "問題の設定の 4 個と違います。学習のスクリプトが読むのは"
        "学習の設定なので、そちらの数を使いました。問題の設定に合わせる"
        "場合は、学習の設定の demand.levels を直してください。"
    ]

    # 学習のスクリプトが止める水準 (範囲の外, 0.5 が無い, 小さい順でない,
    # 重なり) と読めない学習の設定は, 問題の設定の水準にして知らせる
    for text in (
        *(
            yaml.safe_dump({**config, "demand": {"levels": levels}})
            for levels in (
                [0, 2], [0.1, 0.9], [0.9, 0.1, 0.5], [0.5, 0.5]
            )
        ),
        "demand: [",
    ):
        config_path.write_text(text)
        body = read()
        assert body["outputs"] == 4
        assert body["demand"]["levels_from"] == "problem"
        assert len(body["demand"]["notes"]) == 1
        assert "demand.levels) を読めないので、問題の設定の水準" in (
            body["demand"]["notes"][0]
        )

    # 受け渡しにできない問題の設定 (発注の判断の上限が無い) は, 水準が
    # 分からないことを知らせる
    broken = copy.deepcopy(recorded)
    broken["action"]["decision"].pop("max_order")
    config_path.unlink()
    ml_quest.save_problem(broken, place)
    body = read()
    assert body["outputs"] is None
    assert body["demand"]["levels"] is None
    assert body["demand"]["levels_from"] is None
    assert body["demand"]["notes"][0].startswith(
        "問題の設定の分位点の水準を読めません。問題に直すところがあります"
    )
    assert body["demand"]["problem"] == CLASSIFICATION_SAMPLE


def test_problem_demand(client: TestClient, tmp_path: Path) -> None:
    """
    骨組みを書き出した需要の予測と発注の問題の設定が選べて, テンプレート
    tabular_demand を返すことを確かめる関数 (ML-Quest が無ければ飛ばす)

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
    # 骨組みを書き出したプロジェクトの記録を持つ問題の設定
    quest = pytest.importorskip("ml_quest")
    home = tmp_path / "pathfinder"
    problem = demand_problem(quest)
    project = tmp_path / "demand"
    quest.make_project(problem, project)
    save_problem(
        quest, home, "demand", quest.record_project(problem, project)
    )
    response = client.get("/api/problems")
    assert response.status_code == 200, response.text
    entries = {
        Path(entry["path"]).parent.name: entry
        for entry in response.json()["problems"]
    }
    assert entries["demand"]["usable"] is True, entries["demand"]
    assert entries["demand"]["example"] == "tabular_demand"


# 骨組みの約束を確かめる役割ごとの, テンプレートと出力の 1 つの名前
CONTRACT_CASES = {
    "anomaly": ("tabular_autoencoder", "recon"),
    "rank": ("two_tower_retrieval", "score"),
    "uplift": ("tabular_uplift", "treated"),
    "price": ("tabular_price", "units"),
    "demand": ("tabular_demand", "quantiles"),
    "group": ("contrastive_encoder", "embedding"),
}


# テンプレートのままの出力の形の最後の大きさが, 骨組みが読む数と違う出力 (異常の
# 検知の再構成はテンプレートの列の数, 需要の予測と発注はテンプレートの水準の数)
TEMPLATE_OUTPUTS = {
    "anomaly": ["outputs.recon"],
    "demand": ["outputs.quantiles"],
}


def contract_problem(
    ml_eda: Any, ml_quest: Any, kind: str, root: Path
) -> Path:
    """
    骨組みを書き出し, 記録のデータセットを持つ問題の設定を保存する関数

    Parameters
    ----------
    ml_eda: Any
        ML-EDA のモジュール
    ml_quest: Any
        ML-Quest のモジュール
    kind: str
        役割 (CONTRACT_CASES の鍵)
    root: Path
        プロジェクト, データセットと問題の設定を置く場所

    Returns
    ----------
    place: Path
        保存した問題の設定のファイル
    """
    # 役割ごとの問題の設定
    makers = {
        "anomaly": anomaly_problem, "rank": rank_problem,
        "uplift": uplift_problem, "price": price_problem,
        "demand": demand_problem, "group": group_problem,
    }
    problem = makers[kind](ml_quest)
    project = root / "project"
    ml_quest.make_project(problem, project)
    recorded = ml_quest.record_project(problem, project)

    # 記録のデータセット (並べるは記録の場所の反応の表, まとめるは群を
    # 作る表)
    if kind == "rank":
        rows = [{"member": f"m{number % 6}", "item_id": f"i{number % 4}",
                 "ts": number, "qty": 1} for number in range(40)]
        reactions = Path(recorded["project"]["dataset"])
        reactions.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(reactions, index=False)
    elif kind == "group":
        write_group_rows(Path(recorded["project"]["dataset"]))
    elif kind == "anomaly":
        dataset = write_anomaly_dataset(ml_eda, root, labeled=True)
        recorded["project"]["dataset"] = str(dataset)
    else:
        writers = {"uplift": write_uplift_dataset,
                   "price": write_price_dataset,
                   "demand": write_demand_dataset}
        dataset = writers[kind](ml_eda, root)
        recorded["project"]["dataset"] = str(dataset)
    place = root / "problem.yaml"
    ml_quest.save_problem(recorded, place)

    return place


def template_values(info: dict[str, Any]) -> dict[str, int]:
    """
    データセットから読んだ入力と出力から, テンプレートの書き換える引数の値を作る
    関数 (画面の「データセットから入力と出力を作る」と同じ値)

    Parameters
    ----------
    info: dict[str, Any]
        POST /api/dataset/inputs の結果

    Returns
    ----------
    values: dict[str, int]
        引数の名前から値
    """
    # 並べるはユーザーと品物の数, 他は入力の幅 (需要は水準の数も)
    if info["rank"] is not None:
        values = {"users": info["rank"]["users"],
                  "items": info["rank"]["items"]}
        return values
    values = {"features": info["inputs"][0]["shape"][-1]}
    if info["demand"] is not None:
        values["levels"] = info["outputs"]

    return values


@pytest.mark.parametrize("kind", list(CONTRACT_CASES))
def test_project_save_contract(
    client: TestClient, tmp_path: Path, kind: str
) -> None:
    """
    問題の設定から決めた保存先では, 骨組みの学習のスクリプトが読む入力と
    出力に合わない定義を直す場所付きの 409 で断り, データセットから作った
    テンプレートは通し, 直さずに書く指定では書くことを確かめる関数 (ML-EDA と
    check_model_contract のある ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        役割 (CONTRACT_CASES の鍵)

    Returns
    ----------
    None
    """
    # 記録のデータセットから入力と出力を作ったテンプレート
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    example, output = CONTRACT_CASES[kind]
    place = contract_problem(ml_eda, ml_quest, kind, tmp_path)
    target = client.post(
        "/api/project/target", json={"path": str(place)}
    ).json()
    assert target["example"] == example
    info = client.post(
        "/api/dataset/inputs",
        json={"path": target["dataset"], "problem": str(place)}
    ).json()
    template = client.get(f"/api/examples/{example}").json()["spec"]
    response = client.post("/api/templates/adapt", json={
        "spec": template, "name": example, "values": template_values(info)
    })
    assert response.status_code == 200, response.text
    spec = response.json()["spec"]
    names = list(spec["inputs"])

    # テンプレートのままの幅は, 入力ごとの直す場所と数を出す 409 (書き無し)
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": template}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert "合わない所" in detail["message"]
    assert [item["id"] for item in detail["findings"]] == [
        f"inputs.{name}" for name in names
    ] + TEMPLATE_OUTPUTS.get(kind, [])
    assert all(item["level"] == "error" for item in detail["findings"])
    assert "最後の次元の大きさ" in detail["findings"][0]["message"]
    assert detail["widths"] and detail["notes"] == []
    assert not Path(target["path"]).exists()

    # 入力の名前と出力の名前の違いの直す場所
    renamed = copy.deepcopy(spec)
    renamed["inputs"][f"{names[0]}_in"] = renamed["inputs"].pop(names[0])
    renamed["outputs"][f"{output}_out"] = renamed["outputs"].pop(output)
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": renamed}
    )
    assert response.status_code == 409, response.text
    ids = {item["id"] for item in response.json()["detail"]["findings"]}
    assert ids == {"inputs", f"inputs.{names[0]}_in", "outputs"}

    # 合う定義は確認の通知無しの書き込み. 既にあるファイルは, 約束の
    # 確認より先に上書きの確認. 直さずに書く指定は合わなくても書き込み
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": renamed}
    )
    assert response.status_code == 409, response.text
    assert "既にあります" in response.json()["detail"]
    response = client.put("/api/project/model", json={
        "path": str(place), "spec": renamed, "overwrite": True,
        "accept_contract": True
    })
    assert response.status_code == 200, response.text
    written = yaml.safe_load(Path(target["path"]).read_text())
    assert f"{output}_out" in written["outputs"]


# 出力の形の最後の大きさを変える役割ごとの, 出力の名前, 書き換える
# ノード, 書き換える前と後の値の差と, 直し方の文の数の説明
OUTPUT_CASES = {
    "anomaly": ("recon", "dec2", 1, "学習に使う列の数"),
    "uplift": ("treated", "treated2", 1, ""),
    "demand": ("quantiles", "demand2", 2, "学ぶ水準の数"),
}


@pytest.mark.parametrize("kind", list(OUTPUT_CASES))
def test_project_save_output_size(
    client: TestClient, tmp_path: Path, kind: str
) -> None:
    """
    入力が合っていて出力の形の最後の大きさだけが骨組みが読む数と違う
    定義を, 形の推定で求めた大きさと直す場所付きの 409 で断ることを確認
    る関数 (ML-EDA と check_model_contract のある ML-Quest が無ければ
    飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        役割 (OUTPUT_CASES の鍵)

    Returns
    ----------
    None
    """
    # 記録のデータセットから作ったテンプレートの, 出力の前のノードの幅だけを変更
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    output, node, step, label = OUTPUT_CASES[kind]
    example = CONTRACT_CASES[kind][0]
    place = contract_problem(ml_eda, ml_quest, kind, tmp_path)
    target = client.post(
        "/api/project/target", json={"path": str(place)}
    ).json()
    info = client.post(
        "/api/dataset/inputs",
        json={"path": target["dataset"], "problem": str(place)}
    ).json()
    template = client.get(f"/api/examples/{example}").json()["spec"]
    spec = client.post("/api/templates/adapt", json={
        "spec": template, "name": example, "values": template_values(info)
    }).json()["spec"]
    params = spec["nodes"][node]["params"]
    expected = params["out_features"]
    params["out_features"] = expected + step

    # 入力は合うので, 出力だけの直す場所 (書き無し)
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    size = f"{label} {expected}" if label else f" {expected}"
    assert detail["findings"] == [{
        "level": "error", "id": f"outputs.{output}",
        "message": f"出力 {output} の最後の次元の大きさを{size} にしてください "
                   f"(今は {expected + step})。"
    }]
    assert detail["notes"] == []
    assert not Path(target["path"]).exists()


def test_project_save_output_not_inferred(
    client: TestClient, tmp_path: Path
) -> None:
    """
    出力の形を推定できない定義は, 出力の最後の大きさを確かめていないことを
    知らせて書くことを確かめる関数 (ML-EDA と check_model_contract のある
    ML-Quest が無ければ飛ばす)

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
    # 入力は合うが, 再構成の前のノードの入りの幅が前のノードと違う定義
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    place = contract_problem(ml_eda, ml_quest, "anomaly", tmp_path)
    target = client.post(
        "/api/project/target", json={"path": str(place)}
    ).json()
    info = client.post(
        "/api/dataset/inputs",
        json={"path": target["dataset"], "problem": str(place)}
    ).json()
    template = client.get("/api/examples/tabular_autoencoder").json()["spec"]
    spec = client.post("/api/templates/adapt", json={
        "spec": template, "name": "tabular_autoencoder",
        "values": template_values(info)
    }).json()["spec"]
    spec["nodes"]["dec2"]["params"]["in_features"] += 1

    # 合わない所は無く, 確かめていない出力の通知付きの書き込み
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 200, response.text
    notes = response.json()["notes"]
    assert len(notes) == 1, notes
    assert notes[0].startswith(
        "出力 recon の形を推定できないので、大きさは確認していません: "
    )
    assert "in_features" in notes[0]
    assert Path(target["path"]).exists()


def adapted_spec(
    client: TestClient, place: Path, example: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    記録のデータセットから入力と出力を作ったテンプレートを返す関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    place: Path
        問題の設定のファイル
    example: str
        テンプレートの名前

    Returns
    ----------
    spec: dict[str, Any]
        書き換えたテンプレートの定義
    target: dict[str, Any]
        保存先 (POST /api/project/target の結果)
    """
    # 保存先, データセットの入力と出力, テンプレートの書き換え
    target = client.post(
        "/api/project/target", json={"path": str(place)}
    ).json()
    info = client.post(
        "/api/dataset/inputs",
        json={"path": target["dataset"], "problem": str(place)}
    ).json()
    template = client.get(f"/api/examples/{example}").json()["spec"]
    spec = client.post("/api/templates/adapt", json={
        "spec": template, "name": example, "values": template_values(info)
    }).json()["spec"]

    return spec, target


def reshaped(
    spec: dict[str, Any], output: str, shape: list[int]
) -> dict[str, Any]:
    """
    出力の出どころの後に, バッチの次元を残して形を変えるノードを足す関数

    Parameters
    ----------
    spec: dict[str, Any]
        定義 (その場で書き換える)
    output: str
        出力の名前
    shape: list[int]
        バッチの次元を除いた形

    Returns
    ----------
    spec: dict[str, Any]
        書き換えた定義
    """
    # op.Reshape のノードを出力の出どころにする
    node = f"{output}_reshape"
    spec["nodes"][node] = {"unit": "op.Reshape", "params": {"shape": shape},
                           "inputs": spec["outputs"][output]}
    spec["outputs"][output] = node

    return spec


def test_project_save_output_batch_shapes(
    client: TestClient, tmp_path: Path
) -> None:
    """
    骨組みが reshape して読む出力は, 最後の大きさでなくバッチの次元を
    除いた大きさで比べることを確かめる関数 (ML-EDA と check_model_contract
    のある ML-Quest が無ければ飛ばす)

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
    # 効果の見積もりの (件数,) と (件数, 1, 1) の出力は 1 として通す
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    place = contract_problem(ml_eda, ml_quest, "uplift", tmp_path / "u")
    spec, _ = adapted_spec(client, place, "tabular_uplift")
    reshaped(spec, "treated", [])
    reshaped(spec, "control", [1, 1])
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []

    # 需要の予測と発注の (件数, 水準の数, 1) は水準の数として通し, 違う
    # 数は形と積を添えた直す場所
    place = contract_problem(ml_eda, ml_quest, "demand", tmp_path / "d")
    spec, _ = adapted_spec(client, place, "tabular_demand")
    levels = spec["nodes"]["demand2"]["params"]["out_features"]
    batch = spec["inputs"]["x"]["shape"][0]
    reshaped(spec, "quantiles", [-1, 1])
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 200, response.text
    spec["nodes"]["demand2"]["params"]["out_features"] = levels + 1
    response = client.put("/api/project/model", json={
        "path": str(place), "spec": spec, "overwrite": True
    })
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["findings"] == [{
        "level": "error", "id": "outputs.quantiles",
        "message": "出力 quantiles のバッチの次元を除いた大きさ (残りの次元"
                   f"の積) を学ぶ水準の数 {levels} にしてください (今は形 "
                   f"[{batch}, {levels + 1}, 1] で {levels + 1})。"
    }]


def test_project_save_output_kept_shape(
    client: TestClient, tmp_path: Path
) -> None:
    """
    出力をそのまま使う骨組み (異常の検知の再構成) は, 積が合っても
    (件数, 数) の 2 次元でない出力を直す場所にすることを確かめる関数
    (ML-EDA と check_model_contract のある ML-Quest が無ければ飛ばす)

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
    # 再構成を (件数, 列の数, 1) にした定義
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    place = contract_problem(ml_eda, ml_quest, "anomaly", tmp_path)
    spec, target = adapted_spec(client, place, "tabular_autoencoder")
    batch, columns = spec["inputs"]["x"]["shape"]
    reshaped(spec, "recon", [-1, 1])

    # 2 次元にする直す場所 (書き無し)
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["findings"] == [{
        "level": "error", "id": "outputs.recon",
        "message": f"出力 recon を (件数, 学習に使う列の数 {columns}) の "
                   "2 次元の形にしてください (学習スクリプトのテンプレートは出力を"
                   f"そのまま使います。今は形 [{batch}, {columns}, 1])。"
    }]
    assert not Path(target["path"]).exists()


def test_project_save_levels_without_dataset(
    client: TestClient, tmp_path: Path
) -> None:
    """
    記録のデータセットを読めなくても, 出力 quantiles の値の数を学習の設定
    の学ぶ水準の数と比べることを確かめる関数 (ML-EDA と
    check_model_contract のある ML-Quest が無ければ飛ばす)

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
    # 学習の設定の水準を, 問題の設定と違う 3 つにして消したデータセット
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    place = contract_problem(ml_eda, ml_quest, "demand", tmp_path)
    spec, target = adapted_spec(client, place, "tabular_demand")
    config_path = tmp_path / "project" / "configs" / "default" / "train.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["demand"]["levels"] = [0.25, 0.5, 0.75]
    config_path.write_text(yaml.safe_dump(config))
    shutil.rmtree(target["dataset"])

    # 問題の設定の水準の数の定義は, 学習の設定の数 3 との直す場所
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["widths"] == {"levels": 3}
    assert [item["id"] for item in detail["findings"]] == [
        "outputs.quantiles"
    ]
    assert "学ぶ水準の数 3 にしてください" in (
        detail["findings"][0]["message"]
    )

    # 学習の設定の数の定義は, データセットを読めない通知だけで書き込み
    spec["nodes"]["demand2"]["params"]["out_features"] = 3
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": spec}
    )
    assert response.status_code == 200, response.text
    notes = response.json()["notes"]
    assert len(notes) == 1 and "読めないため" in notes[0]


def test_project_save_contract_without_dataset(
    client: TestClient, tmp_path: Path
) -> None:
    """
    記録のデータセットを読めない場合は, 名前と出力だけを確かめ, 最後の
    大きさを確かめていないことを知らせることを確かめる関数 (ML-EDA と
    check_model_contract のある ML-Quest が無ければ飛ばす)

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
    # テンプレートのままの幅の定義と, 消したデータセット
    ml_eda = pytest.importorskip("ml_eda")
    ml_quest = pytest.importorskip("ml_quest")
    if not hasattr(ml_quest, "check_model_contract"):
        pytest.skip("ML-Quest に check_model_contract がありません")
    place = contract_problem(ml_eda, ml_quest, "anomaly", tmp_path)
    target = client.post(
        "/api/project/target", json={"path": str(place)}
    ).json()
    template = client.get("/api/examples/tabular_autoencoder").json()["spec"]
    shutil.rmtree(target["dataset"])

    # 名前は合うので書き込み, 幅を確かめていないことの通知
    response = client.put(
        "/api/project/model", json={"path": str(place), "spec": template}
    )
    assert response.status_code == 200, response.text
    notes = response.json()["notes"]
    assert len(notes) == 1 and "確認していません" in notes[0]

    # 名前の違いは, データセットを読めなくても出る 409 (通知付き)
    template["outputs"]["out"] = template["outputs"].pop("recon")
    response = client.put("/api/project/model", json={
        "path": str(place), "spec": template, "overwrite": True
    })
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert [item["id"] for item in detail["findings"]] == ["outputs"]
    assert detail["widths"] == {} and len(detail["notes"]) == 1


def test_project_save_old_quest(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の設定から決めた保存先で, 約束の確認に要る recipe_decoding の無い
    古い ML-Quest なら, 入れ直し方の案内付きの 501 で書かないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # 記録を読めるが約束の関数の無い ML-Quest
    project = make_project_dir(tmp_path / "proj").resolve()
    problem = tmp_path / "sales.yaml"
    problem.write_text("name: sales\n")
    spec_path = project / "models" / "model.yaml"
    stub = StubQuest({
        "model": {"project_model_spec": str(spec_path)},
        "data": {}, "project": {"path": str(project)}
    })
    old = SimpleNamespace(load_problem=stub.load_problem,
                          handoff=stub.handoff,
                          column_model_example=stub.column_model_example,
                          column_model_applies=stub.column_model_applies)
    monkeypatch.setitem(sys.modules, "ml_quest", old)

    # 保存先は決まるが, 書く前の確認で 501 (書き無し)
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": SPEC}
    )
    assert response.status_code == 501, response.text
    assert "recipe_decoding" in response.json()["detail"]
    assert not spec_path.exists()


def test_unchecked_widths() -> None:
    """
    データセットから求められなかった最後の大きさだけを知らせることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 数の鍵を持つ入力, 約束の数を持つ入力と, 鍵の無い入力
    contract = {"inputs": [
        {"name": None, "width": "observations", "size": None,
         "label": "観測の要素の数", "text": "観測"},
        {"name": "x", "width": "features", "size": 3,
         "label": "学習に使う列の数", "text": "行の特徴"},
        {"name": None, "width": None, "size": None, "label": None,
         "text": "時刻"},
    ], "outputs": [
        {"name": None, "width": "actions", "size": None,
         "label": "行動の数か次元の数", "text": "行動"},
    ]}
    assert unchecked_widths(contract, {}) == [
        "観測の要素の数 をデータセットから求められないため、入力 観測 の"
        "形の最後の次元の大きさは確認していません。",
        "行動の数か次元の数 をデータセットから求められないため、出力 行動 "
        "の形の最後の次元の大きさは確認していません。",
    ]
    assert unchecked_widths(
        contract, {"observations": 8, "actions": 2}
    ) == []
    assert unchecked_widths(None, {}) == []


def test_output_pairs() -> None:
    """
    最後の大きさの決まる約束の出力にだけ, 定義の出力の名前を当てることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 名前を決めた出力は同じ名前, 数の無い出力は除く
    named = {"outputs": [
        {"name": "treated", "width": None, "size": 1},
        {"name": "control", "width": None, "size": 1},
        {"name": "score", "width": None, "size": None},
    ]}
    pairs = output_pairs(named, {"treated": "a", "score": "b"})
    assert [name for _, name in pairs] == ["treated"]

    # 名前を問わない出力は, 数が合う場合だけ順に当て
    free = {"outputs": [{"name": None, "width": "features", "size": None}]}
    assert [name for _, name in output_pairs(free, {"noise": "a"})] == [
        "noise"
    ]
    assert output_pairs(free, {"a": "a", "b": "b"}) == []
    assert output_pairs(None, {"a": "a"}) == []


def churn_project(quest: Any, eda: Any, root: Path, home: Path) -> Path:
    """
    解約の引き止めの見本 (表の分類) の問題の設定と, 記録の場所に書き
    出したデータセットを作る関数

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール
    eda: Any
        ML-EDA のモジュール
    root: Path
        プロジェクトと元の表を置く場所
    home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    saved: Path
        保存した problem.yaml (識別子は 0123456789ab)
    """
    # 学習に使う列は 2 つ, クラスは yes と no の 2 つ
    problem = quest.example_problem(CLASSIFICATION_SAMPLE)
    project = root / "proj"
    quest.make_project(problem, project)
    recorded = quest.record_project(problem, project)
    saved = save_problem(quest, home, "0123456789ab", recorded)
    frame = pd.DataFrame({
        "months": np.arange(20), "fee": np.arange(20) * 2.0,
        "churned": ["yes", "no"] * 10
    })
    source = root / "churn.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "target": "churned", "task": "classification", "steps": [],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }
    eda.export_dataset(
        eda.load_data(source), recipe, recorded["project"]["dataset"]
    )

    return saved


def churn_spec(client: TestClient, features: int, classes: int) -> Any:
    """
    テンプレート mlp の入力の幅と出力の数を書き換えた定義を作る関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    features: int
        入力 x の幅
    classes: int
        出力 logits の数

    Returns
    ----------
    spec: Any
        書き換えた定義
    """
    spec = client.get("/api/examples/mlp").json()["spec"]
    spec["inputs"]["x"]["shape"] = [8, features]
    spec["nodes"]["fc1"]["params"]["in_features"] = features
    spec["nodes"]["head"]["params"]["out_features"] = classes

    return spec


def test_project_save_column_shape(
    client: TestClient, tmp_path: Path, pathfinder_home: Path
) -> None:
    """
    入力の形をデータセットで決める列の予測の問題では, 入力の幅かクラスの
    数がデータセットと違う定義を直す場所付きの 409 で断り, 合う定義と
    直さずに書く指定は書くことを確かめる関数 (ML-EDA と ML-Quest が無ければ
    飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    # テンプレートのまま (入力 16, 出力 3) は, 入力と出力の両方の直す場所
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    spec_path = Path(client.post(
        "/api/project/target", json={"path": str(saved)}
    ).json()["path"])
    template = client.get("/api/examples/mlp").json()["spec"]
    response = client.put(
        "/api/project/model", json={"path": str(saved), "spec": template}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert "データセットと形が合わない所が 2 件" in detail["message"]
    assert "学習すると失敗します" in detail["message"]
    assert [item["id"] for item in detail["findings"]] == [
        "inputs.x", "outputs.logits"
    ]
    assert "[バッチ, 2]" in detail["findings"][0]["message"]
    assert "[8, 16]" in detail["findings"][0]["message"]
    assert detail["kind"] == "dataset"
    assert detail["findings"][1]["message"] == (
        "出力 logits の最後の次元をクラスの数 (2) にしてください (今は 3)。"
    )
    assert not spec_path.exists()

    # 出力の数だけが違う定義と, データセットに無い入力の名前
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": churn_spec(client, 2, 3)
    })
    assert [item["id"] for item in response.json()["detail"]["findings"]] == [
        "outputs.logits"
    ]
    renamed = churn_spec(client, 2, 2)
    renamed["inputs"]["features"] = renamed["inputs"].pop("x")
    renamed["nodes"]["fc1"]["inputs"] = "features"
    response = client.put(
        "/api/project/model", json={"path": str(saved), "spec": renamed}
    )
    ids = [item["id"] for item in response.json()["detail"]["findings"]]
    assert ids == ["inputs.x", "inputs.features"]

    # 計算がエラーになる定義 (入力の幅と合わない全結合) と, 部品も出力も
    # 無い定義は, 学習で必ず止まるので断る
    broken = churn_spec(client, 2, 2)
    broken["nodes"]["fc1"]["params"]["in_features"] = 5
    response = client.put(
        "/api/project/model", json={"path": str(saved), "spec": broken}
    )
    assert response.status_code == 409, response.text
    found = response.json()["detail"]["findings"]
    assert [item["id"] for item in found] == ["outputs.logits"]
    assert "出力 logits を求める計算がエラーになります" in found[0]["message"]
    empty = {**churn_spec(client, 2, 2), "nodes": {}, "outputs": {}}
    response = client.put(
        "/api/project/model", json={"path": str(saved), "spec": empty}
    )
    assert response.status_code == 409, response.text
    found = response.json()["detail"]["findings"]
    assert [item["id"] for item in found] == ["outputs"]
    assert "定義に出力がありません" in found[0]["message"]

    # 合う定義は書き, 直さずに書く指定は合わなくても書く
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": churn_spec(client, 2, 2)
    })
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": template, "overwrite": True,
        "accept_contract": True
    })
    assert response.status_code == 200, response.text
    assert yaml.safe_load(spec_path.read_text())["inputs"]["x"]["shape"] == [
        8, 16
    ]


def write_networks(client: TestClient, saved: Path, row: Any) -> Path:
    """
    プロジェクトの学習の設定に networks を足して, 式で組み立てる課題にする関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    saved: Path
        保存した problem.yaml
    row: Any
        定義の保存先 models/model.yaml を読むモデル u の inputs と outputs

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    """
    # 式で使う名前 image は, データセットの x
    target = client.post(
        "/api/project/target", json={"path": str(saved)}
    ).json()
    assert target["composed"] is False
    project = Path(target["project"])
    config = project / "configs" / "default" / "train.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["data"]["names"] = {"image": "x"}
    settings["networks"] = {
        "G": {"spec": "models/G.yaml", "inputs": {"z": {"shape": [8]}},
              "outputs": {"out": {"shape": [1]}}},
        "u": {"spec": "models/model.yaml", **row}, "T": {"copies": "u"}
    }
    config.write_text(yaml.safe_dump(settings, sort_keys=False))

    return project


def test_formula_model_is_not_compared_with_dataset(
    client: TestClient, tmp_path: Path, pathfinder_home: Path
) -> None:
    """
    式で組み立てる課題のモデルだけ, データセットの入力と形が違っても保存でき,
    式が渡すものと数か形が違えば断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    # 他の課題では, データセットの x [バッチ, 2] と違う定義を断る
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    spec = {
        **SPEC, "inputs": {"a": {"shape": [2, 1]}, "b": {"shape": [2, 1]}},
        "nodes": {
            "both": {"unit": "op.Concat", "params": {"dim": -1},
                     "inputs": {"xs": ["a", "b"]}},
            "fc": {"unit": "nn.Linear", "inputs": "both",
                   "params": {"in_features": 2, "out_features": 1}}
        }
    }
    body = {"path": str(saved), "spec": spec}
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["kind"] == "dataset"

    # 式で組み立てる課題では, 同じ定義を保存できる
    project = write_networks(client, saved, {
        "inputs": {"place": {"shape": [1]}, "time": {"shape": [1]}},
        "outputs": {"out": {"shape": [1]}}
    })
    for path in (saved, project):
        response = client.post(
            "/api/project/target", json={"path": str(path)}
        )
        assert response.json()["composed"] is True
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []

    # 入力の数が違う定義と形が違う定義は断り, 直さずに保存することも選べる
    body["overwrite"] = True
    response = client.put("/api/project/model", json={**body, "spec": SPEC})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "contract"
    assert detail["findings"] == [{
        "level": "error", "id": "inputs",
        "message": "学習のスクリプトがこのモデルに渡すものは 2 つ (place、time) "
                   "です。定義の入力を 2 つにしてください (今は 1 つ)。"
    }]
    wide = {**spec, "inputs": {**spec["inputs"], "b": {"shape": [2, 3]}}}
    response = client.put("/api/project/model", json={**body, "spec": wide})
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["findings"] == [{
        "level": "error", "id": "inputs.b",
        "message": "入力 b の形を、学習のスクリプトが渡す time の形 [バッチ, 1] に"
                   "してください (今は [2, 3])。"
    }]
    response = client.put("/api/project/model", json={
        **body, "spec": wide, "accept_contract": True
    })
    assert response.status_code == 200, response.text


def test_formula_model_takes_data(
    client: TestClient, tmp_path: Path, pathfinder_home: Path
) -> None:
    """
    データの 1 件の中身を受け取るモデルは, 式で組み立てる課題でもデータセットの
    形と比べ, 入力の名前は比べないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    project = write_networks(client, saved, {
        "inputs": {"image": {"data": "image"}},
        "outputs": {"out": {"shape": [2]}}
    })

    # 出力がまだ無く, 形も違う定義は断る
    body = {"path": str(saved), "spec": SPEC, "overwrite": True}
    response = client.put("/api/project/model", json={
        **body, "spec": {**SPEC, "outputs": {}}
    })
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["findings"] == [{
        "level": "error", "id": "outputs",
        "message": "学習のスクリプトがこのモデルから受け取るものは 1 つ (out) "
                   "です。定義の出力を 1 つにしてください (今は 0 つ)。"
    }, {
        "level": "error", "id": "inputs.x",
        "message": "入力 x の形を、学習のスクリプトが渡す image の形 [バッチ, 2] に"
                   "してください (今は [4, 3])。"
    }]
    spec = {
        **SPEC, "inputs": {"photo": {"shape": [4, 2]}},
        "nodes": {"fc": {"unit": "nn.Linear", "inputs": "photo",
                         "params": {"in_features": 2, "out_features": 2}}}
    }
    response = client.put("/api/project/model", json={**body, "spec": spec})
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []

    # データセットを読めなければ, 理由を伝えて保存する
    shutil.rmtree(project / "outputs" / "dataset")
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 200, response.text
    assert "入力の形は確認していません" in response.json()["notes"][0]


# 生成するモデルと見分けるモデルを一緒に学ぶ課題の config. F は固定, 平均は
# 自分の定義を持って生成を追い, 控えは生成と同じ定義を使う
PAIR_CONFIG = """
compose:
  models:
    生成: {}
    C: {}
    F: {frozen: true}
    平均: {follows: 生成, rate: 0.01}
    控え: {follows: 生成, rate: 0.5}
networks:
  生成:
    spec: models/生成.yaml
    inputs: {in1: {shape: [3]}}
    outputs: {out: {shape: [2]}}
  C:
    spec: models/C.yaml
    inputs: {in1: {shape: [2]}}
    outputs: {out: {shape: [1]}}
  F:
    spec: models/F.yaml
    weights: outputs/before/final_model.pt
    inputs: {in1: {shape: [2]}}
    outputs: {out: {shape: [1]}}
  平均:
    spec: models/平均.yaml
    inputs: {in1: {shape: [3]}}
    outputs: {out: {shape: [2]}}
  控え: {copies: 生成}
  外: {spec: ../outside.yaml}
"""


def pair_project(path: Path) -> Path:
    """
    2 つ以上のモデルを学ぶ, 式で組み立てる課題のプロジェクトを作る関数

    Parameters
    ----------
    path: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    path: Path
        プロジェクトのディレクトリ (リンクをたどった場所)
    """
    config = path / "configs" / "default" / "train.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(PAIR_CONFIG, encoding="utf-8")

    return path.resolve()


def test_networks_are_listed(client: TestClient, tmp_path: Path) -> None:
    """
    定義のファイルを持つモデルだけを config の順に並べ, 直すときに守ることを
    添えることを確かめる関数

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
    # 選ばなければ, 初めのモデル. 同じ定義を使うモデルとプロジェクトの外の
    # 場所は並べない
    project = pair_project(tmp_path / "pair")
    response = client.post(
        "/api/project/target", json={"path": str(project)}
    )
    assert response.status_code == 200, response.text
    target = response.json()
    assert target["path"] == str(project / "models" / "生成.yaml")
    assert target["source"] == "project" and target["network"] == "生成"
    stop = "違うと、学習を始める前に止まります。"
    assert [(item["name"], item["mark"], item["note"])
            for item in target["networks"]] == [
        ("生成", None,
         "控え も、この定義を使います。層の数か幅を変えたら、このモデルを追う "
         "平均 も同じにしてください。"),
        ("C", None, None),
        ("F", "固定",
         "このモデルの重みは学習で変わりません。始めの重みを "
         "outputs/before/final_model.pt から読みます。層の数と幅はその"
         f"ファイルに合わせてください。{stop}"),
        ("平均", "生成 を追う",
         "このモデルの重みは学習の間 生成 の重みを追います。層の数と幅は "
         f"生成 と同じにしてください。{stop}"),
    ]

    # ほかの課題には無い
    other = make_project_dir(tmp_path / "proj")
    target = client.post(
        "/api/project/target", json={"path": str(other)}
    ).json()
    assert target["networks"] == [] and target["network"] is None


def test_network_is_saved_to_its_own_file(
    client: TestClient, tmp_path: Path
) -> None:
    """
    選んだモデルの定義だけを読み書きし, 無い名前を断ることを確かめる関数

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
    # 初めのモデルの定義がある所で, 2 つ目のモデルを選ぶ
    project = pair_project(tmp_path / "pair")
    first = client.put(
        "/api/project/model", json={"path": str(project), "spec": SPEC}
    )
    assert first.status_code == 200, first.text
    before = (project / "models" / "生成.yaml").read_bytes()
    chosen = {"path": str(project), "network": "C"}
    target = client.post("/api/project/target", json=chosen).json()
    place = project / "models" / "C.yaml"
    assert target["path"] == str(place) and target["exists"] is False
    assert target["source"] == "network" and target["network"] == "C"
    found = client.post("/api/project/model/read", json=chosen).json()
    assert found["path"] == str(place) and found["exists"] is False

    # 選んだモデルが受け取るものと比べる (初めのモデルのものではなく)
    response = client.put("/api/project/model", json={**chosen, "spec": SPEC})
    assert response.status_code == 409, response.text
    assert [item["id"] for item
            in response.json()["detail"]["findings"]] == ["inputs.x"]
    spec = {
        **SPEC, "inputs": {"x": {"shape": [4, 2]}},
        "nodes": {"fc": {"unit": "nn.Linear", "inputs": "x",
                         "params": {"in_features": 2, "out_features": 1}}}
    }
    response = client.put("/api/project/model", json={**chosen, "spec": spec})
    assert response.status_code == 200, response.text
    assert (project / "models" / "生成.yaml").read_bytes() == before
    found = client.post("/api/project/model/read", json=chosen).json()
    assert found["spec"]["nodes"]["fc"]["params"]["out_features"] == 1

    # networks に無いモデル, 同じ定義を使うモデル, プロジェクトの外の場所
    for name in ("D", "控え", "外"):
        for method, path in (("POST", "/api/project/target"),
                             ("POST", "/api/project/model/read"),
                             ("PUT", "/api/project/model")):
            response = client.request(method, path, json={
                "path": str(project), "network": name, "spec": SPEC
            })
            assert response.status_code == 422, (name, path)
            assert "networks にありません" in response.json()["detail"]
    assert not (tmp_path / "outside.yaml").exists()


def test_progress_column_shape(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    形がデータセットと合わない定義を直さずに保存した問題の進みは, 済みに
    せず none と作り直す操作を返し, 合う定義に直すと done になることを
    確かめる関数 (ML-EDA と ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    monkeypatch: pytest.MonkeyPatch
        比べた回数を数える差し替え

    Returns
    ----------
    None
    """
    # 比べた回数 (同じファイルの間は使い回すことの確認)
    calls = []
    original = project_module.column_findings

    def counting(*args: Any) -> Any:
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(project_module, "column_findings", counting)
    monkeypatch.setattr(
        project_module, "PROGRESS_SHAPES", project_module.ShapeCache()
    )

    # テンプレートのまま直さずに保存した定義は none
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    template = client.get("/api/examples/mlp").json()["spec"]
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": template, "accept_contract": True
    })
    assert response.status_code == 200, response.text
    params = {"problem": "0123456789ab"}
    progress = client.get("/api/progress", params=params).json()
    assert progress["state"] == "none", progress
    assert "合いません" in progress["summary"]
    assert progress["next"]["label"] == "入力と出力を作る"
    assert progress["next"]["path"] == "/?dialog=project"
    assert client.get("/api/progress", params=params).json() == progress
    assert len(calls) == 1

    # 合う定義に書き直すと done
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": churn_spec(client, 2, 2),
        "overwrite": True
    })
    assert response.status_code == 200, response.text
    progress = client.get("/api/progress", params=params).json()
    assert progress["state"] == "done", progress


def export_churn(eda: Any, root: Path, saved: Path, classes: list[str]) -> None:
    """
    解約の引き止めの見本のデータセットを, 正解のクラスを替えて記録の場所に
    書き出し直す関数

    Parameters
    ----------
    eda: Any
        ML-EDA のモジュール
    root: Path
        プロジェクトと元の表を置く場所
    saved: Path
        保存した problem.yaml
    classes: list[str]
        正解のクラス (繰り返して 30 行にする)

    Returns
    ----------
    None
    """
    # 記録のデータセットの場所 (相対ならプロジェクトから)
    recorded = yaml.safe_load(saved.read_text())["project"]["dataset"]
    dataset = Path(recorded)
    if not dataset.is_absolute():
        dataset = root / "proj" / dataset
    frame = pd.DataFrame({
        "months": np.arange(30), "fee": np.arange(30) * 2.0,
        "churned": (classes * 30)[:30]
    })
    source = root / "churn.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "target": "churned", "task": "classification", "steps": [],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2}
    }
    eda.export_dataset(
        eda.load_data(source), recipe, str(dataset), overwrite=True
    )


def test_progress_column_shape_from_mark(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    保存のときに目印へ出力の形の推定の結果を残し, 進みは推定せずに前と
    同じ答えを返すことを確かめる関数. 保存の後にデータセットを書き出し
    直した場合と, 結果の無い古い目印も確かめる (ML-EDA と ML-Quest が
    無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    monkeypatch: pytest.MonkeyPatch
        推定の回数を数える差し替え

    Returns
    ----------
    None
    """
    # 推定の回数 (進みでは推定しないことの確認)
    calls = []
    original = project_module.inferred_shapes

    def counting(spec: Any) -> Any:
        calls.append(spec)
        return original(spec)

    monkeypatch.setattr(project_module, "inferred_shapes", counting)

    def progress() -> dict[str, Any]:
        # 使い回しを空にして, 1 回目と同じ道を通す
        monkeypatch.setattr(
            project_module, "PROGRESS_SHAPES", project_module.ShapeCache()
        )
        monkeypatch.setattr(
            project_module, "PROGRESS_INPUTS", project_module.InputsCache()
        )
        calls.clear()
        response = client.get(
            "/api/progress", params={"problem": "0123456789ab"}
        )
        assert response.status_code == 200, response.text
        found: dict[str, Any] = response.json()
        return found

    # テンプレートのまま直さずに保存した定義 (出力の数が違う) は, 目印に推定の
    # 結果が残り, 進みは推定せずに none
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    spec_path = Path(client.post(
        "/api/project/target", json={"path": str(saved)}
    ).json()["path"])
    mark = spec_path.with_name(spec_path.stem + ".dataset.json")
    template = client.get("/api/examples/mlp").json()["spec"]
    template["inputs"]["x"]["shape"] = [8, 2]
    template["nodes"]["fc1"]["params"]["in_features"] = 2
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": template, "accept_contract": True
    })
    assert response.status_code == 200, response.text
    record = json.loads(mark.read_text())
    assert record["output_shape"]["name"] == "logits"
    assert record["output_shape"]["value"]["shape"][-1] == 3
    found = progress()
    assert found["state"] == "none", found
    assert "合いません" in found["summary"]
    assert calls == []

    # 保存のときと推定の土台 (ML-ModelControl, 部品のライブラリ, 自作の
    # 部品) が違う結果は使わず, 推定して同じ答え
    saved_shape = record["output_shape"]
    record["output_shape"] = {**saved_shape, "basis": "0" * 64}
    mark.write_text(json.dumps(record))
    assert progress() == found
    assert len(calls) == 1

    # 目印と読んだ定義の中身が違う (読む間に書き換えられた) 場合も推定する
    record["output_shape"] = saved_shape
    mark.write_text(json.dumps(record))
    original_mark = project_module.read_mark

    def other_spec(path: Path) -> Any:
        found_mark = original_mark(path)
        found_mark["output"]["spec_sha256"] = "0" * 64
        return found_mark

    monkeypatch.setattr(project_module, "read_mark", other_spec)
    assert progress() == found
    assert len(calls) == 1
    monkeypatch.setattr(project_module, "read_mark", original_mark)
    assert progress() == found
    assert calls == []

    # 結果の無い古い目印は, 前と同じく推定して同じ答え
    del record["output_shape"]
    mark.write_text(json.dumps(record))
    assert progress() == found
    assert len(calls) == 1

    # 形の違う結果も, 無いものとして推定する
    record["output_shape"] = {"name": "logits", "value": None}
    mark.write_text(json.dumps(record))
    assert progress() == found
    assert len(calls) == 1

    # 合う定義に直すと, 推定せずに done
    response = client.put("/api/project/model", json={
        "path": str(saved), "spec": churn_spec(client, 2, 2),
        "overwrite": True
    })
    assert response.status_code == 200, response.text
    assert progress() == {
        "state": "done", "back": None,
        "summary": "モデルの定義は保存済みです。", "next": None
    }
    assert calls == []

    # 保存の後に, 定義のファイルにある出力の数を直に書き換えると, 目印は
    # 今の定義と合わなくなり, 推定に戻って none
    written = yaml.safe_load(spec_path.read_text())
    good = spec_path.read_text()
    written["nodes"]["head"]["params"]["out_features"] = 3
    spec_path.write_text(yaml.safe_dump(written, allow_unicode=True))
    found = progress()
    assert found["state"] == "none", found
    assert len(calls) == 1
    spec_path.write_text(good)
    assert progress()["state"] == "done"
    assert calls == []

    # 保存の後に, 入力と出力が同じままデータセットを書き出し直すと,
    # 残した結果で形を比べて done (変わっていないと書く)
    export_churn(eda, tmp_path, saved, ["yes", "no"])
    found = progress()
    assert found["state"] == "done", found
    assert "変わっていません" in found["summary"]
    assert calls == []

    # クラスの数を変えて書き出し直すと stale (残した結果は使わない)
    export_churn(eda, tmp_path, saved, ["yes", "no", "maybe"])
    found = progress()
    assert found["state"] == "stale", found
    assert found["back"] == "data"
    assert calls == []


def test_inference_basis_custom_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    定義が使う自作の部品を登録したモジュールのファイルが変わると推定の
    土台も変わり, 定義が使わなければ変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読み込んだモジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_modelcontrol import custom

    source = tmp_path / "lab_units.py"
    source.write_text("A = 1\n")
    monkeypatch.setitem(
        sys.modules, "lab_units", SimpleNamespace(__file__=str(source))
    )
    monkeypatch.setitem(custom.LOADED_MODULES, "lab_units", ["LabBlock"])
    uses = copy.deepcopy(SPEC)
    uses["nodes"]["fc"]["unit"] = "LabBlock"
    before = project_module.inference_basis(uses)
    plain = project_module.inference_basis(SPEC)

    # 使うモジュールのファイルが変わると土台も変わる
    source.write_text("A = 2\n")
    assert project_module.inference_basis(uses) != before
    assert project_module.inference_basis(SPEC) == plain


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_output_findings_from_shape(task: str) -> None:
    """
    目印に残した (JSON を通した) 推定の結果で比べても, 推定して比べた
    ときと同じ答えになることを確かめる関数

    Parameters
    ----------
    task: str
        タスク

    Returns
    ----------
    None
    """
    # 合う定義, 数の違う定義, 計算がエラーになる定義, 平らにした定義,
    # 出力の無い定義, 出力の出どころが無い定義
    wide = copy.deepcopy(SPEC)
    wide["nodes"]["fc"]["params"]["out_features"] = 5
    broken = copy.deepcopy(SPEC)
    broken["nodes"]["fc"]["params"]["in_features"] = 7
    flat = copy.deepcopy(SPEC)
    flat["nodes"]["flat"] = {
        "unit": "nn.Flatten", "params": {"start_dim": 0}, "inputs": "fc"
    }
    flat["outputs"] = {"y": "flat"}
    empty = {**copy.deepcopy(SPEC), "outputs": {}}
    missing = {**copy.deepcopy(SPEC), "outputs": {"y": "nothing"}}
    for spec in (SPEC, wide, broken, flat, empty, missing):
        for size in (1, 2):
            info = column_info(task, size)
            shape = json.loads(json.dumps(output_shape(spec)))
            assert dataset_output_findings(info, spec, shape) == (
                dataset_output_findings(info, spec)
            )

    # 名前が今の定義の出力と違う結果は使わずに推定する
    other = {**output_shape(wide), "name": "z"}  # type: ignore[dict-item]
    assert dataset_output_findings(column_info(task, 2), SPEC, other) == (
        dataset_output_findings(column_info(task, 2), SPEC)
    )


def column_info(task: str, outputs: int) -> DatasetInputs:
    """
    入力 x [None, 3] のデータセットから読んだ入力と出す値の数を作る関数

    Parameters
    ----------
    task: str
        タスク
    outputs: int
        出す値の数

    Returns
    ----------
    info: DatasetInputs
        読んだ入力と出す値の数
    """
    info = DatasetInputs(
        path="/d", task=task, outputs=outputs,
        inputs=[DatasetInput(name="x", shape=[4, 3], dtype="float32",
                             dataset_shape=[None, 3])]
    )

    return info


def test_input_findings_without_shape() -> None:
    """
    形を書いていない入力は比べずに知らせ, 名前の無い入力だけを定義に無い
    とすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 形を省いた入力と null の入力は通知だけ
    info = column_info("classification", 2)
    for entry in ({}, None):
        found, notes = input_findings(info, {"inputs": {"x": entry}})
        assert found == []
        assert notes == ["入力 x は形を書いていないので、形は確認していません。"]

    # 名前が無ければ定義に無い所
    found, notes = input_findings(info, {"inputs": {}})
    assert [item["message"] for item in found] == [
        "データセットの入力 x [バッチ, 3] が定義にありません。"
    ]
    assert notes == []


def test_regression_output_without_last_dim() -> None:
    """
    回帰と時系列の予測では (件数,) の出力も合うとみなし, 分類では断ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 出力 1 の全結合の後に, 最後の次元を除く平らにする部品
    flat = copy.deepcopy(SPEC)
    flat["nodes"]["fc"]["params"]["out_features"] = 1
    flat["nodes"]["flat"] = {
        "unit": "nn.Flatten", "params": {"start_dim": 0}, "inputs": "fc"
    }
    flat["outputs"] = {"y": "flat"}
    for task in ("regression", "forecasting"):
        assert dataset_output_findings(column_info(task, 1), flat) == ([], [])
    found, _ = dataset_output_findings(column_info("classification", 1), flat)
    assert [item["message"] for item in found] == [
        "出力 y を (件数, クラスの数 (1)) の形にしてください (今は [4])。"
    ]

    # 回帰で 2 次元の数が違う出力
    found, _ = dataset_output_findings(column_info("regression", 1), SPEC)
    assert [item["message"] for item in found] == [
        "出力 y の最後の次元を 1 にしてください (今は 2)。"
    ]


# 40 桁のコミットのハッシュ (前処理と部品のリビジョンの例)
HASH_A = "a" * 40
HASH_B = "b" * 40

# 翻訳の元の文と正解の文を番号にした tokenizer (同梱の例
# pretrained_text_to_text のモデル)
OPUS = PretrainedRef(model="Helsinki-NLP/opus-mt-ja-en", revision=HASH_A)

# 画像の前処理器と正解の文の tokenizer (同梱の例 pretrained_image_to_text
# のモデル)
VIT_GPT2 = PretrainedRef(
    model="nlpconnect/vit-gpt2-image-captioning", revision=HASH_B
)


def audio_spec(params: dict[str, Any]) -> dict[str, Any]:
    """
    音声の特徴を学習済みのモデルの本体に入れ, 平均して頭で分類する定義を作る
    関数

    Parameters
    ----------
    params: dict[str, Any]
        本体 backbone の引数

    Returns
    ----------
    spec: dict[str, Any]
        定義 (入力 input_features, 出力 logits)
    """
    spec = {
        "format_version": 1,
        "inputs": {"input_features": {"shape": [2, 80, 3000]}},
        "nodes": {
            "backbone": {
                "unit": "hf.AutoAudioModel", "params": params,
                "inputs": {"input_features": "input_features"}
            },
            "pool": {"unit": "op.Mean", "params": {"dim": 1},
                     "inputs": "backbone:last_hidden_state"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": 384, "out_features": 2},
                     "inputs": "pool"}
        },
        "outputs": {"logits": "head"}
    }

    return spec


def test_pretrained_findings() -> None:
    """
    入力に直接つながる学習済みの重みのノードを前処理と比べ, 名前か, どちらも
    ハッシュのリビジョンが違えば合わない所にし, ハッシュでないリビジョン
    は警告にすることを確かめる関数

    Returns
    ----------
    None
    """
    whisper = {"input_features": PretrainedRef(
        model="openai/whisper-tiny", revision=HASH_A
    )}

    # 名前もリビジョンも同じなら何も無い
    found, warnings = pretrained_findings(DatasetOutline(whisper), audio_spec({
        "model_name": "openai/whisper-tiny", "revision": HASH_A
    }))
    assert (found, warnings) == ([], [])

    # 名前が違えば合わない所 (リビジョンは比べない)
    found, warnings = pretrained_findings(DatasetOutline(whisper), audio_spec({
        "model_name": "facebook/wav2vec2-base", "revision": HASH_A
    }))
    assert [item["id"] for item in found] == ["nodes.backbone.model_name"]
    assert found[0]["message"] == (
        "入力 input_features は openai/whisper-tiny の前処理で書き出して"
        "ありますが、model_name は facebook/wav2vec2-base です。"
        "model_name を openai/whisper-tiny にしてください。"
    )
    assert warnings == []

    # どちらもハッシュでリビジョンが違えば合わない所
    found, warnings = pretrained_findings(DatasetOutline(whisper), audio_spec({
        "model_name": "openai/whisper-tiny", "revision": HASH_B
    }))
    assert [item["id"] for item in found] == ["nodes.backbone.revision"]
    assert f"revision を {HASH_A} にしてください" in found[0]["message"]

    # 部品が枝の名前か既定 (main) なら, 止めずにハッシュを勧める警告
    for params in ({"revision": "v1.0"}, {}):
        found, warnings = pretrained_findings(DatasetOutline(whisper), audio_spec({
            "model_name": "openai/whisper-tiny", **params
        }))
        assert found == []
        assert len(warnings) == 1
        assert f"入力 input_features の前処理はリビジョン {HASH_A} です" in (
            warnings[0]
        )
        assert "「入力と出力を作る」を押すと" in warnings[0]
    assert warnings[0].startswith("backbone の revision は main で、")

    # 前処理の側がハッシュでないか記録が無ければ, 書き出し直す警告
    for revision, state in (("main", "リビジョンが main な"),
                            (None, "リビジョンの記録が無い")):
        found, warnings = pretrained_findings(
            DatasetOutline({"input_features": PretrainedRef(
                model="openai/whisper-tiny", revision=revision
            )}),
            audio_spec({"model_name": "openai/whisper-tiny",
                        "revision": HASH_A})
        )
        assert found == []
        assert warnings[0].startswith(
            f"入力 input_features の前処理は{state}ので、backbone の重みと"
            "同じリビジョンかを確かめていません。"
        )
        assert "データの分析の段階で" in warnings[0]

    # 手元のディレクトリは ~ を展開して同じ場所なら名前が合い, 警告だけ
    home = str(Path("~/models/whisper").expanduser())
    found, warnings = pretrained_findings(
        DatasetOutline({"input_features": PretrainedRef(
            model="~/models/whisper"
        )}),
        audio_spec({"model_name": home})
    )
    assert found == []
    assert "手元のフォルダ ~/models/whisper から読む" in warnings[0]
    assert "データセットを書き出した後に" in warnings[0]


    # 重みを読まないノード, 前処理の無い入力, 名前とリビジョンの無い部品
    # は比べない
    spec = audio_spec({"model_name": "other", "pretrained": False})
    assert pretrained_findings(DatasetOutline(whisper), spec) == ([], [])
    assert pretrained_findings(DatasetOutline({}), audio_spec({"model_name": "other"})) == (
        [], []
    )
    linear = {"input_features": PretrainedRef(model="openai/whisper-tiny")}
    spec = audio_spec({"model_name": "openai/whisper-tiny"})
    spec["nodes"]["backbone"] = {
        "unit": "nn.Linear", "params": {"in_features": 3000,
                                        "out_features": 384},
        "inputs": "input_features"
    }
    assert pretrained_findings(DatasetOutline(linear), spec) == ([], [])

    # 文の tokenizer も同じ (bert_classifier の 2 つの入力のうち input_ids)
    bert = {
        "format_version": 1,
        "inputs": {"input_ids": {"shape": [2, 16], "dtype": "int64"},
                   "attention_mask": {"shape": [2, 16], "dtype": "int64"}},
        "nodes": {"bert": {
            "unit": "hf.AutoModel", "params": {"model_name": "bert-base"},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"}
        }},
        "outputs": {"out": "bert:pooler_output"}
    }
    found, _ = pretrained_findings(
        DatasetOutline({"input_ids": PretrainedRef(
            model="cl-tohoku/bert-base-japanese-v3"
        )}),
        bert
    )
    assert [item["id"] for item in found] == ["nodes.bert.model_name"]


def test_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元のディレクトリを, 推論の段階と同じく, パスの形か今あるディレクトリ
    で見分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        今のディレクトリの差し替え

    Returns
    ----------
    None
    """
    # パスの形なら無くても手元. ./ の無い相対パスは, 今あるディレクトリだけ
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "w").mkdir(parents=True)
    for model in ("./w", "../w", "~/w", "/abs/w", "models/w"):
        assert project_module.local_model(model), model
    for model in ("openai/whisper-tiny", "bert-base-uncased", ".hidden"):
        assert not project_module.local_model(model), model

    # ./ の無い相対のディレクトリでも, 当てはまる手元のフォルダの警告
    found, warnings = pretrained_findings(
        DatasetOutline({"input_features": PretrainedRef(model="models/w")}),
        audio_spec({"model_name": "models/w"})
    )
    assert found == []
    assert warnings[0].startswith("backbone は手元のフォルダ models/w から")


def test_dataset_outline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    記録のデータセットから, 前処理を持つ入力, 正解の文の tokenizer, 正解の
    種類と出す値の数を読み, 読めない場合は空にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の差し替え

    Returns
    ----------
    None
    """
    # 音声の特徴と文の tokenizer の両方 (マスクは前処理を持たない)
    inputs = [
        {"name": "input_values", "shape": [None, 16000],
         "feature_extractor": {"model": "facebook/wav2vec2-base",
                               "revision": HASH_A}},
        {"name": "attention_mask", "shape": [None, 16000]},
        {"name": "input_ids", "shape": [None, 8],
         "tokenizer": {"model": "bert-base-uncased"}},
        {"name": "pixel_values", "shape": [None, 3, 224, 224],
         "image_processor": VIT_GPT2.model_dump()},
    ]
    info: dict[str, Any] = {"inputs": inputs}
    eda = SimpleNamespace(model_inputs=lambda path: info)
    monkeypatch.setattr(
        project_module, "load_library", lambda *args: eda
    )
    outline = project_module.dataset_outline(str(tmp_path))
    assert {name: (ref.model, ref.revision)
            for name, ref in outline.sources.items()} == {
        "input_values": ("facebook/wav2vec2-base", HASH_A),
        "input_ids": ("bert-base-uncased", None),
        "pixel_values": (VIT_GPT2.model, HASH_B),
    }
    assert (outline.target, outline.target_kind, outline.outputs) == (
        None, None, None
    )

    # 正解の文の手順で書き出したものは, tokenizer, 種類と語彙の数も
    info.update({
        "target_kind": "text", "outputs": 51865,
        "target_tokenizer": {"model": "openai/whisper-tiny",
                             "revision": HASH_B},
    })
    outline = project_module.dataset_outline(str(tmp_path))
    assert outline.target == PretrainedRef(
        model="openai/whisper-tiny", revision=HASH_B
    )
    assert (outline.target_kind, outline.outputs) == ("text", 51865)

    # 記録が無い, ファイル 1 つ, 読めない場合は空
    empty = DatasetOutline({})
    assert project_module.dataset_outline(None) == empty
    table = tmp_path / "rows.csv"
    table.write_text("a\n1\n")
    assert project_module.dataset_outline(str(table)) == empty

    def broken(path: Path) -> Any:
        raise ValueError("壊れた説明")

    monkeypatch.setattr(
        project_module, "load_library",
        lambda *args: SimpleNamespace(model_inputs=broken)
    )
    assert project_module.dataset_outline(str(tmp_path)) == empty


def test_project_save_pretrained(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題から決めた保存先では, 学習済みのモデルの名前かリビジョンがデータ
    セットの前処理と違う定義を種類 pretrained の 409 で断り, ハッシュで
    ないリビジョンは書いて警告を返すことを確かめる関数 (ML-EDA と
    ML-Quest が無ければ飛ばす)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    monkeypatch: pytest.MonkeyPatch
        前処理と形の確認の差し替え

    Returns
    ----------
    None
    """
    # 記録のデータセットは音声の前処理を持つものとし, 形の確認は通す
    # (形の推定に transformers とネットワークが要るため)
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    saved = churn_project(quest, eda, tmp_path, pathfinder_home)
    recorded = []

    def sources(dataset: Any) -> Any:
        recorded.append(dataset)
        return DatasetOutline({"input_features": PretrainedRef(
            model="openai/whisper-tiny", revision=HASH_A
        )})

    monkeypatch.setattr(project_module, "dataset_outline", sources)
    monkeypatch.setattr(
        project_module, "column_findings", lambda *args: ([], [])
    )

    # 名前が違えば, 形の確認より先に止める (別のモデルでは形も変わり, 形の
    # 直し方は当てはまらないため)
    shape_calls = []

    def shapes(*args: Any) -> Any:
        shape_calls.append(args)
        return [{"level": "error", "id": "outputs.logits",
                 "message": "形が違います。"}], []

    monkeypatch.setattr(project_module, "column_findings", shapes)
    response = client.put("/api/project/model", json={
        "path": str(saved),
        "spec": audio_spec({"model_name": "facebook/wav2vec2-base"})
    })
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["kind"] == "pretrained"
    assert shape_calls == []

    # 形を直さずに書く指定では学習済みのモデルの比べを飛ばさず, そろえずに書く
    # 指定では形の確認を飛ばさない
    response = client.put("/api/project/model", json={
        "path": str(saved), "accept_contract": True,
        "spec": audio_spec({"model_name": "facebook/wav2vec2-base"})
    })
    assert response.json()["detail"]["kind"] == "pretrained"
    response = client.put("/api/project/model", json={
        "path": str(saved), "accept_pretrained": True,
        "spec": audio_spec({"model_name": "facebook/wav2vec2-base"})
    })
    assert response.json()["detail"]["kind"] == "dataset"
    assert len(shape_calls) == 1
    monkeypatch.setattr(
        project_module, "column_findings", lambda *args: ([], [])
    )

    # 名前が違えば書かない
    response = client.put("/api/project/model", json={
        "path": str(saved),
        "spec": audio_spec({"model_name": "facebook/wav2vec2-base"})
    })
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "pretrained"
    assert [item["id"] for item in detail["findings"]] == [
        "nodes.backbone.model_name"
    ]
    assert "予測だけが悪くなります" in detail["message"]
    assert recorded and recorded[0].endswith("dataset")

    # ハッシュでないリビジョン (部品の既定) は書いて警告
    response = client.put("/api/project/model", json={
        "path": str(saved),
        "spec": audio_spec({"model_name": "openai/whisper-tiny"})
    })
    assert response.status_code == 200, response.text
    assert len(response.json()["warnings"]) == 1
    assert response.json()["warnings"][0].startswith(
        "backbone の revision は main で、"
    )

    # 同じハッシュなら警告も無く, そろえずに書く指定は比べない
    response = client.put("/api/project/model", json={
        "path": str(saved), "overwrite": True,
        "spec": audio_spec({"model_name": "openai/whisper-tiny",
                            "revision": HASH_A})
    })
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []
    response = client.put("/api/project/model", json={
        "path": str(saved), "overwrite": True, "accept_pretrained": True,
        "spec": audio_spec({"model_name": "other"})
    })
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []


def speech_spec(params: dict[str, Any]) -> dict[str, Any]:
    """
    音声の特徴と教師の並びから, 学習済みのモデルで次の番号のロジットを出す
    定義 (同梱の例 pretrained_speech_to_text と同じ形) を作る関数

    Parameters
    ----------
    params: dict[str, Any]
        文を出すノード whisper の引数

    Returns
    ----------
    spec: dict[str, Any]
        定義 (入力 input_features と decoder_input_ids, 出力 logits)
    """
    spec = {
        "format_version": 1,
        "inputs": {
            "input_features": {"shape": [4, 80, 3000]},
            "decoder_input_ids": {"shape": [4, 16], "dtype": "int64"}
        },
        "nodes": {"whisper": {
            "unit": "hf.AutoModelForSpeechSeq2Seq", "params": params,
            "inputs": {"input_features": "input_features",
                       "decoder_input_ids": "decoder_input_ids"}
        }},
        "outputs": {"logits": "whisper:logits"}
    }

    return spec


# 正解の文を番号にした tokenizer (音声の特徴の抽出と同じモデル)
WHISPER = PretrainedRef(model="openai/whisper-tiny", revision=HASH_A)


def test_pretrained_findings_target() -> None:
    """
    正解の文の tokenizer を, 定義の最初の出力を出す学習済みの重みのノードと,
    入力の前処理と同じ決まりで比べることを確かめる関数

    Returns
    ----------
    None
    """
    # 入力の前処理と正解の tokenizer が同じなら, 同じノードを 2 度比べない
    both = DatasetOutline({"input_features": WHISPER}, target=WHISPER)
    assert pretrained_findings(both, speech_spec({
        "model_name": "openai/whisper-tiny", "revision": HASH_A
    })) == ([], [])
    found, warnings = pretrained_findings(both, speech_spec({
        "model_name": "openai/whisper-small", "revision": HASH_A
    }))
    assert [item["id"] for item in found] == ["nodes.whisper.model_name"]
    assert found[0]["message"].startswith("入力 input_features は")
    found, warnings = pretrained_findings(both, speech_spec({
        "model_name": "openai/whisper-tiny"
    }))
    assert found == [] and len(warnings) == 1

    # 正解の tokenizer だけでも, 名前が違えば合わない所
    target = DatasetOutline({}, target=WHISPER)
    found, warnings = pretrained_findings(target, speech_spec({
        "model_name": "openai/whisper-small", "revision": HASH_A
    }))
    assert found == [{
        "level": "error", "id": "nodes.whisper.model_name",
        "message": "正解の文は openai/whisper-tiny の tokenizer で番号に"
        "してありますが、model_name は openai/whisper-small です。"
        "model_name を openai/whisper-tiny にしてください。"
    }]
    assert warnings == []

    # どちらもハッシュでリビジョンが違えば合わない所
    found, _ = pretrained_findings(target, speech_spec({
        "model_name": "openai/whisper-tiny", "revision": HASH_B
    }))
    assert found[0]["id"] == "nodes.whisper.revision"
    assert found[0]["message"] == (
        f"正解の文は openai/whisper-tiny のリビジョン {HASH_A} の tokenizer "
        f"で番号にしてありますが、revision は {HASH_B} です。revision を "
        f"{HASH_A} にしてください。"
    )

    # ノードがハッシュでなければ, そろえ方を添えた警告
    found, warnings = pretrained_findings(target, speech_spec({
        "model_name": "openai/whisper-tiny"
    }))
    assert found == []
    assert warnings[0].startswith(
        f"whisper の revision は main で、正解の文の tokenizer はリビジョン "
        f"{HASH_A} です。"
    )
    assert "revision を tokenizer と同じリビジョンにそろえます" in warnings[0]

    # tokenizer がハッシュでなければ, 書き出し直す警告
    found, warnings = pretrained_findings(
        DatasetOutline({}, target=PretrainedRef(model="openai/whisper-tiny")),
        speech_spec({"model_name": "openai/whisper-tiny", "revision": HASH_A})
    )
    assert found == []
    assert warnings[0].startswith(
        "正解の文の tokenizer はリビジョンの記録が無いので、whisper の重みと"
    )
    assert "tokenizer の revision をコミットのハッシュにして" in warnings[0]

    # 入力の前処理と正解の tokenizer が別のモデルか別のハッシュなら, 逆向き
    # の直し方を並べずに 1 件の案内にする
    for model, revision in (("openai/whisper-small", HASH_A),
                            ("openai/whisper-tiny", HASH_B)):
        other = DatasetOutline(
            {"input_features": PretrainedRef(model=model, revision=revision)},
            target=WHISPER
        )
        found, warnings = pretrained_findings(other, speech_spec({
            "model_name": model, "revision": revision
        }))
        assert len(found) == 1 and warnings == []
        assert found[0]["message"] == (
            f"入力 input_features の前処理 ({model} {revision}) と正解の文の "
            f"tokenizer (openai/whisper-tiny {HASH_A}) が別のモデルかリビジョン"
            "なので、whisper をどちらにも合わせられません。データの分析の段階"
            "で、2 つを同じモデルの同じリビジョンにしてデータセットを書き出し"
            "直してください。"
        )

    # 件ごとの長さ lengths が先にあっても, 文を出すノードと比べる
    spec = speech_spec({"model_name": "openai/whisper-small",
                        "revision": HASH_A})
    spec["nodes"]["size"] = {"unit": "op.Mean", "params": {"dim": 1},
                             "inputs": "decoder_input_ids"}
    spec["outputs"] = {"lengths": "size", "logits": "whisper:logits"}
    found, _ = pretrained_findings(target, spec)
    assert [item["id"] for item in found] == ["nodes.whisper.model_name"]

    # 最初の出力を出すノードが学習済みの重みでないか, 重みを読まなければ比べ
    # ない
    spec = speech_spec({"model_name": "other"})
    spec["nodes"]["head"] = {
        "unit": "nn.Linear", "params": {"in_features": 51865,
                                        "out_features": 10},
        "inputs": "whisper:logits"
    }
    spec["outputs"] = {"logits": "head"}
    assert pretrained_findings(target, spec) == ([], [])
    spec = speech_spec({"model_name": "other", "pretrained": False})
    assert pretrained_findings(target, spec) == ([], [])
    assert pretrained_findings(target, {**spec, "outputs": {}}) == ([], [])


def test_form_findings(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    正解が文のデータセットでは最初の出力の最後の次元を語彙の数と, 時間の
    区間のデータセットではクラスの数と比べ, 受け渡しの部品の組があれば
    次元の数を 1 件あたりの出力の形と比べることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        形の推定の差し替え (学習済みのモデルの設定を読むのにネットワークが
        要るため)

    Returns
    ----------
    None
    """
    shapes: list[Any] = []

    def inferred(spec: Any) -> dict[str, Any]:
        value = shapes[0]
        result = {"outputs": {"logits": value}, "nodes": {}, "issues": [],
                  "estimated_only": False, "params": None}
        return result

    monkeypatch.setattr(project_module, "inferred_shapes", inferred)
    text = DatasetOutline({}, target=WHISPER, target_kind="text",
                          outputs=51865)
    assembly = project_module.AssemblyParts(
        output_part="text", method_part="based", shape="sequence",
        width="vocabulary"
    )
    spec = speech_spec({"model_name": "openai/whisper-tiny"})
    form_findings = project_module.form_findings

    # 合えば何も無い
    shapes[:] = [{"kind": "tensor", "shape": [4, 16, 51865]}]
    assert form_findings(text, assembly, spec) == ([], [])

    # 語彙の数が違えば合わない所
    shapes[:] = [{"kind": "tensor", "shape": [4, 16, 384]}]
    found, notes = form_findings(text, assembly, spec)
    assert found == [{
        "level": "error", "id": "outputs.logits",
        "message": "出力 logits の最後の次元 (語彙の数) を 51865 にして"
        "ください (今は 384)。正解の文は openai/whisper-tiny の tokenizer で"
        "番号にしてあり、語彙は 51865 個です。"
    }]
    assert notes == []

    # 次元の数が 1 件あたりの出力の形と違えば, 語彙の数より先に
    shapes[:] = [{"kind": "tensor", "shape": [4, 51865]}]
    found, _ = form_findings(text, assembly, spec)
    assert found[0]["message"] == (
        "1 件あたりの出力の形は並びなので、出力 logits を件数の次元を含めて"
        " 3 次元の形にしてください (今は [4, 51865])。"
    )

    # 部品の組が無くても, 正解が文なら語彙の数を比べる
    shapes[:] = [{"kind": "tensor", "shape": [4, 16, 384]}]
    found, _ = form_findings(text, None, spec)
    assert [item["id"] for item in found] == ["outputs.logits"]

    # 推定できなければ止めずに通知
    shapes[:] = [{"error": "設定を読めません"}]
    found, notes = form_findings(text, assembly, spec)
    assert found == []
    assert notes == ["出力 logits の形を推定できないので、次元の数と語彙の数"
                     "は確認していません: 設定を読めません"]

    # 件ごとの長さ lengths が先にあっても, 文の出力を比べる
    shapes[:] = [{"kind": "tensor", "shape": [4, 16, 384]}]
    found, _ = form_findings(text, assembly, {
        **spec, "outputs": {"lengths": "whisper:logits",
                            "logits": "whisper:logits"}
    })
    assert [item["id"] for item in found] == ["outputs.logits"]

    # 正解が文なのに語彙の数を読めなければ, 確かめていないことを知らせる
    shapes[:] = [{"kind": "tensor", "shape": [4, 16, 384]}]
    found, notes = form_findings(
        DatasetOutline({}, target_kind="text"), None, spec
    )
    assert found == []
    assert notes == ["データセットから語彙の数を読めないため、出力 logits の"
                     "最後の次元の大きさは確認していません。"]

    # 時間の区間は最後の次元を区間のラベルの数と比べる (刻みの数は比べない)
    segments = DatasetOutline({}, target_kind="segments", outputs=3)
    frames = project_module.AssemblyParts(
        output_part="segments", method_part="based", shape="sequence",
        width="classes"
    )
    shapes[:] = [{"kind": "tensor", "shape": [4, 499, 3]}]
    assert form_findings(segments, frames, spec) == ([], [])
    shapes[:] = [{"kind": "tensor", "shape": [4, 499, 2]}]
    found, notes = form_findings(segments, frames, spec)
    assert found == [{
        "level": "error", "id": "outputs.logits",
        "message": "出力 logits の最後の次元 (クラスの数) を 3 にしてください"
        " (今は 2)。正解の区間のラベルは 3 種類です。"
    }]
    assert notes == []
    shapes[:] = [{"error": "設定を読めません"}]
    assert form_findings(segments, frames, spec)[1] == [
        "出力 logits の形を推定できないので、次元の数とクラスの数は確認して"
        "いません: 設定を読めません"
    ]
    shapes[:] = [{"kind": "tensor", "shape": [4, 499, 2]}]
    found, notes = form_findings(
        DatasetOutline({}, target_kind="segments"), frames, spec
    )
    assert found == []
    assert notes == ["データセットからクラスの数を読めないため、出力 logits の"
                     "最後の次元の大きさは確認していません。"]

    # 正解が文でなく部品の組も無ければ, 形を推定しない
    shapes[:] = []
    assert form_findings(DatasetOutline({}, outputs=10), None, spec) == (
        [], []
    )
    assert form_findings(text, assembly, {**spec, "outputs": {}}) == ([], [])


def test_assembly_parts() -> None:
    """
    受け渡しの部品の組を読み, 型 assembly でない受け渡しと崩れた値は
    無しにすることを確かめる関数

    Returns
    ----------
    None
    """
    parts = project_module.assembly_parts({"assembly": {
        "output_part": "text", "method_part": "based", "shape": "sequence",
        "width": "vocabulary"
    }})
    assert parts is not None and parts.model_dump() == {
        "output_part": "text", "method_part": "based", "shape": "sequence",
        "width": "vocabulary"
    }
    parts = project_module.assembly_parts({"assembly": {
        "output_part": "text", "shape": 3
    }})
    assert parts is not None and parts.shape is None
    for stages in ({}, {"assembly": None}, {"assembly": {"shape": "vector"}},
                   None):
        assert project_module.assembly_parts(stages) is None


class SpeechQuest(StubQuest):
    # 型 assembly の文を出す問題の ML-Quest (受け渡しの model.example と
    # assembly は, ML-Quest が書く形のとおりに作る)

    def skeleton_type(self, problem: Any) -> str:
        # 部品の組で書き出す型
        return "assembly"

    def model_contract(
        self, problem: Any, decoding: Any = None
    ) -> dict[str, Any]:
        """
        型 assembly の文の出力の部品の約束を返す関数

        Parameters
        ----------
        problem: Any
            問題の設定 (使わない)
        decoding: Any = None
            文の戻し方 (使わない. 1 語ずつ生成する約束を返す)

        Returns
        ----------
        contract: dict[str, Any]
            名前を問わないデータセットの入力と decoder_input_ids, 1 件の形が
            並びで最後の大きさが語彙の数の出力と, 無くてもよい lengths
        """
        def entry(name: Any, text: str, **more: Any) -> dict[str, Any]:
            item = {"name": name, "dtype": None, "width": None, "size": None,
                    "label": None, "text": text, "offset": 0,
                    "optional": False, **more}
            return item

        contract = {
            "skeleton": "assembly",
            "inputs": [entry(None, "データセットの入力 (音声の特徴など)"),
                       entry("decoder_input_ids", "教師の並び",
                             dtype="int64")],
            "outputs": [
                entry(None, "次の番号の語彙ごとのロジット",
                      width="vocabulary", label="語彙の数",
                      shape="sequence", aligned=False),
                entry("lengths", "件ごとの有効な出力の長さ", optional=True,
                      shape="vector", aligned=False),
            ],
            "extra_outputs": False, "frame": "generate", "form": "text",
            "per_item": "(並びの長さ, 語彙の数)", "procedure": "greedy",
        }

        return contract


def test_project_save_speech(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正解が文の問題で, 受け渡しが勧める pretrained_speech_to_text を返し,
    データセットの前処理と tokenizer で名前とリビジョンを埋めた例をその
    まま保存でき, 名前か語彙の数が違えば止めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest, ML-EDA と形の推定の差し替え

    Returns
    ----------
    None
    """
    # 受け渡しは ML-Quest が書く形のとおりに手で作る (型 assembly の文の出力)
    project = make_project_dir(tmp_path / "proj").resolve()
    problem = tmp_path / "store" / "speech.yaml"
    problem.parent.mkdir()
    problem.write_text("name: speech\n")
    dataset = project / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    spec_path = project / "models" / "model.yaml"
    record = {
        "model": {"project_model_spec": str(spec_path),
                  "example": "pretrained_speech_to_text"},
        "data": {"project_dataset": str(dataset)},
        "project": {"path": str(project)},
        "assembly": {"output_part": "text", "method_part": "based",
                     "shape": "sequence", "width": "vocabulary"},
    }
    monkeypatch.setitem(sys.modules, "ml_quest", SpeechQuest(record))

    # データセットは ML-EDA の音声と正解の文の組の説明
    info = {
        "inputs": [{"name": "input_features", "shape": [None, 80, 3000],
                    "dtype": "float32",
                    "feature_extractor": WHISPER.model_dump()}],
        "task": None, "target": "text", "classes": None,
        "target_kind": "text", "target_tokenizer": WHISPER.model_dump(),
        "outputs": 51865,
    }
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=lambda path: info)
    )
    shape = [4, 16, 51865]

    def inferred(spec: Any) -> dict[str, Any]:
        result = {"outputs": {"logits": {"kind": "tensor", "shape": shape}},
                  "nodes": {}, "issues": [], "estimated_only": False,
                  "params": None}
        return result

    monkeypatch.setattr(project_module, "inferred_shapes", inferred)

    # 勧める例と部品の組が保存先に付き, データセットは tokenizer も返す
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "pretrained_speech_to_text"
    assert response.json()["assembly"] == record["assembly"]
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["target_kind"] == "text"
    assert response.json()["target_tokenizer"] == WHISPER.model_dump()
    assert response.json()["outputs"] == 51865

    # 名前とリビジョンを埋めた例はそのまま保存できる (語彙の数の出力は
    # 約束の大きさの比べで通知を出さない)
    filled = speech_spec({"model_name": "openai/whisper-tiny",
                          "revision": HASH_A})
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": filled}
    )
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []
    assert not any("語彙の数" in note for note in response.json()["notes"])
    assert spec_path.is_file()

    # 文を出すノードの名前が tokenizer と違えば止める
    response = client.put("/api/project/model", json={
        "path": str(problem), "overwrite": True,
        "spec": speech_spec({"model_name": "openai/whisper-small",
                             "revision": HASH_A})
    })
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["kind"] == "pretrained"

    # 語彙の数が違えば, 形の合わない所で止める
    shape[:] = [4, 16, 384]
    response = client.put("/api/project/model", json={
        "path": str(problem), "overwrite": True, "spec": filled
    })
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "dataset"
    assert [item["id"] for item in detail["findings"]] == ["outputs.logits"]
    assert "語彙の数" in detail["findings"][0]["message"]


class CtcQuest(SpeechQuest):
    # CTC の文字起こしの ML-Quest. 戻し方の読み方とテンプレートの替え方は本物の
    # ML-Quest の関数を使い, 約束の関数が受けた戻し方を残す

    def __init__(self, record: dict[str, Any], quest: Any):
        super().__init__(record)
        self.recipe_decoding = quest.recipe_decoding
        self.recipe_model_example = quest.recipe_model_example
        self.decodings: list[Any] = []

    def model_contract(
        self, problem: Any, decoding: Any = None
    ) -> dict[str, Any]:
        """
        受けた戻し方を残し, CTC の文の約束 (教師の並びの無いもの) を返す
        関数

        Parameters
        ----------
        problem: Any
            問題の設定 (使わない)
        decoding: Any = None
            文の戻し方

        Returns
        ----------
        contract: dict[str, Any]
            名前を問わないデータセットの入力だけを受ける約束
        """
        self.decodings.append(decoding)
        contract = super().model_contract(problem, decoding)
        contract["inputs"] = contract["inputs"][:1]
        contract["procedure"] = None
        contract["decoding"] = decoding

        return contract

    def check_model_contract(
        self, problem: Any, spec: Any, widths: Any = None,
        decoding: Any = None
    ) -> list[dict[str, Any]]:
        """
        受けた戻し方を残し, 合わない所無しを返す関数

        Parameters
        ----------
        problem: Any
            問題の設定 (使わない)
        spec: Any
            定義 (使わない)
        widths: Any = None
            最後の大きさの数 (使わない)
        decoding: Any = None
            文の戻し方

        Returns
        ----------
        found: list[dict[str, Any]]
            空の並び
        """
        self.decodings.append(decoding)
        found: list[dict[str, Any]] = []

        return found


def test_project_save_ctc(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データセットのレシピの文の戻し方が ctc の文字起こしで, 勧めるテンプレートを
    CTC の例に替え, 約束の確認に戻し方を渡し, 特徴の抽出と正解の
    tokenizer にそろえた CTC の定義を保存できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest, ML-EDA と形の推定の差し替え

    Returns
    ----------
    None
    """
    # 戻し方の読み方とテンプレートの替え方は本物の ML-Quest のもの
    quest = pytest.importorskip("ml_quest")
    project = make_project_dir(tmp_path / "proj").resolve()
    problem = tmp_path / "store" / "speech.yaml"
    problem.parent.mkdir()
    problem.write_text("name: speech\n")
    dataset = project / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "recipe.yaml").write_text(yaml.safe_dump({
        "target_steps": [{"op": "pretrained_tokenizer",
                          "state": {"decoding": "ctc", "blank": 0}}]
    }))
    spec_path = project / "models" / "model.yaml"
    record = {
        "model": {"project_model_spec": str(spec_path),
                  "example": "pretrained_speech_to_text"},
        "data": {"project_dataset": str(dataset)},
        "project": {"path": str(project)},
        "assembly": {"output_part": "text", "method_part": "based",
                     "shape": "sequence", "width": "vocabulary"},
    }
    stub = CtcQuest(record, quest)
    monkeypatch.setitem(sys.modules, "ml_quest", stub)

    # データセットは ML-EDA の波形と正解の文の組の説明 (同じ CTC のモデル)
    wav2vec = {"model": "facebook/wav2vec2-base-960h", "revision": HASH_A}
    info = {
        "inputs": [{"name": "input_values", "shape": [None, 80000],
                    "dtype": "float32", "feature_extractor": wav2vec}],
        "task": None, "target": "text", "classes": None,
        "target_kind": "text", "target_tokenizer": wav2vec, "outputs": 32,
    }
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=lambda path: info)
    )

    def inferred(spec: Any) -> dict[str, Any]:
        result = {"outputs": {"logits": {"kind": "tensor",
                                         "shape": [4, 249, 32]}},
                  "nodes": {}, "issues": [], "estimated_only": False,
                  "params": None}
        return result

    monkeypatch.setattr(project_module, "inferred_shapes", inferred)

    # 勧めるテンプレートは CTC の例 (今の ML-ModelControl の同梱の例にある名前)
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "pretrained_speech_to_text_ctc"

    # そろえた CTC の定義は保存でき, 約束の 2 つの関数は ctc を受ける
    spec = {
        "format_version": 1,
        "inputs": {"input_values": {"shape": [4, 80000]}},
        "nodes": {"wav2vec": {
            "unit": "hf.AutoModelForCTC", "params": dict(
                model_name=wav2vec["model"], revision=HASH_A
            ),
            "inputs": {"input_values": "input_values"},
        }},
        "outputs": {"logits": "wav2vec:logits"},
    }
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": spec}
    )
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []
    assert spec_path.is_file()
    assert stub.decodings == ["ctc", "ctc"]


def test_project_save_segments(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音声の中の時間の区間の問題で, 勧めるテンプレートが pretrained_audio_segments に
    なり, 頭の出力をクラスの数にした定義が約束の確認を通って保存でき, クラス
    の数が違えば止まることを確かめる関数

    問題の設定, データセットの書き出し, 約束は本物の ML-Quest と ML-EDA を
    使う. データセットは特徴の抽出の代わりに波形の長さをそろえる手順で
    書き出し, 学習済みのモデルを読まない (ネットワークに出ない)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        形の推定の差し替え (学習済みのモデルの設定を読むのにネットワークが
        要るため)

    Returns
    ----------
    None
    """
    # 1 秒の無音の WAV 12 件と, 3 種類のラベルの区間の表
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    folder = tmp_path / "sounds"
    folder.mkdir()
    labels = ["birds", "speech", "music"]
    lines = ["file_name,start,end,label"]
    for number in range(12):
        with wave.open(str(folder / f"{number}.wav"), "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(16000)
            sound.writeframes(b"\x00\x00" * 16000)
        lines.append(f"{number}.wav,0.2,0.6,{labels[number % 3]}")
    (folder / "segments.csv").write_text("\n".join(lines) + "\n")

    # 問題の設定の段階: 区間を出す問題を書き出して記録
    part = quest.PART
    problem = quest.example_problem(
        quest.find_example("scratch", "predict", "classification")
    )
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    for key, value in [
        ("information.columns", columns),
        (f"{part}.target.kind", "segments"), (f"{part}.output", "segments"),
        (f"{part}.target.column", "segments"),
        ("information.known",
         [name for name in columns if name != "segments"]),
        ("information.forbidden", []), (f"{part}.method", "partial"),
        (f"{part}.evaluation.metric", "segment_error"),
    ]:
        problem = quest.answer(problem, key, value)
    problem = quest.attach_data(problem, str(folder),
                                copy_to=str(tmp_path / "copies"))
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    problem = quest.record_project(problem, project)
    path = tmp_path / "store" / "segments.yaml"
    quest.save_problem(problem, path)

    # データの分析の段階: 下書きの区間の正解の手順で書き出す (長さは特徴の
    # 抽出の代わりに波形の長さをそろえる手順で 1 秒に)
    start = quest.recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["target_steps"] == [{"op": "segment_frames"}]
    recipe["item_steps"] = [{"op": "fix_length", "seconds": 1.0,
                             "align": "start"}]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    eda.export_dataset(data, recipe, Path(problem["project"]["dataset"]))

    # 勧めるテンプレートは時間の区間の例で, 部品の組は刻みごとのクラスの並び
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "pretrained_audio_segments"
    assert response.json()["assembly"]["width"] == "classes"
    response = client.post("/api/dataset/inputs", json={
        "path": problem["project"]["dataset"], "problem": str(path)
    })
    assert response.status_code == 200, response.text
    info = response.json()
    assert info["target_kind"] == "segments"
    assert info["classes"] == ["birds", "music", "speech"]
    assert info["outputs"] == 3

    # 形の推定は, 頭の out_features を最後の次元にした (件数, 刻み, クラス)
    def inferred(spec: Any) -> dict[str, Any]:
        width = spec["nodes"]["head"]["params"]["out_features"]
        result = {"outputs": {"logits": {"kind": "tensor",
                                         "shape": [4, 49, width]}},
                  "nodes": {}, "issues": [], "estimated_only": False,
                  "params": None}
        return result

    monkeypatch.setattr(project_module, "inferred_shapes", inferred)

    # 例のままの頭 (2 クラス) は, データセットのクラスの数で止まる
    spec = load_example("pretrained_audio_segments")
    response = client.put("/api/project/model",
                          json={"path": str(path), "spec": spec})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "dataset"
    assert [item["message"] for item in detail["findings"]] == [
        "出力 logits の最後の次元 (クラスの数) を 3 にしてください (今は 2)。"
        "正解の区間のラベルは 3 種類です。"
    ]

    # 頭をクラスの数にすると, 本物の ML-Quest の約束の確認を通って保存できる
    spec["nodes"]["head"]["params"]["out_features"] = 3
    response = client.put("/api/project/model",
                          json={"path": str(path), "spec": spec})
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
    assert (project / "models" / "model.yaml").is_file()


def test_audio_form_findings() -> None:
    """
    正解が音声のデータセットでは, 最初の出力の 2 番目の次元をチャンネル数
    と, 最後の次元を入力の標本の数と比べ, 合わなければ直し方を出すことを
    確かめる関数 (形の推定は本物の ML-ModelControl)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ノイズ除去の部品の組 (並び. チャンネル数を幅にする)
    outline = DatasetOutline({}, target_kind="audio", outputs=1)
    assembly = project_module.AssemblyParts(
        output_part="denoise", method_part="scratch", shape="sequence",
        width="channels"
    )
    form_findings = project_module.form_findings

    # 同梱の例のままなら, 入力と同じ (件数, 1, 16000) で合う
    spec = load_example("denoise_audio")
    assert form_findings(outline, assembly, spec) == ([], [])

    # 頭の出すチャンネル数が違えば, 2 番目の次元を直すよう伝える
    two = copy.deepcopy(spec)
    two["nodes"]["head"]["params"]["out_channels"] = 2
    two["nodes"]["add"] = {
        "unit": "op.Add", "inputs": {"xs": ["head", "head"]}
    }
    found, notes = form_findings(outline, assembly, two)
    assert notes == []
    assert [item["message"] for item in found] == [
        "出力 denoised の 2 番目の次元 (チャンネル数) を 1 にしてください "
        "(今は 2)。正解の音声は入力と同じ形にそろえてあり、1 チャンネルです。"
    ]

    # 長さを半分にする畳み込みは, 標本の数を直すよう伝える
    short = copy.deepcopy(spec)
    short["nodes"]["head"]["params"].update({"kernel_size": 2, "stride": 2})
    short["nodes"]["add"] = {"unit": "op.Add",
                             "inputs": {"xs": ["head", "head"]}}
    found, _ = form_findings(outline, assembly, short)
    assert [item["message"] for item in found] == [
        "出力 denoised の最後の次元 (標本の数) を入力と同じ 16000 にして"
        "ください (今は 8000)。正解の音声は入力と同じ長さにそろえてあります。"
        "長さを変える部品 (stride のある畳み込みなど) を見直してください。"
    ]

    # チャンネル数を読めなければ, 確かめなかったと通知する
    unread = DatasetOutline({}, target_kind="audio", outputs=None)
    found, notes = form_findings(unread, None, spec)
    assert found == []
    assert notes == [
        "データセットからチャンネル数を読めないため、出力 denoised の 2 番目"
        "の次元の大きさは確認していません。"
    ]


def test_project_save_denoise(client: TestClient, tmp_path: Path) -> None:
    """
    音声からノイズを除く問題で, 勧めるテンプレートが denoise_audio になり, 例の
    まま約束の確認を通って保存でき, チャンネル数が違えば止まることを
    確かめる関数

    問題の設定, データセットの書き出し, 約束は本物の ML-Quest と ML-EDA を
    使い, 形の推定は本物の ML-ModelControl で行う (ネットワークに出ない)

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
    # ノイズの入った 0.5 秒の WAV を noisy/ に, 正解を clean/ に 12 組と,
    # 正解の表 metadata.csv
    quest = pytest.importorskip("ml_quest")
    eda = pytest.importorskip("ml_eda")
    folder = tmp_path / "sounds"
    for name in ("noisy", "clean"):
        (folder / name).mkdir(parents=True)
    lines = ["file_name,clean"]
    for number in range(12):
        for name in ("noisy", "clean"):
            with wave.open(str(folder / name / f"{number}.wav"),
                           "wb") as sound:
                sound.setnchannels(1)
                sound.setsampwidth(2)
                sound.setframerate(16000)
                sound.writeframes(b"\x00\x00" * 8000)
        lines.append(f"noisy/{number}.wav,clean/{number}.wav")
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n")

    # 問題の設定の段階: ノイズを除く問題を書き出して記録
    part = quest.PART
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    problem = quest.example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{part}.target.kind", "audio"), (f"{part}.output", "audio"),
    ]:
        problem = quest.answer(problem, key, value)
    problem = quest.attach_data(problem, str(folder),
                                copy_to=str(tmp_path / "copies"))
    for key, value in [
        (f"{part}.target.column", "clean"),
        ("information.known", [name for name in columns if name != "clean"]),
        ("information.forbidden", []), (f"{part}.method", "scratch"),
        (f"{part}.evaluation.metric", "si_sdr"),
    ]:
        problem = quest.answer(problem, key, value)
    project = tmp_path / "proj"
    quest.make_project(problem, project)
    problem = quest.record_project(problem, project)
    path = tmp_path / "store" / "denoise.yaml"
    quest.save_problem(problem, path)

    # データの分析の段階: 下書きのレシピのまま (16 kHz, 1 チャンネル, 4 秒)
    # 書き出す
    start = quest.recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["target_steps"] == [{"op": "align_audio"}]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    eda.export_dataset(data, recipe, Path(problem["project"]["dataset"]))

    # 勧めるテンプレートはノイズ除去の例で, 部品の組はチャンネル数を幅にした並び
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "denoise_audio"
    assert response.json()["assembly"]["width"] == "channels"
    response = client.post("/api/dataset/inputs", json={
        "path": problem["project"]["dataset"], "problem": str(path)
    })
    assert response.status_code == 200, response.text
    info = response.json()
    assert info["target_kind"] == "audio"
    assert info["outputs"] == 1
    assert info["inputs"][0]["shape"][1:] == [1, 64000]

    # テンプレートの入力の名前はデータセットの入力と同じ x (違うと, 画面は入力を
    # 入れ直さず, データセットと形が合わないとして保存を止める). 画面が
    # 「入力と出力を作る」で入れる形にすると, 約束の確認を通って保存できる
    spec = load_example("denoise_audio")
    assert list(spec["inputs"]) == [item["name"] for item in info["inputs"]]
    spec["inputs"]["x"]["shape"] = info["inputs"][0]["shape"]
    response = client.put("/api/project/model",
                          json={"path": str(path), "spec": spec})
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
    assert (project / "models" / "model.yaml").is_file()

    # 2 チャンネルを出す頭は, データセットのチャンネル数で止まる
    spec["nodes"]["head"]["params"]["out_channels"] = 2
    spec["nodes"]["add"] = {"unit": "op.Add",
                            "inputs": {"xs": ["head", "head"]}}
    response = client.put("/api/project/model", json={
        "path": str(path), "spec": spec, "overwrite": True
    })
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "dataset"
    assert [item["message"] for item in detail["findings"]] == [
        "出力 denoised の 2 番目の次元 (チャンネル数) を 1 にしてください "
        "(今は 2)。正解の音声は入力と同じ形にそろえてあり、1 チャンネルです。"
    ]


# 文を出す課題の受け渡しの例の名前, 定義, データセットの入力, 正解の文の
# tokenizer, 語彙の数 (翻訳は文から文, 画像の説明文は画像から文)
SEQ2SEQ_CASES = [
    pytest.param(
        "pretrained_text_to_text",
        {
            "input_ids": {"shape": [4, 16], "dtype": "int64"},
            "attention_mask": {"shape": [4, 16], "dtype": "int64",
                               "fill": "ones"},
            "decoder_input_ids": {"shape": [4, 16], "dtype": "int64"},
        },
        "hf.AutoModelForSeq2SeqLM",
        [{"name": "input_ids", "shape": [None, 16], "dtype": "int64",
          "row": 0, "tokenizer": OPUS.model_dump()},
         {"name": "attention_mask", "shape": [None, 16], "dtype": "int64",
          "row": 1}],
        OPUS, 60716, id="translation"
    ),
    pytest.param(
        "pretrained_image_to_text",
        {
            "pixel_values": {"shape": [4, 3, 224, 224]},
            "decoder_input_ids": {"shape": [4, 16], "dtype": "int64"},
        },
        "hf.AutoModelForImageTextToText",
        [{"name": "pixel_values", "shape": [None, 3, 224, 224],
          "dtype": "float32", "image_processor": VIT_GPT2.model_dump()}],
        VIT_GPT2, 50257, id="caption"
    ),
]


def seq2seq_spec(
    inputs: dict[str, Any], unit: str, params: dict[str, Any]
) -> dict[str, Any]:
    """
    データセットの入力と教師の並びから, 学習済みのモデルで次の番号のロジットを
    出す定義 (同梱の例 pretrained_text_to_text と pretrained_image_to_text
    と同じ形) を作る関数

    Parameters
    ----------
    inputs: dict[str, Any]
        定義の入力 (全てを文を出すノードに同じ名前でつなぐ)
    unit: str
        文を出すノードの部品
    params: dict[str, Any]
        文を出すノード model の引数

    Returns
    ----------
    spec: dict[str, Any]
        定義 (出力 logits)
    """
    spec = {
        "format_version": 1, "inputs": inputs,
        "nodes": {"model": {
            "unit": unit, "params": params,
            "inputs": {name: name for name in inputs}
        }},
        "outputs": {"logits": "model:logits"}
    }

    return spec


@pytest.mark.parametrize(
    ("example", "inputs", "unit", "dataset_inputs", "source", "vocabulary"),
    SEQ2SEQ_CASES
)
def test_project_save_seq2seq(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    example: str, inputs: dict[str, Any], unit: str,
    dataset_inputs: list[dict[str, Any]], source: PretrainedRef,
    vocabulary: int
) -> None:
    """
    翻訳と画像の説明文の問題で, 受け渡しが勧める例を返し, 入力の前処理と
    正解の文の tokenizer が同じノードに集まる定義を名前とリビジョンが
    そろえばそのまま保存でき, 食い違えば止めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-Quest, ML-EDA と形の推定の差し替え
    example: str
        受け渡しが勧める例の名前
    inputs: dict[str, Any]
        定義の入力
    unit: str
        文を出すノードの部品
    dataset_inputs: list[dict[str, Any]]
        ML-EDA の model_inputs の入力
    source: PretrainedRef
        入力の前処理と正解の文の tokenizer のモデル
    vocabulary: int
        正解の文の語彙の数

    Returns
    ----------
    None
    """
    # 勧める例は今の ML-ModelControl の同梱の例にある
    assert example in project_module.example_names()

    # 受け渡しは ML-Quest が書く形のとおりに手で作る (型 assembly の文の出力)
    project = make_project_dir(tmp_path / "proj").resolve()
    problem = tmp_path / "store" / "seq2seq.yaml"
    problem.parent.mkdir()
    problem.write_text("name: seq2seq\n")
    dataset = project / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    spec_path = project / "models" / "model.yaml"
    record = {
        "model": {"project_model_spec": str(spec_path), "example": example},
        "data": {"project_dataset": str(dataset)},
        "project": {"path": str(project)},
        "assembly": {"output_part": "text", "method_part": "based",
                     "shape": "sequence", "width": "vocabulary"},
    }
    monkeypatch.setitem(sys.modules, "ml_quest", SpeechQuest(record))

    # データセットは ML-EDA の入力と正解の文の組の説明
    info = {
        "inputs": dataset_inputs, "task": None, "target": "text",
        "classes": None, "target_kind": "text",
        "target_tokenizer": source.model_dump(), "outputs": vocabulary,
    }
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=lambda path: info)
    )

    def inferred(spec: Any) -> dict[str, Any]:
        result = {"outputs": {"logits": {"kind": "tensor",
                                         "shape": [4, 16, vocabulary]}},
                  "nodes": {}, "issues": [], "estimated_only": False,
                  "params": None}
        return result

    monkeypatch.setattr(project_module, "inferred_shapes", inferred)

    # 勧める例が保存先に付き, データセットは入力の前処理も返す
    response = client.post(
        "/api/project/target", json={"path": str(problem)}
    )
    assert response.status_code == 200, response.text
    assert response.json()["example"] == example
    response = client.post(
        "/api/dataset/inputs", json={"path": str(dataset)}
    )
    assert response.status_code == 200, response.text
    first = response.json()["inputs"][0]
    key = "tokenizer" if "tokenizer" in dataset_inputs[0] else (
        "image_processor"
    )
    assert first[key] == source.model_dump()
    assert response.json()["target_tokenizer"] == source.model_dump()

    # 入力の前処理と正解の tokenizer にそろえた定義はそのまま保存できる
    filled = seq2seq_spec(inputs, unit, {"model_name": source.model,
                                         "revision": source.revision})
    response = client.put(
        "/api/project/model", json={"path": str(problem), "spec": filled}
    )
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []
    assert spec_path.is_file()

    # 文を出すノードの名前が前処理と違えば止める (入力の前処理と比べ済み
    # なので, 正解の tokenizer では同じことを 2 度言わない)
    response = client.put("/api/project/model", json={
        "path": str(problem), "overwrite": True,
        "spec": seq2seq_spec(inputs, unit, {"model_name": "other/model",
                                            "revision": source.revision})
    })
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "pretrained"
    assert [item["id"] for item in detail["findings"]] == [
        "nodes.model.model_name"
    ]
    assert detail["findings"][0]["message"].startswith(
        f"入力 {dataset_inputs[0]['name']} は"
    )

    # 入力の前処理と正解の tokenizer が食い違うデータセットは, 1 件の案内
    # で止める
    info["target_tokenizer"] = {"model": "other/model",
                                "revision": source.revision}
    response = client.put("/api/project/model", json={
        "path": str(problem), "overwrite": True, "spec": filled
    })
    assert response.status_code == 409, response.text
    findings = response.json()["detail"]["findings"]
    assert len(findings) == 1
    assert "別のモデルかリビジョンなので" in findings[0]["message"]
