import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from ml_modelcontrol import clear_pretrained_cache, get_unit, pretrained
from ml_modelcontrol import model as model_module

from ml_createarchitecture import api as api_module
from ml_createarchitecture.app import cookie_name, create_api, create_app

# 全結合と ReLU の小さなモデルの定義
SPEC = {
    "format_version": 1,
    "name": "mlp",
    "inputs": {"x": {"shape": [4, 3]}},
    "nodes": {
        "fc": {
            "unit": "nn.Linear",
            "params": {"in_features": 3, "out_features": 2},
            "inputs": "x",
            "ui": {"x": 100, "y": 40}
        },
        "act": {"unit": "nn.ReLU", "inputs": "fc"}
    },
    "outputs": {"y": "act"}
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
        data_dir=tmp_path, token="secret", allowed_hosts=["testserver"]
    )
    client = TestClient(app)
    client.get("/api/auth?token=secret", follow_redirects=False)

    return client


def test_missing_library_shows_how_this_app_installs_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    入れていないライブラリの部品の理由に, 部品の一覧でも定義のエラーでも,
    このアプリの入れ方を出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        pytest の変更を元に戻す仕組み

    Returns
    ----------
    None
    """
    # ML-ModelControl の理由は, ML-ModelControl だけを使う場合の入れ方
    unit = get_unit("nn.ReLU")
    monkeypatch.setattr(unit, "available", False)
    monkeypatch.setattr(
        unit, "reason",
        "timm がインストールされていません (pip install -e \".[timm]\")。"
    )
    shown = (
        "timm がインストールされていません "
        "(make setup EXTRAS=\"project timm\")。"
    )

    # 部品の一覧
    units = {item["name"]: item for item in client.get("/api/units").json()}
    assert units["nn.ReLU"]["reason"] == shown
    assert units["nn.Linear"]["reason"] == ""

    # 定義のエラーと, 図のノードのエラー
    result = client.post("/api/check", json={"spec": SPEC}).json()
    messages = [issue["message"] for issue in result["issues"]]
    assert messages == [f"部品 nn.ReLU は使えません: {shown}"]
    assert result["nodes"]["act"]["error"] == messages[0]


def test_info_home_is_the_real_server_home(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    /api/info が, リンクを通るホームでも実パスで返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv("HOME", str(link))
    assert client.get("/api/info").json() == {"home": str(real.resolve())}


def test_names_are_read_from_libraries(client: TestClient) -> None:
    """
    /api/names が, ML-Quest のタスクの名前, ML-EDA の項目の種類とデータの
    種類とレシピの手順の名前, ML-ModelControl のライセンスの分類とテンプレートの引数の名前, ML-Found の実験の
    状態の名前をそのまま返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    from ml_eda import ENTRY_KIND_NAMES, KIND_NAMES, STEP_NAMES
    from ml_found.experiment import RUN_STATUS_NAMES, UNKNOWN_RUN_STATUS_NAME
    from ml_modelcontrol import ARG_NAMES, LICENSE_STATUS_NAMES
    from ml_quest import TASK_NAMES

    names = client.get("/api/names").json()
    assert names == {
        "tasks": TASK_NAMES, "entries": ENTRY_KIND_NAMES,
        "kinds": KIND_NAMES, "steps": STEP_NAMES,
        "licenses": LICENSE_STATUS_NAMES,
        "states": {**RUN_STATUS_NAMES, "unknown": UNKNOWN_RUN_STATUS_NAME},
        "args": ARG_NAMES,
    }
    assert names["args"]["users"] == "学習用のユーザーの数"
    assert names["states"]["stopped"] == "中断"
    assert names["states"]["unknown"] == "未完了"
    assert names["licenses"]["unknown"] == "商用で使えるか分からない"
    assert names["tasks"]["forecasting"] == "時系列の予測"
    assert names["entries"]["capture"] == "多視点の撮影"
    assert names["kinds"]["reactions"] == "反応の表"
    assert names["steps"]["fix_length"] == "長さの統一"


def test_names_without_libraries(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-Quest と ML-EDA が入っていなければ, /api/names がその表を空で返す
    ことを確かめる関数 (ライセンスの分類の名前は, 必ず入る ML-ModelControl
    から読む)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        読み込みの差し替え

    Returns
    ----------
    None
    """
    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    names = client.get("/api/names").json()
    assert names["tasks"] == {}
    assert names["entries"] == {}
    assert names["kinds"] == {}
    assert names["steps"] == {}
    assert names["licenses"]["commercial"] == "商用で使える"
    assert names["states"]["completed"] == "完了"


def test_requires_token(tmp_path: Path) -> None:
    """
    トークンの無い API の呼び出しと, 別のサイトからの書き込みを拒否する
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # トークンが無い場合と違う場合は 401
    client = TestClient(create_app(
        data_dir=tmp_path, token="secret", allowed_hosts=["testserver"]
    ))
    assert client.get("/api/units").status_code == 401
    assert client.get("/api/auth?token=wrong").status_code == 401

    # 別の Origin からの書き込みは 403
    client.get("/api/auth?token=secret", follow_redirects=False)
    response = client.put(
        "/api/models/a", json={"spec": SPEC},
        headers={"origin": "http://evil.example"}
    )
    assert response.status_code == 403


def test_standalone_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単独の起動のアプリが確かめ, /api/auth, 画面の配信を持つことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        画面の保存場所の差し替え

    Returns
    ----------
    None
    """
    # ビルド済みの画面の代わり
    static_dir = (tmp_path / "static").resolve()
    (static_dir / "assets").mkdir(parents=True)
    (static_dir / "index.html").write_text("画面", encoding="utf-8")
    (static_dir / "assets" / "a.js").write_text("1", encoding="utf-8")
    monkeypatch.setattr("ml_createarchitecture.app.STATIC_DIR", static_dir)
    standalone = create_app(
        data_dir=tmp_path / "home", token="secret",
        allowed_hosts=["testserver"], modules=[]
    )
    client = TestClient(standalone)

    # 違うトークンは 401, 合うトークンは Cookie を置いて画面へ
    assert client.get("/api/auth?token=x").status_code == 401
    # GET でない /api/auth もトークンの確認の対象
    assert client.post("/api/auth?token=secret").status_code == 401
    assert client.get("/api/models").status_code == 401
    moved = client.get("/api/auth?token=secret", follow_redirects=False)
    assert moved.status_code == 303 and moved.headers["location"] == "/"
    assert cookie_name("secret") in moved.cookies
    assert client.get("/api/models").json() == []

    # ヘッダーのトークンでも呼べる
    header = TestClient(standalone).get(
        "/api/models", headers={"x-createarchitecture-token": "secret"}
    )
    assert header.status_code == 200

    # 別の Origin の書き込みは 403, 同じ Origin は受け付ける
    foreign = client.put(
        "/api/models/a", json={"spec": SPEC},
        headers={"origin": "http://evil.example"}
    )
    assert foreign.status_code == 403
    same = client.put(
        "/api/models/a", json={"spec": SPEC},
        headers={"origin": "http://testserver"}
    )
    assert same.status_code == 200, same.text
    assert (tmp_path / "home" / "models" / "a.yaml").is_file()

    # 別のホスト名は断る
    other = client.get("/api/models", headers={"host": "evil.example"})
    assert other.status_code == 400

    # 画面の配信と, 無い API と仕様の画面の 404 (ルートの仕様の画面も出さず,
    # 画面の中の移動先として index.html)
    assert client.get("/").text == "画面"
    assert client.get("/somewhere").text == "画面"
    assert client.get("/assets/a.js").text == "1"
    for path in ["/api", "/api/nothing", "/api/openapi.json", "/api/docs"]:
        assert client.get(path).status_code == 404, path
    # 頭だけの /api はエンドポイントの文, /api の下の知らないエンドポイントは
    # FastAPI の既定の文 (画面の errorText がエンドポイントのエラーと言い換える)
    assert client.get("/api").json()["detail"] == "API のエンドポイント /api が見つかりません。"
    assert client.get("/api/nothing").json()["detail"] == "Not Found"
    for path in ["/docs", "/openapi.json"]:
        assert client.get(path).text == "画面", path

    # HEAD も GET と同じく受け付け, 本体は返さない
    for path in ["/", "/somewhere", "/assets/a.js"]:
        head = client.head(path)
        assert head.status_code == 200 and head.content == b"", path

    # NUL の字や長すぎる名前のように調べられないパスも index.html
    for path in ["/a%00b", "/" + "a" * 300, "/a/" + "b" * 300 + "/c"]:
        assert client.get(path).text == "画面", path


def test_empty_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """
    空のトークンを渡した場合にランダムに作り, 開き方を表示することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え
    capsys: pytest.CaptureFixture[str]
        表示の取り込み

    Returns
    ----------
    None
    """
    monkeypatch.delenv("ML_CREATEARCHITECTURE_TOKEN", raising=False)
    standalone = create_app(
        data_dir=tmp_path, token="", allowed_hosts=["testserver"],
        modules=[]
    )
    token = standalone.state.token
    assert token
    assert f"/api/auth?token={token}" in capsys.readouterr().out

    # 空のトークンでは呼べず, 作ったトークンで呼べる
    client = TestClient(standalone)
    empty = client.get(
        "/api/models", headers={"x-createarchitecture-token": ""}
    )
    assert empty.status_code == 401
    made = client.get(
        "/api/models", headers={"x-createarchitecture-token": token}
    )
    assert made.json() == []


def test_create_api_mounted(tmp_path: Path) -> None:
    """
    API だけのアプリを別の頭の下に mount して, 部品の一覧, 確認, 定義の
    保存と読み込み, 問題の設定の一覧が動き, 確認を持たないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ML-Studio の代わりのアプリ (確認は ML-Studio が持つので, ここでは
    # 付けない)
    problems_dir = tmp_path / "shared" / "problems"
    shell = FastAPI()
    shell.mount(
        "/api/model",
        create_api(tmp_path / "home", problems_dir=problems_dir, modules=[])
    )
    client = TestClient(shell)

    # トークン無しで, 別の Origin からも呼べる (確認は ML-Studio の役目)
    names = {unit["name"] for unit in client.get("/api/model/units").json()}
    assert "nn.Linear" in names
    checked = client.post("/api/model/check", json={"spec": SPEC}).json()
    assert checked["ok"] and checked["params"] == 8
    saved = client.put(
        "/api/model/models/a", json={"spec": SPEC},
        headers={"origin": "http://other.example"}
    )
    assert saved.status_code == 200, saved.text
    assert (tmp_path / "home" / "models" / "a.yaml").is_file()
    listed = client.get("/api/model/models").json()
    assert [item["name"] for item in listed] == ["a"]

    # /auth も仕様の画面も持たない
    for path in ["/auth", "/openapi.json", "/docs", "/redoc"]:
        assert client.get(f"/api/model{path}").status_code == 404, path

    # 2 度呼んでもエラーにならず, 別の保存場所の別のアプリ
    again = TestClient(create_api(tmp_path / "other", modules=[]))
    assert again.get("/models").json() == []


def test_create_api_problems_dir(tmp_path: Path) -> None:
    """
    問題の設定の一覧が, create_api に渡した保存場所か, 渡さなければ
    ML_PATHFINDER_HOME の下を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 渡した問題の設定の保存場所に 1 つ置く (環境変数の保存場所とは別)
    quest = pytest.importorskip("ml_quest")
    problems_dir = tmp_path / "shared" / "problems"
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    problem["name"] = "試し"
    quest.save_problem(problem, problems_dir / "churn" / "problem.yaml")
    shell = FastAPI()
    shell.mount(
        "/api/model",
        create_api(tmp_path / "home", problems_dir=problems_dir, modules=[])
    )
    listed = TestClient(shell).get("/api/model/problems").json()
    assert listed["root"] == str(problems_dir.resolve())
    assert [item["name"] for item in listed["problems"]] == ["試し"]

    # problems_dir を渡さなければ ML_PATHFINDER_HOME の下の problems
    default = TestClient(create_api(tmp_path / "home", modules=[]))
    expected = (tmp_path / "pathfinder").resolve() / "problems"
    assert default.get("/problems").json()["root"] == str(expected)


def test_units_and_check(client: TestClient) -> None:
    """
    部品の一覧と, 定義の確認と形の推定を確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    # 部品の一覧に torch.nn の層と演算
    units = client.get("/api/units").json()
    names = {unit["name"] for unit in units}
    assert {"nn.Linear", "op.Add"} <= names

    # 正しい定義は形とパラメータ数と YAML
    result = client.post("/api/check", json={"spec": SPEC}).json()
    assert result["inferred"]
    assert result["issues"] == []
    assert result["nodes"]["fc"]["outputs"]["out"]["shape"] == [4, 2]
    assert result["params"] == 8
    assert "unit: nn.Linear" in result["yaml"]

    # エラーのあるノードがあっても, そこを除いた部分は形を推定
    broken = {**SPEC, "nodes": {**SPEC["nodes"], "act": {"unit": "nn.Nope"}}}
    result = client.post("/api/check", json={"spec": broken}).json()
    assert any(issue["code"] == "unknown_unit" for issue in result["issues"])
    assert result["inferred"] and not result["ok"]
    assert result["nodes"]["fc"]["outputs"]["out"]["shape"] == [4, 2]
    assert result["nodes"]["act"]["status"] == "error"

    # 読めない定義 (新しいバージョン) は YAML なし
    newer = {**SPEC, "format_version": 99}
    result = client.post("/api/check", json={"spec": newer}).json()
    assert result["issues"][0]["code"] == "invalid_spec"
    assert result["yaml"] == ""


def test_export(client: TestClient) -> None:
    """
    Python のコードの書き出しを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    # 正しい定義はコード, エラーのある定義は 400
    response = client.post(
        "/api/export", json={"spec": SPEC, "class_name": "Mlp"}
    )
    assert "class Mlp(nn.Module):" in response.json()["code"]
    broken = {**SPEC, "outputs": {}}
    assert client.post(
        "/api/export", json={"spec": broken}
    ).status_code == 400


def test_models_save_and_load(client: TestClient, tmp_path: Path) -> None:
    """
    定義の保存, 一覧, 読み込みと, 保存場所の外を指す名前の拒否を確かめる関数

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
    # 保存して一覧と読み込みで同じ定義
    assert client.get("/api/models").json() == []
    saved = client.put("/api/models/mlp", json={"spec": SPEC}).json()
    assert saved["name"] == "mlp"
    assert (tmp_path / "models" / "mlp.yaml").is_file()
    assert [item["name"] for item in client.get("/api/models").json()] == [
        "mlp"
    ]
    loaded = client.get("/api/models/mlp").json()
    assert loaded["spec"]["nodes"]["fc"]["ui"] == {"x": 100, "y": 40}

    # 保存場所の外を指す名前と, 無い定義
    assert client.put(
        "/api/models/..%2Fx", json={"spec": SPEC}
    ).status_code in (400, 404, 405)
    assert client.put(
        "/api/models/a.b", json={"spec": SPEC}
    ).status_code == 400
    missing = client.get("/api/models/missing")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "定義 missing が見つかりません。"

    # 消すと一覧から外れ, 無い定義と規則に合わない名前は消せない
    assert client.delete("/api/models/mlp").status_code == 204
    assert client.get("/api/models").json() == []
    removed = client.delete("/api/models/mlp")
    assert removed.status_code == 404
    assert removed.json()["detail"] == "定義 mlp が見つかりません。"
    assert client.delete("/api/models/a.b").status_code == 400

    # 消せない場合 (同じ名前のディレクトリなど) は, 無い場合と分けて 500
    (tmp_path / "models" / "dir.yaml").mkdir()
    assert client.delete("/api/models/dir").status_code == 500


def test_review_fixes(client: TestClient, tmp_path: Path) -> None:
    """
    壊れた定義のファイル, 末尾の改行の名前, 大きすぎる入力, 形の無い入力,
    型のエラーの扱いを確かめる関数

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
    # YAML として読めないファイルは 404 (500 ではない)
    (tmp_path / "models").mkdir(exist_ok=True)
    (tmp_path / "models" / "bad.yaml").write_text("a: [\n", encoding="utf-8")
    assert client.get("/api/models/bad").status_code == 404

    # 末尾に改行のある名前は不可 (単独では /api の mount の照合が改行を
    # 含むパスに合わずに 404, API だけのアプリでは名前の確認で 400)
    assert client.put(
        "/api/models/abc%0A", json={"spec": SPEC}
    ).status_code == 404
    only_api = TestClient(create_api(tmp_path, modules=[]))
    assert only_api.put(
        "/models/abc%0A", json={"spec": SPEC}
    ).status_code == 400
    assert not list((tmp_path / "models").glob("abc*"))

    # 大きすぎる入力の例は形を推定せずに注意
    huge = {**SPEC, "inputs": {"x": {"shape": [100000, 100000]}}}
    result = client.post("/api/check", json={"spec": huge}).json()
    assert not result["inferred"]
    assert "input_too_large" in {issue["code"] for issue in result["issues"]}

    # 形の無い入力は計算しない (推定したことにしない)
    no_shape = {**SPEC, "inputs": {"x": {}}}
    result = client.post("/api/check", json={"spec": no_shape}).json()
    assert not result["inferred"]

    # 型にリストを書いても 500 にならない
    odd = {**SPEC, "inputs": {"x": {"shape": [4, 3], "dtype": ["a"]}}}
    response = client.post("/api/check", json={"spec": odd})
    assert response.status_code == 200


def test_examples(client: TestClient) -> None:
    """
    同梱した例の一覧と読み込みを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    # 一覧に例があり, 読み込むと定義, 無い名前は 404
    names = {item["name"] for item in client.get("/api/examples").json()}
    assert {"cnn_classifier", "tabular_autoencoder"} <= names
    model = client.get("/api/examples/cnn_classifier").json()
    assert "conv1" in model["spec"]["nodes"]
    # 異常の検知の自己符号化器は, 入力と同じ幅の再構成 recon を dec2 から出す
    model = client.get("/api/examples/tabular_autoencoder").json()
    assert model["spec"]["outputs"] == {"recon": "dec2"}
    assert model["spec"]["nodes"]["dec2"]["params"]["out_features"] == 16
    assert model["spec"]["inputs"]["x"]["shape"] == [8, 16]
    # ノイズ除去は, 入力の波形 x と同じ形の denoised を出す (1 チャンネル.
    # 入力の名前はデータセットの入力と同じ x)
    model = client.get("/api/examples/denoise_audio").json()
    assert model["spec"]["outputs"] == {"denoised": "add"}
    assert model["spec"]["inputs"]["x"]["shape"] == [2, 1, 16000]
    nope = client.get("/api/examples/nope")
    assert nope.status_code == 404
    assert nope.json()["detail"] == "例 nope が見つかりません。"


def test_examples_weights(client: TestClient) -> None:
    """
    例の一覧に, 学習済みの重みを読むノードが付くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    # 学習済みの重みの例は resnet18 のノードを, 部品と引数の値ごと返す (開く前に
    # POST /api/pretrained でライセンスと大きさを読むため)
    examples = {
        item["name"]: item for item in client.get("/api/examples").json()
    }
    assert examples["pretrained_image_classifier"]["weights"] == [{
        "node": "backbone", "unit": "tv.Model",
        "params": {"name": "resnet18", "weights": "IMAGENET1K_V1"}
    }]
    # 既定の値で重みを読む部品 (hf.AutoModel の pretrained) も入る
    assert [
        item["node"] for item in examples["bert_classifier"]["weights"]
    ] == ["bert"]
    # 重みを読まない例は空
    assert examples["cnn_classifier"]["weights"] == []

    # 部分モデルの中のノードは . でつなぐ. 登録簿に無い部品と重みを読まない
    # 引数の値は除く
    found = api_module.example_weights({
        "nodes": {
            "enc": {"unit": "tv.Model", "params": {"name": "resnet18"}},
            "odd": {"unit": "nn.NoSuch", "params": {}}
        },
        "subgraphs": {"blk": {"nodes": {"bb": {
            "unit": "timm.Model",
            "params": {"model_name": "resnet18", "pretrained": True}
        }}}}
    })
    assert [(item.node, item.unit) for item in found] == [
        ("blk.bb", "timm.Model")
    ]


@pytest.fixture
def fresh_cache() -> Iterator[None]:
    """
    学習済みの重みのライセンスのキャッシュした結果を, テストの前後で消す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    clear_pretrained_cache()
    yield
    clear_pretrained_cache()


@pytest.mark.usefixtures("fresh_cache")
def test_pretrained(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習済みの重みのライセンスを返し, 重みを読まない場合は null を返す
    ことを確かめる関数 (ネットワークは使わない)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # Hugging Face を読む関数を, 名前ごとに決めた情報を返すものに差し替え
    monkeypatch.setattr(pretrained, "fetch_hub_metadata", fake_hub)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    body = {"unit": "hf.AutoModel", "params": {"model_name": "org/nc"}}
    response = client.post("/api/pretrained", json=body)
    assert response.status_code == 200
    info = response.json()
    assert info["status"] == "noncommercial" and info["alert"] is True
    assert info["pinned_revision"] == "a" * 40
    assert "Hugging Face" in info["source"]

    # 表示の義務, 出どころの表記の例 (作者は保存場所の組織), 重みの大きさ
    assert info["attribution"]
    assert info["credit"].startswith("org の org/nc")
    assert info["author"] is None
    assert info["size_bytes"] == 1234
    # パラメータの数 (Hugging Face が safetensors から数えた値)
    assert info["num_params"] == 308

    # 重みを読まない場合は null, 登録簿に無い部品は 404
    body["params"]["pretrained"] = False
    assert client.post("/api/pretrained", json=body).json() is None
    response = client.post(
        "/api/pretrained", json={"unit": "nn.NoSuch", "params": {}}
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "部品 nn.NoSuch が見つかりません。"


def fake_hub(hub_id: str, revision: str) -> dict[str, Any]:
    """
    テストで Hugging Face の代わりに決めた情報を返す関数

    Parameters
    ----------
    hub_id: str
        保存場所の名前
    revision: str
        バージョン

    Returns
    ----------
    metadata: dict[str, Any]
        非商用のライセンスで重みのファイルが 1 つのモデルの情報
    """
    metadata: dict[str, Any] = {
        "sha": "a" * 40, "cardData": {"license": "cc-by-nc-4.0"},
        "siblings": [{"rfilename": "model.safetensors", "size": 1234}],
        "safetensors": {"total": 308}
    }

    return metadata


def test_weights_report(client: TestClient, tmp_path: Path) -> None:
    """
    外部の重みを読んで, ノードごとの数の報告を返すことと, 読めない場合の
    エラーメッセージを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ (下の models が定義の保存場所)

    Returns
    ----------
    None
    """
    # 定義の保存場所に重みのファイルを置き (相対のパスの元), 一部だけを読む
    (tmp_path / "models").mkdir()
    torch.save(
        {"model.fc.weight": torch.ones(2, 3), "model.head.weight":
         torch.ones(5, 3)},
        tmp_path / "models" / "base.pt"
    )
    spec = {
        **SPEC, "format_version": 2,
        "nodes": {
            **SPEC["nodes"],
            "fc": {
                **SPEC["nodes"]["fc"],
                "train": False,
                "weights": {
                    "path": "base.pt",
                    "remap": [{"from": "model.fc.", "to": ""}],
                    "strict": False
                }
            }
        }
    }
    response = client.post("/api/weights", json={"spec": spec})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"]
    report = body["reports"][0]
    assert report["node"] == "fc"
    assert (report["loaded"], report["mismatched"], report["new"],
            report["unused"]) == (1, 0, 1, 1)
    assert report["new_keys"] == ["bias"]
    assert report["license"]["unknown_reason"] == "local_file"
    assert report["license"]["basis"] == "user"

    # 書いたライセンスは保存して読み直しても残る. 報告は使う人の記載による
    # 分類になる
    spec["nodes"]["fc"]["weights"]["license"] = "apache-2.0"
    assert client.put(
        "/api/models/licensed", json={"spec": spec}
    ).status_code == 200
    loaded = client.get("/api/models/licensed").json()["spec"]
    assert loaded["nodes"]["fc"]["weights"]["license"] == "apache-2.0"
    body = client.post("/api/weights", json={"spec": loaded}).json()
    assert body["ok"]
    info = body["reports"][0]["license"]
    assert (info["license"], info["status"]) == ("apache-2.0", "commercial")
    assert info["basis"] == "user" and info["unknown_reason"] is None
    assert "配布元の記載とは照合していない" in info["message"]
    del spec["nodes"]["fc"]["weights"]["license"]

    # 確認は重みを読まず, 凍結を学習するパラメータ数に反映し, YAML はバージョン
    # 2
    checked = client.post("/api/check", json={"spec": spec}).json()
    assert checked["nodes"]["fc"]["trainable"] == 0
    assert "format_version: 2" in checked["yaml"]
    assert "format_version: 1" in client.post(
        "/api/check", json={"spec": SPEC}
    ).json()["yaml"]

    # 外部の重みが無い定義は組み立てずに空の報告
    body = client.post("/api/weights", json={"spec": SPEC}).json()
    assert body == {
        "ok": True, "reports": [], "error": None, "gated": None
    }

    # 定義の保存場所の外のファイルは読まない (手元の絶対のパスも出さない)
    outside = tmp_path / "outside.pt"
    torch.save({"weight": torch.ones(2, 3)}, outside)
    away = {**spec, "nodes": {**spec["nodes"], "fc": {
        **spec["nodes"]["fc"],
        "weights": {"path": "../outside.pt", "strict": False}
    }}}
    body = client.post("/api/weights", json={"spec": away}).json()
    assert not body["ok"]
    assert "外にある" in body["error"]
    assert str(tmp_path) not in body["error"]

    # 形の推定の上限を超える大きさのモデルは組み立てない
    huge = {**spec, "nodes": {**spec["nodes"], "fc": {
        **spec["nodes"]["fc"],
        "params": {"in_features": 3, "out_features": 100_000_000}
    }}}
    body = client.post("/api/weights", json={"spec": huge}).json()
    assert not body["ok"]
    assert "上限" in body["error"]

    # strict (既定) では合わない重みでエラーメッセージ
    del spec["nodes"]["fc"]["weights"]["strict"]
    body = client.post("/api/weights", json={"spec": spec}).json()
    assert not body["ok"]
    assert "strict: false" in body["error"]


class GatedRepoError(Exception):
    # huggingface_hub の申請制のエラーの代わり (保存場所の名前を持つ)
    repo_id = "org/gated"


def test_weights_gated(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    申請制の重みを読めなかった場合は, 型の名前を付けない日本語の理由と
    配布元のページを返し, 他のエラーは型の名前を付けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        差し替えのツール

    Returns
    ----------
    None
    """
    # トークンの無い環境で, 部品の作成が申請制のエラーで止まるように差し替え
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    def gated_build(*args: Any, **kwargs: Any) -> None:
        try:
            raise GatedRepoError("401 Client Error")
        except GatedRepoError as error:
            raise model_module.NodeBuildError("fc", error) from error

    monkeypatch.setattr(api_module, "build_model", gated_build)
    spec = {**SPEC, "format_version": 2, "nodes": {
        **SPEC["nodes"],
        "fc": {**SPEC["nodes"]["fc"], "weights": {"path": "base.pt"}}
    }}
    body = client.post("/api/weights", json={"spec": spec}).json()
    assert not body["ok"]
    assert body["error"].startswith("ノード fc の部品を作れません: 申請制")
    assert "NodeBuildError" not in body["error"]
    assert "HF_TOKEN" in body["error"]
    assert body["gated"] == {
        "reason": "no_token", "hub_id": "org/gated",
        "url": "https://huggingface.co/org/gated"
    }

    # ノードの外で起きた申請制のエラーも同じ形
    def hub_build(*args: Any, **kwargs: Any) -> None:
        raise GatedRepoError("401 Client Error")

    monkeypatch.setattr(api_module, "build_model", hub_build)
    body = client.post("/api/weights", json={"spec": spec}).json()
    assert body["error"].startswith("申請制の重み (リポジトリ org/gated")
    assert body["gated"]["reason"] == "no_token"

    # 申請制でないエラーは型の名前を付け, gated は null
    def other_build(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("壊れたファイル")

    monkeypatch.setattr(api_module, "build_model", other_build)
    body = client.post("/api/weights", json={"spec": spec}).json()
    assert body["error"] == "RuntimeError: 壊れたファイル"
    assert body["gated"] is None
