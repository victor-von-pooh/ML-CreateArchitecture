"""
正解が数値の配列の課題 (計算の結果や観測の場) で, 書き出したデータセットの
形に合うテンプレートを開き, 出力の形を正解の配列と比べるテスト
"""

import copy
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_modelcontrol import adapt_example, array_values, load_example

from ml_createarchitecture import project as project_module
from ml_createarchitecture.app import create_app
from ml_createarchitecture.project import AssemblyParts, DatasetOutline

# 役割の場所 (ML-Quest の問題の設定の部品)
PART = "ml.parts.0"

# 数値の配列の部品の組 (チャンネル数を幅にする)
ASSEMBLY = AssemblyParts(
    output_part="array", method_part="scratch", shape="array",
    width="channels"
)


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
    データセットの入力と出力の API が返す, 数値の配列の形とテンプレートを読む関数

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


def test_array_form_findings() -> None:
    """
    正解が数値の配列のデータセットでは, 最初の出力の次元の数, チャンネル数,
    空間の大きさを正解の形と比べ, 最初に違う所の直し方を出すことを確かめる
    関数 (形の推定は本物の ML-ModelControl)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 チャンネルの 24 × 16 を出す正解. 例を形に合わせた定義は合う
    outline = DatasetOutline(
        {}, target_kind="array", outputs=2, target_shape=(2, 24, 16)
    )
    name = "field_to_field_2d"
    values = array_values(name, [1, 32, 32], [2, 24, 16])
    spec = adapt_example(name, values)
    form_findings = project_module.form_findings
    assert form_findings(outline, ASSEMBLY, spec) == ([], [])

    # 頭を 1 チャンネルのままにすると, チャンネル数を直すよう伝える
    one = copy.deepcopy(spec)
    for node in ("head", "skip"):
        one["nodes"][node]["params"]["out_channels"] = 1
    found, notes = form_findings(outline, ASSEMBLY, one)
    assert notes == []
    assert [item["message"] for item in found] == [
        "出力 y の 2 番目の次元 (出すチャンネル数) を 2 にしてください "
        "(今は 1)。正解の配列は 2 チャンネルで、空間の大きさは 24 × 16 です。"
    ]

    # 幅を 8 にすると, 4 番目の次元を直すよう伝える (高さは合う)
    narrow = copy.deepcopy(spec)
    for node in ("up1", "up2", "up3", "up_x"):
        narrow["nodes"][node]["params"]["size"] = [24, 8]
    found, _ = form_findings(outline, ASSEMBLY, narrow)
    assert [item["message"] for item in found] == [
        "出力 y の 4 番目の次元を 16 にしてください (今は 8)。正解の配列は "
        "2 チャンネルで、空間の大きさは 24 × 16 です。大きさを縮めたり広げたりする部品 "
        "(stride のある畳み込み、Upsample など) を見直してください。"
    ]

    # 空間が 1 次元のテンプレートは, 次元の数が違うと伝える
    line = adapt_example(
        "field_to_field_1d", array_values("field_to_field_1d", [1, 32], [2, 32])
    )
    found, _ = form_findings(outline, ASSEMBLY, line)
    assert [item["message"] for item in found] == [
        "出力 y を件数の次元を含めて 4 次元の形にしてください "
        "(今は [4, 2, 32])。正解の配列は 2 チャンネルで、空間の大きさは "
        "24 × 16 です。"
    ]

    # 大きさが決まらない次元は比べず, 決まる次元だけを比べる
    array_findings = project_module.array_findings
    assert array_findings("y", [None, None, None, 16], (2, 24, 16)) == []
    found = array_findings("y", [None, None, 24, 8], (2, 24, 16))
    assert [item["message"].split("。")[0] for item in found] == [
        "出力 y の 4 番目の次元を 16 にしてください (今は 8)"
    ]

    # 正解の形を読めなければ, 確かめなかったと通知する
    unread = DatasetOutline({}, target_kind="array", outputs=None)
    found, notes = form_findings(unread, None, spec)
    assert found == []
    assert notes == [
        "データセットから出すチャンネル数を読めないため、出力 y の 2 番目の"
        "次元の大きさは確認していません。"
    ]


def conv_spec(size: int, channels: int, scale: int) -> dict[str, Any]:
    """
    大きさを保つ畳み込みの後で, 空間の大きさを割合で広げる定義を作る関数

    Parameters
    ----------
    size: int
        定義に書く入力の高さと幅
    channels: int
        入力と出力のチャンネル数
    scale: int
        広げる割合

    Returns
    ----------
    spec: dict[str, Any]
        定義
    """
    spec = {
        "format_version": 1, "name": "keep_size",
        "inputs": {"x": {"shape": [4, channels, size, size]}},
        "nodes": {
            "conv": {
                "unit": "nn.Conv2d",
                "params": {
                    "in_channels": channels, "out_channels": channels,
                    "kernel_size": 3, "padding": 1
                },
                "inputs": "x"
            },
            "up": {
                "unit": "nn.Upsample", "params": {"scale_factor": scale},
                "inputs": "conv"
            },
        },
        "outputs": {"y": "up"},
    }

    return spec


def test_array_form_uses_dataset_size() -> None:
    """
    定義に書いた入力の大きさがデータセットと違っても, 学習で流れる大きさで
    出力の形を比べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    outline = DatasetOutline(
        {}, target_kind="array", outputs=1, target_shape=(1, 32, 32),
        input_shape=(1, 32, 32)
    )
    form_findings = project_module.form_findings

    # 大きさを保つモデルは, 定義の入力が 64 × 64 でも 32 × 32 を出すので合う
    spec = conv_spec(64, 1, 1)
    before = copy.deepcopy(spec)
    assert form_findings(outline, ASSEMBLY, spec) == ([], [])
    assert spec == before

    # 2 倍に広げるモデルは, 定義の入力が 16 × 16 なら 32 × 32 に見えるが,
    # 学習では 64 × 64 を出すので合わない. 画面のノードに出る 32 と違う数に
    # なる理由も伝える
    basis = "今の形は、データセットの入力 [4, 1, 32, 32] で計算したものです。"
    found, _ = form_findings(outline, ASSEMBLY, conv_spec(16, 1, 2))
    assert [item["message"].split("正解の")[0] for item in found] == [
        f"出力 y の 3 番目の次元を 32 にしてください (今は 64)。{basis}"
    ]

    # 定義の入力がデータセットと同じ大きさなら, 画面と同じ数なので伝えない
    found, _ = form_findings(outline, ASSEMBLY, conv_spec(32, 1, 2))
    assert [item["message"].split("正解の")[0] for item in found] == [
        "出力 y の 3 番目の次元を 32 にしてください (今は 64)。"
    ]

    # データセットの形で計算できない定義 (チャンネル数が違う) は, 定義に
    # 書いた形で比べて止め, 計算できない理由も警告として足す
    found, notes = form_findings(outline, ASSEMBLY, conv_spec(16, 2, 2))
    assert [item["message"].split("正解の")[0] for item in found] == [
        "出力 y の 2 番目の次元 (出すチャンネル数) を 1 にしてください "
        "(今は 2)。",
        found[1]["message"]
    ]
    assert [item["level"] for item in found] == ["error", "warning"]
    assert "データセットの入力 [4, 1, 32, 32]" in found[1]["message"]
    assert notes == []


def test_array_form_over_limit() -> None:
    """
    データセットの入力の形では推定の上限を超える定義は, 例の大きさで正解と
    比べず, 保存も止めずに, 確かめなかったと通知することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 大きさを保つ正しいモデル. データセットの大きさでは推定の上限を超える
    form_findings = project_module.form_findings
    large = DatasetOutline(
        {}, target_kind="array", outputs=1, target_shape=(1, 2048, 2048),
        input_shape=(1, 2048, 2048)
    )
    found, notes = form_findings(large, ASSEMBLY, conv_spec(64, 1, 1))
    assert found == []
    assert notes == [
        "データセットの入力 [4, 1, 2048, 2048] では出力 y の形を推定できない"
        "ので、出すチャンネル数と空間の大きさは確認していません: 入力 x の例の"
        "要素数 (16777216) が上限 (10000000) を超えるので、形を推定しません。"
    ]

    # 件数が決まらない定義も推定しないだけなので, 学習すると失敗するとは
    # 言わない
    outline = large._replace(
        target_shape=(1, 32, 32), input_shape=(1, 32, 32)
    )
    spec = conv_spec(64, 1, 1)
    spec["inputs"]["x"]["shape"][0] = None
    found, notes = form_findings(outline, ASSEMBLY, spec)
    assert found == []
    assert ["確認していません" in note for note in notes] == [True]


def test_array_form_notes_failure() -> None:
    """
    定義に書いた形では正解と合い, データセットの入力の形では計算できない
    定義は, 保存は止めずに, 計算できない理由を警告することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 32 × 32 の入力に合わせた全結合に, 16 × 16 の入力が流れる. 出力の
    # 出どころ (field) ではなく, 計算が止まるノード (fc) を伝える
    outline = DatasetOutline(
        {}, target_kind="array", outputs=1, target_shape=(1, 16, 16),
        input_shape=(1, 16, 16)
    )
    spec: dict[str, Any] = {
        "format_version": 1, "name": "fixed_size",
        "inputs": {"x": {"shape": [4, 1, 32, 32]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "fc": {
                "unit": "nn.Linear",
                "params": {"in_features": 1024, "out_features": 256},
                "inputs": "flat"
            },
            "field": {
                "unit": "op.Reshape", "params": {"shape": [1, 16, 16]},
                "inputs": "fc"
            },
        },
        "outputs": {"y": "field"},
    }
    found, notes = project_module.form_findings(outline, ASSEMBLY, spec)
    assert notes == []
    assert [item["level"] for item in found] == ["warning"]
    assert found[0]["message"].startswith(
        "データセットの入力 [4, 1, 16, 16] ではノード fc を計算できないので、"
        "このまま学習すると失敗します: "
    )
    assert "in_features" in found[0]["message"]


def test_array_form_single_example() -> None:
    """
    定義の件数が 1 でも, 学習で流れる 2 件以上なら計算できるモデルを
    止めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 16 × 16 は 4 回縮めると 1 × 1 になり, チャンネルごとの GroupNorm は
    # 1 件だと計算できない. 定義の例の 64 × 64 なら 1 件でも計算できる
    outline = DatasetOutline(
        {}, target_kind="array", outputs=1, target_shape=(1, 16, 16),
        input_shape=(1, 16, 16)
    )
    nodes: dict[str, Any] = {}
    source = "x"
    for index in range(4):
        nodes[f"down{index}"] = {
            "unit": "nn.Conv2d",
            "params": {"in_channels": 8 if index else 1, "out_channels": 8,
                       "kernel_size": 3, "stride": 2, "padding": 1},
            "inputs": source
        }
        source = f"down{index}"
    nodes["norm"] = {
        "unit": "nn.GroupNorm",
        "params": {"num_groups": 8, "num_channels": 8}, "inputs": source
    }
    nodes["up"] = {
        "unit": "nn.Upsample", "params": {"scale_factor": 16},
        "inputs": "norm"
    }
    nodes["field"] = {
        "unit": "nn.Conv2d",
        "params": {"in_channels": 8, "out_channels": 1, "kernel_size": 1},
        "inputs": "up"
    }
    spec: dict[str, Any] = {
        "format_version": 1, "name": "small", "nodes": nodes,
        "inputs": {"x": {"shape": [1, 1, 64, 64]}},
        "outputs": {"y": "field"},
    }
    assert project_module.form_findings(outline, ASSEMBLY, spec) == ([], [])


def test_array_save_uses_dataset_size(
    client: TestClient, tmp_path: Path
) -> None:
    """
    定義の入力の大きさがデータセットと違っても, 学習で流れる大きさで正解と
    合うモデルは保存できることを確かめる関数 (形は本物の ML-EDA から読む)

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
    # 大きさを保つモデルの定義は 64 × 64, データセットは 16 × 16
    path, _ = array_problem(tmp_path, (1, 16, 16), (1, 16, 16))
    response = client.put("/api/project/model", json={
        "path": str(path), "spec": conv_spec(64, 1, 1)
    })
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == []
    assert response.json()["warnings"] == []


def test_array_save_warns_failure(client: TestClient, tmp_path: Path) -> None:
    """
    データセットの入力では計算できないモデルは, 保存したら警告を返し, 別の
    理由で止めるときも計算できない理由を返すことを確かめる関数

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
    # データセットは 3 チャンネル, 定義の入力は 1 チャンネル. 出す大きさも
    # 違えば止めて, 両方を伝える
    path, _ = array_problem(tmp_path, (3, 16, 16), (1, 16, 16))
    reason = "データセットの入力 [4, 3, 16, 16] ではノード"
    refused = client.put("/api/project/model", json={
        "path": str(path), "spec": conv_spec(16, 1, 2)
    })
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert [item["level"] for item in detail["findings"]] == ["error"]
    assert [reason in item for item in detail["notes"]] == [True]

    # 出す大きさが合えば保存して, 計算できないことを警告する
    saved = client.put("/api/project/model", json={
        "path": str(path), "spec": conv_spec(16, 1, 1)
    })
    assert saved.status_code == 200, saved.text
    assert [reason in item for item in saved.json()["warnings"]] == [True]
    assert saved.json()["notes"] == []


@pytest.mark.parametrize("inputs,expected", [
    ([{"name": "x", "shape": [None, 1, 32]}], (1, 32)),
    ([{"name": "x", "shape": [None, 1, None]}], None),
    ([{"name": "x"}], None),
    ([{"name": "a", "shape": [None, 1]}, {"name": "b", "shape": [None, 1]}],
     None),
    (None, None),
])
def test_only_input_shape(
    inputs: Any, expected: Optional[tuple[int, ...]]
) -> None:
    """
    入力が 1 つで大きさが決まるときだけ, 1 件の入力の形を返すことを確かめる
    関数

    Parameters
    ----------
    inputs: Any
        model_inputs の inputs
    expected: Optional[tuple[int, ...]]
        返す形

    Returns
    ----------
    None
    """
    assert project_module.only_input_shape(inputs) == expected


@pytest.mark.parametrize(
    ("given", "target", "example", "values", "stale"),
    [
        pytest.param(
            (1, 16, 16), (1, 16, 16), "field_to_field_2d",
            {"channels_in": 1, "channels_out": 1, "height": 16, "width": 16},
            "出力 y の 3 番目の次元を 16 にしてください (今は 32)。",
            id="same"
        ),
        pytest.param(
            (1, 8, 8), (2, 16, 12), "field_to_field_2d",
            {"channels_in": 1, "channels_out": 2, "height": 16, "width": 12},
            "出力 y の 2 番目の次元 (出すチャンネル数) を 2 にしてください "
            "(今は 1)。",
            id="finer"
        ),
        pytest.param(
            (1, 32), (1, 32), "field_to_field_1d",
            {"channels_in": 1, "channels_out": 1, "length": 32}, None,
            id="line"
        ),
    ]
)
def test_array_example_and_values(
    client: TestClient, tmp_path: Path, given: tuple[int, ...],
    target: tuple[int, ...], example: str, values: dict[str, int],
    stale: Optional[str]
) -> None:
    """
    書き出した数値の配列のデータセットの形に合うテンプレートが, 保存先の API と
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
        形に合うテンプレート
    values: dict[str, int]
        形から求めた引数の値
    stale: Optional[str]
        例のままの大きさで保存しようとしたときの, 最初の指摘の頭 (例の
        大きさが正解の形と同じなら None)

    Returns
    ----------
    None
    """
    path, place = array_problem(tmp_path, given, target)

    # 保存先の API はテンプレートを勧め, 案内は出さない
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == example
    assert response.json()["example_note"] is None

    # データセットの入力の API は同じテンプレートと, 形から求めた引数の値を返す
    fit = fit_from(client, path, place)
    assert fit == {
        "input_shape": list(given), "target_shape": list(target),
        "example": example, "values": values, "note": None
    }

    # 値で書き換えたテンプレートは, 入力の形を入れ直せば保存できる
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

    # 例のままの大きさ (32 × 32 の 1 チャンネル) は, 正解の形と違えば止まる
    if stale is not None:
        original = load_example(example)
        original["inputs"]["x"]["shape"] = info["inputs"][0]["shape"]
        response = client.put("/api/project/model", json={
            "path": str(path), "spec": original, "overwrite": True
        })
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["kind"] == "dataset"
        assert detail["findings"][0]["message"].startswith(stale)


def test_array_example_follows_exported_dataset(
    client: TestClient, tmp_path: Path
) -> None:
    """
    データの分析の段階でチャンネルの軸の読み方を替えると, 受け渡しの
    model.example でなく, 書き出したデータセットの形でテンプレートを決め直すことを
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
    データセットを書き出す前は, 受け渡しの model.example のテンプレートを勧める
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
    # テンプレートをそのまま返す
    path, _ = array_problem(tmp_path, (1, 16, 16), (1, 16, 16), export=False)
    response = client.post("/api/project/target", json={"path": str(path)})
    assert response.status_code == 200, response.text
    assert response.json()["example"] == "field_to_field_2d"
    assert response.json()["example_note"] is None


def test_array_without_example(client: TestClient, tmp_path: Path) -> None:
    """
    形に合うテンプレートが無い数値の配列 (1 次元の入力から 2 次元の場を出す) では,
    テンプレートを勧めず, 自分で組めば使えることを案内し, 組んだ定義は正解の形と
    比べて保存できることを確かめる関数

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
        "形に合うテンプレートがありません。正解と同じ形の配列を出すモデルを自分で"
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

    # 1 次元の入力を全結合で 16 × 16 に並べ直した定義は, 正解と同じ形で保存
    # できる. 形が違う定義 (1 × 16 × 8) は正解の形で止まる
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
    response = client.put("/api/project/model", json={
        "path": str(path), "spec": fitted(8), "overwrite": True
    })
    assert response.status_code == 409, response.text
    messages = [
        item["message"] for item in response.json()["detail"]["findings"]
    ]
    assert messages == [
        "出力 y の 4 番目の次元を 16 にしてください (今は 8)。正解の配列は "
        "1 チャンネルで、空間の大きさは 16 × 16 です。大きさを縮めたり広げたりする部品 "
        "(stride のある畳み込み、Upsample など) を見直してください。"
    ]
