"""
問題の設定に記録した公開のモデルと層を画面に渡すことと, 学習済みのモデルと音声の周波数を
データセットの前処理と比べることのテスト
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_modelcontrol import load_example
from ml_modelcontrol.registry import describe_units, get_unit
from samples import CLASSIFICATION_SAMPLE

from ml_createarchitecture import project as project_module
from ml_createarchitecture.app import create_app
from ml_createarchitecture.project import (
    CARRYING_UNITS,
    INNER_STEPS,
    REPLACED_STEPS,
    DatasetBody,
    DatasetOutline,
    PretrainedRef,
    base_layer,
    carried_inputs,
    dataset_outline,
    input_kind,
    pretrained_findings,
    pretrained_message,
    quest_kind,
    read_dataset_inputs,
    recommended_example,
    spec_graphs,
)

# 画面の側の, 値を変えない部品の一覧と, 前処理を中で行う部品の表を置く場所
SCREEN = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"

# 波形のままの音声の入力
WAVE = {"name": "x", "shape": [None, 1, 80000], "dtype": "float32"}

# 選んだ公開のモデルと層 (ML-Quest の with_base に渡す形) と, テンプレートに入れる値
BASE = {"kind": "audio", "name": "openai/whisper-tiny",
        "revision": "a" * 40, "layer": 3, "rate": 16000}
VALUES = {"backbone": {
    "model_name": "openai/whisper-tiny", "revision": "a" * 40, "layer": 3,
    "sampling_rate": 16000
}}


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    波形のままの音声のデータセットを, 代わりの ML-EDA で作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ML-EDA の差し替え

    Returns
    ----------
    path: Path
        データセットのディレクトリ
    """
    path = tmp_path / "dataset"
    path.mkdir()
    write_kind(path, "audio")
    write_steps(path, [{"op": "resample", "rate": 16000}])
    info = {"inputs": [dict(WAVE)], "task": "classification", "outputs": 2}
    monkeypatch.setitem(
        sys.modules, "ml_eda", SimpleNamespace(model_inputs=lambda path: info)
    )

    return path


def write_kind(path: Path, kind: Any) -> None:
    """
    元のデータの種類を, データセットの説明に書く関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    kind: Any
        種類

    Returns
    ----------
    None
    """
    (path / "dataset.yaml").write_text(
        yaml.safe_dump({"format_version": 1, "kind": kind})
    )


def write_steps(path: Path, steps: Any) -> None:
    """
    1 件ごとの前処理の手順を, 当てはめたレシピに書く関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    steps: Any
        手順

    Returns
    ----------
    None
    """
    (path / "recipe.yaml").write_text(yaml.safe_dump({"item_steps": steps}))


def head_problem(base: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """
    学習済みの重みの上に頭だけを学ぶ分類の問題を, 実物の ML-Quest で作る関数

    Parameters
    ----------
    base: Optional[dict[str, Any]] = None
        選んだ公開のモデルと層 (None なら記録を付けない. 記録を知らない古い
        ML-Quest なら, 付けるテストを飛ばす)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定
    """
    quest = pytest.importorskip("ml_quest")
    problem = quest.answer(
        quest.example_problem(CLASSIFICATION_SAMPLE),
        f"{quest.PART}.method", "head"
    )
    if base is not None:
        if not hasattr(quest, "with_base"):
            pytest.skip("ML-Quest が公開のモデルと層の記録を知らない")
        problem = quest.with_base(problem, base)

    return problem


def stub_quest(monkeypatch: pytest.MonkeyPatch) -> list[Optional[str]]:
    """
    公開のモデルと層の記録を使う関数だけを, ML-Quest に差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    kinds: list[Optional[str]]
        example_params に渡った入力の種類
    """
    quest = pytest.importorskip("ml_quest")
    kinds: list[Optional[str]] = []

    def example_params(problem: Any, kind: Optional[str]) -> dict[str, Any]:
        kinds.append(kind)
        used = "base" in problem and problem["base"]["kind"] == kind
        return VALUES if used else {}

    stubs = {
        "base_of": lambda problem: problem.get("base"),
        "base_text": lambda base: f"{base['name']} の層 {base['layer']}",
        "example_params": example_params,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(quest, name, stub, raising=False)

    return kinds


def feature_spec(
    params: Optional[dict[str, Any]] = None, source: str = "x"
) -> dict[str, Any]:
    """
    波形を音声のモデルの途中の層に入れる定義を作る関数

    Parameters
    ----------
    params: Optional[dict[str, Any]] = None
        backbone に足す引数
    source: str = "x"
        backbone につなぐもの

    Returns
    ----------
    spec: dict[str, Any]
        定義 (入力 x)
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, 80000]}},
        "nodes": {"backbone": {
            "unit": "hf.AudioFeatures",
            "params": {"model_name": "openai/whisper-tiny",
                       "sampling_rate": 16000, **(params or {})},
            "inputs": source
        }},
        "outputs": {"out": "backbone"}
    }

    return spec


def nested_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """
    定義を部分モデル encoder に入れ, 本体の入力 x につないだ定義を作る関数

    Parameters
    ----------
    spec: dict[str, Any]
        部分モデルにする定義 (入力 x)

    Returns
    ----------
    outer: dict[str, Any]
        定義 (入力 x)
    """
    inner = {key: value for key, value in spec.items()
             if key != "format_version"}
    outer = {
        "format_version": 1,
        "inputs": spec["inputs"],
        "nodes": {"body": {"unit": "sub.encoder", "inputs": "x"}},
        "outputs": {"out": "body"},
        "subgraphs": {"encoder": inner}
    }

    return outer


def test_waveform_kind(dataset: Path) -> None:
    """
    元のデータが音声の 3 次元の入力だけを波形とすることを確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)

    Returns
    ----------
    None
    """
    assert input_kind(dataset) == "waveform"

    # 数値の配列や, 種類の分からない 3 次元の入力は見分けない
    for kind in ("array", None, ["audio"]):
        write_kind(dataset, kind)
        assert input_kind(dataset) is None, kind
    (dataset / "dataset.yaml").write_text("[壊れた")
    assert input_kind(dataset) is None
    (dataset / "dataset.yaml").unlink()
    assert input_kind(dataset) is None


def test_quest_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    波形は選んだモデルと層を使うときだけ音声として渡し, 他の種類は変えない
    ことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    stub_quest(monkeypatch)
    plain = head_problem()
    assert quest_kind({**plain, "base": BASE}, "waveform") == "audio"
    assert quest_kind(plain, "waveform") is None
    assert quest_kind({**plain, "base": {**BASE, "kind": "image"}},
                      "waveform") is None
    for kind in ("audio", "image", "table", "pointcloud", None):
        assert quest_kind(plain, kind) == kind


def test_base_layer(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    選んだモデルと層の言い方と入れる値を ML-Quest から読み, 記録が無いか
    使わない問題と, 記録を知らない ML-Quest では無しにすることを確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    kinds = stub_quest(monkeypatch)
    plain = head_problem()
    found = base_layer({**plain, "base": BASE}, dataset)
    assert found is not None
    assert found.model_dump() == {
        "text": "openai/whisper-tiny の層 3", "params": VALUES
    }
    assert kinds[-1] == "audio"

    # 記録の無い問題では, 入れる値を聞きもしない
    kinds.clear()
    assert base_layer(plain, dataset) is None
    assert kinds == []

    # データの種類が合わず, 使わない記録
    assert base_layer(
        {**plain, "base": {**BASE, "kind": "image"}}, dataset
    ) is None

    # 読めない記録と, 記録を知らない ML-Quest
    quest = sys.modules["ml_quest"]

    def broken(problem: Any) -> Any:
        raise ValueError("読めません")

    monkeypatch.setattr(quest, "base_of", broken)
    assert base_layer({**plain, "base": BASE}, dataset) is None
    for name in ("base_of", "base_text", "example_params"):
        stub_quest(monkeypatch)
        monkeypatch.delattr(quest, name)
        assert base_layer({**plain, "base": BASE}, dataset) is None, name


def test_dataset_inputs_base(
    dataset: Path, tmp_path: Path
) -> None:
    """
    実物の ML-Quest で, 記録のある音声の問題に層から組むテンプレートを勧め, データ
    セットの入力と一緒に入れる値を返し, 記録の無い問題では今までと同じに
    することを確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    quest = pytest.importorskip("ml_quest")
    stages = {"model": {"example": None},
              "data": {"project_dataset": str(dataset)}}

    # 記録の無い問題 (波形を読むテンプレートは無い)
    plain = head_problem()
    path = tmp_path / "plain" / "problem.yaml"
    quest.save_problem(plain, path)
    result = read_dataset_inputs(
        DatasetBody(path=str(dataset), problem=str(path))
    )
    assert result.base is None and result.based is not None
    assert recommended_example(plain, stages) is None
    assert read_dataset_inputs(DatasetBody(path=str(dataset))).base is None

    problem = head_problem(BASE)
    path = tmp_path / "based" / "problem.yaml"
    quest.save_problem(problem, path)
    result = read_dataset_inputs(
        DatasetBody(path=str(dataset), problem=str(path))
    )
    assert result.base is not None
    assert result.base.params == VALUES
    assert result.base.text.startswith("openai/whisper-tiny の")
    example = recommended_example(problem, stages)
    assert example == "pretrained_layer_audio_classifier"

    # 値を入れるノードと引数が, 勧めるテンプレートにある
    nodes = load_example(example)["nodes"]
    for name, values in result.base.params.items():
        params = {param.name for param in get_unit(nodes[name]["unit"]).params}
        assert set(values) <= params


def test_carrying_units() -> None:
    """
    値を変えない部品の一覧が画面と同じで, どれも登録された部品であることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = re.search(
        r"CARRYING_UNITS: ReadonlySet<string> = new Set\(\[(.*?)\]\)",
        (SCREEN / "graph.ts").read_text("utf-8"), re.DOTALL
    )
    assert found is not None
    assert set(re.findall(r"'([^']+)'", found.group(1))) == CARRYING_UNITS
    for name in CARRYING_UNITS:
        assert get_unit(name).name == name


def test_layer_units() -> None:
    """
    画面が選んだモデルと層を入れる部品を見分ける目印 (model_name と layer の
    引数と, summary の出力) を, 前処理を中で行う部品と文の部品だけが持つ
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    layered = {
        unit["name"]: {port["name"] for port in unit["outputs"]}
        for unit in describe_units()
        if {"model_name", "layer"} <= {
            param["name"] for param in unit["params"]
        }
    }
    if not layered:
        pytest.skip("ML-ModelControl の部品が層を選べない")

    # 層を選べても, 前処理を中で行わない部品がある
    assert "hf.AutoVisionModel" in layered
    assert {name for name, outputs in layered.items()
            if "summary" in outputs} == {*INNER_STEPS, "hf.TextFeatures"}


def test_inner_steps() -> None:
    """
    前処理を中で行う部品の表と, 替える手順の表が画面と同じで, 部品はどれも登録され
    ていて, 手順はどれも ML-EDA に名前があることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = re.search(
        r"INNER_STEPS: [^=]+ = new Map\(\[(.*?)\n\]\)",
        (SCREEN / "dataset.ts").read_text("utf-8"), re.DOTALL
    )
    assert found is not None
    assert dict(
        re.findall(r"\['([^']+)', '([^']+)'\]", found.group(1))
    ) == INNER_STEPS
    for name in INNER_STEPS:
        assert get_unit(name).name == name
    found = re.search(
        r"REPLACED_STEPS: [^=]+ = \{(.*?)\n\}",
        (SCREEN / "dataset.ts").read_text("utf-8"), re.DOTALL
    )
    assert found is not None
    assert {
        step: (done, instead) for step, done, instead in re.findall(
            r"(\w+): \['(\w+)', '(\w+)'\]", found.group(1)
        )
    } == REPLACED_STEPS
    names = pytest.importorskip("ml_eda").STEP_NAMES
    assert {op for pair in REPLACED_STEPS.values() for op in pair} <= {*names}


def test_carried_inputs() -> None:
    """
    値を変えない部品だけを通った入力を, ノードを書いた順によらず見つけ, 値を
    変える部品の先はたどらず, 輪でも止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 読むノードを, 重ねるノードより先に書く
    nodes: dict[str, Any] = {
        "body": {"unit": "hf.TextFeatures", "inputs": "flat"},
        "flat": {"unit": "op.Reshape", "inputs": {"input": "text"}},
        "text": {"unit": "op.Stack", "inputs": {"xs": ["ids", "mask"]}},
    }
    graphs = spec_graphs({"nodes": nodes})
    assert carried_inputs(graphs, None, "body") == ["ids", "mask"]
    nodes["text"]["unit"] = "op.Scale"
    assert carried_inputs(graphs, None, "body") == []
    assert carried_inputs(graphs, None, "text") == ["ids", "mask"]

    loop = {
        "first": {"unit": "op.Stack", "inputs": {"xs": ["second", "ids"]}},
        "second": {"unit": "op.Reshape", "inputs": "first"},
    }
    graphs = spec_graphs({"nodes": loop})
    assert carried_inputs(graphs, None, "first") == ["ids"]

    # 形の崩れたノードと入力
    odd = {"a": {"unit": "op.Stack", "inputs": {"xs": [3, "b", None]}},
           "b": "壊れた"}
    assert carried_inputs(spec_graphs({"nodes": odd}), None, "a") == []


def test_carried_inputs_nested() -> None:
    """
    部分モデルの中のノードが読む本体の入力を, 入れ子の部分モデルと, 値を
    変えない部品を通ってもたどり, つないでいない入力は返さないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入れ子の内側は入力が 1 つなので省略形, 外側は入力が 2 つなので名前で
    # つなぐ
    spec: dict[str, Any] = {
        "nodes": {
            "shaped": {"unit": "op.Reshape", "inputs": "x"},
            "outer": {"unit": "sub.encoder",
                      "inputs": {"wave": "shaped", "mask": "y"}},
            "plain": {"unit": "nn.ReLU", "inputs": {"wave": "z"}},
        },
        "subgraphs": {
            "encoder": {
                "inputs": {"wave": {}, "mask": {}},
                "nodes": {
                    "first": {"unit": "nn.Identity", "inputs": "wave"},
                    "inner": {"unit": "sub.reader", "inputs": "first"},
                    "other": {"unit": "nn.ReLU", "inputs": "mask"},
                },
            },
            "reader": {
                "inputs": {"a": {}},
                "nodes": {"body": {"unit": "hf.AudioFeatures",
                                   "inputs": "a"}},
            },
            "unused": {
                "inputs": {"x": {}},
                "nodes": {"body": {"unit": "hf.AudioFeatures",
                                   "inputs": "x"}},
            },
            "broken": "壊れた",
        },
    }
    graphs = spec_graphs(spec)
    assert list(graphs) == [None, "encoder", "reader", "unused"]
    assert carried_inputs(graphs, "reader", "body") == ["x"]
    assert carried_inputs(graphs, "encoder", "other") == ["y"]

    # 使っていない部分モデルの入力は, 本体の同じ名前の入力ではない
    assert carried_inputs(graphs, "unused", "body") == []

    # 値を変える部品を間に置くか, 入力が 2 つなのに省略形ならたどらない
    encoder = spec["subgraphs"]["encoder"]
    encoder["nodes"]["first"]["unit"] = "nn.ReLU"
    assert carried_inputs(graphs, "reader", "body") == []
    encoder["nodes"]["first"]["unit"] = "nn.Identity"
    spec["nodes"]["outer"]["inputs"] = "shaped"
    assert carried_inputs(graphs, "reader", "body") == []

    # 自分を使う崩れた部分モデルでも止まる
    encoder["nodes"]["loop"] = {
        "unit": "sub.encoder", "inputs": {"wave": "wave"}
    }
    assert carried_inputs(graphs, "reader", "body") == []

    # 部分モデルが辞書でない定義
    assert list(spec_graphs({"nodes": {}, "subgraphs": ["壊れた"]})) == [None]
    assert spec_graphs({"nodes": ["壊れた"]}) == {}


def test_stacked_text_findings() -> None:
    """
    番号とマスクを 1 つに重ねて渡すモデルも, 前処理のモデルと比べることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = {
        "format_version": 1,
        "inputs": {name: {"shape": [2, 16], "dtype": "int64"}
                   for name in ("input_ids", "attention_mask")},
        "nodes": {
            "text": {"unit": "op.Stack", "params": {"dim": 1},
                     "inputs": {"xs": ["input_ids", "attention_mask"]}},
            "backbone": {"unit": "hf.AutoModel", "inputs": "text",
                         "params": {"model_name": "bert-base-uncased"}}
        },
        "outputs": {"out": "backbone:last_hidden_state"}
    }
    same = DatasetOutline({
        "input_ids": PretrainedRef(model="bert-base-uncased")
    })
    assert pretrained_findings(same, spec)[0] == []
    other = DatasetOutline({"input_ids": PretrainedRef(model="other/words")})
    found, _ = pretrained_findings(other, spec)
    assert [item["id"] for item in found] == ["nodes.backbone.model_name"]


def test_wave_rates(dataset: Path) -> None:
    """
    波形のままの音声の周波数を, 書き出したレシピのリサンプリングの手順から
    だけ読むことを確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)

    Returns
    ----------
    None
    """
    assert dataset_outline(str(dataset)).rates == {"x": 16000}

    # 2 度そろえたら最後の周波数
    write_steps(dataset, [{"op": "resample", "rate": 8000},
                          {"op": "mix_channels", "channels": 1},
                          {"op": "resample", "rate": 24000}])
    assert dataset_outline(str(dataset)).rates == {"x": 24000}

    # 周波数が分からない入力
    for steps in ([], None, [{"op": "fix_length", "seconds": 5}],
                  [{"op": "resample"}], ["resample"]):
        write_steps(dataset, steps)
        assert dataset_outline(str(dataset)).rates == {"x": None}, steps
    (dataset / "recipe.yaml").unlink()
    assert dataset_outline(str(dataset)).rates == {"x": None}

    # 特徴を取り出した入力と, 2 つの入力は波形でない
    write_steps(dataset, [{"op": "resample", "rate": 16000}])
    info = sys.modules["ml_eda"].model_inputs(dataset)
    info["inputs"].append({"name": "mask", "shape": [None, 80000]})
    assert dataset_outline(str(dataset)).rates == {}
    info["inputs"][:] = [
        {**WAVE, "feature_extractor": {"model": "openai/whisper-tiny"}}
    ]
    assert dataset_outline(str(dataset)).rates == {}


def test_applied_steps(dataset: Path) -> None:
    """
    部品の中でも行うことのある学習済みのモデルの前処理を, 入力ごとに読むことを
    確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)

    Returns
    ----------
    None
    """
    assert dataset_outline(str(dataset)).applied == {}

    # 文の番号の付け方は, 部品の中では行わない
    info = sys.modules["ml_eda"].model_inputs(dataset)
    ref = {"model": "some/model"}
    info["inputs"][:] = [
        {"name": "wave", "feature_extractor": ref},
        {"name": "image", "image_processor": ref},
        {"name": "ids", "tokenizer": ref},
        {"name": "plain", "image_processor": None},
    ]
    assert dataset_outline(str(dataset)).applied == {
        "wave": "feature_extractor", "image": "image_processor"
    }


def test_rate_findings() -> None:
    """
    周波数を受け取る部品が波形を読むときだけ, 書き出した周波数と違えば合わ
    ない所にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    outline = DatasetOutline({}, rates={"x": 8000})
    found, warnings = pretrained_findings(outline, feature_spec())
    assert [item["id"] for item in found] == ["nodes.backbone.sampling_rate"]
    assert "8000 Hz の音声で書き出してあります" in found[0]["message"]
    assert "backbone は 16000 Hz の音声を受け取ります" in found[0]["message"]
    assert "「リサンプリング」の「標本化の周波数」を 16000 にして" in (
        found[0]["message"]
    )
    assert "backbone の sampling_rate を 8000 にして" in found[0]["message"]
    assert warnings == []

    # 同じ周波数, 比べない入力, 重みを読まない部品は出さない
    for rates in ({"x": 16000}, {}):
        assert pretrained_findings(
            DatasetOutline({}, rates=rates), feature_spec()
        ) == ([], [])
    assert pretrained_findings(
        outline, feature_spec({"pretrained": False})
    ) == ([], [])

    # 値を変えない部品を通った波形は比べ, 値を変える部品を通った波形と,
    # 周波数を受け取らない部品は比べない
    spec = feature_spec(source="shaped")
    spec["nodes"]["shaped"] = {
        "unit": "op.Reshape", "params": {"shape": [2, 80000]}, "inputs": "x"
    }
    assert len(pretrained_findings(outline, spec)[0]) == 1
    spec["nodes"]["shaped"] = {
        "unit": "op.Scale", "params": {"factor": 2.0}, "inputs": "x"
    }
    assert pretrained_findings(outline, spec) == ([], [])
    linear = feature_spec()
    linear["nodes"]["backbone"] = {
        "unit": "nn.Linear", "inputs": "x",
        "params": {"in_features": 80000, "out_features": 2,
                   "sampling_rate": 16000}
    }
    assert pretrained_findings(outline, linear) == ([], [])


def test_unknown_rate() -> None:
    """
    書き出した周波数が分からない波形を, 周波数を受け取る部品が読むときだけ,
    止めずに警告することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    outline = DatasetOutline({}, rates={"x": None})
    for spec, name in ((feature_spec(), "backbone"),
                       (nested_spec(feature_spec()),
                        "部分モデル encoder の backbone")):
        found, warnings = pretrained_findings(outline, spec)
        assert found == [] and len(warnings) == 1
        assert warnings[0].startswith(f"{name} は 16000 Hz の音声を")
        assert "合っているかを確かめられません" in warnings[0]
        assert "「標本化の周波数」を 16000 にして書き出し直す" in warnings[0]

    # 重みを読まない部品と, 他の入力を読む部品
    assert pretrained_findings(
        outline, feature_spec({"pretrained": False})
    ) == ([], [])
    assert pretrained_findings(outline, feature_spec(source="y")) == ([], [])


def test_nested_rate_findings() -> None:
    """
    部分モデルの中で波形を読む部品も, 直に置いたときと同じく周波数を比べる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    outline = DatasetOutline({}, rates={"x": 8000})
    spec = nested_spec(feature_spec())
    found, warnings = pretrained_findings(outline, spec)
    assert [item["id"] for item in found] == [
        "subgraphs.encoder.nodes.backbone.sampling_rate"
    ]
    assert "部分モデル encoder の backbone は 16000 Hz" in (
        found[0]["message"]
    )
    assert warnings == []
    assert pretrained_findings(
        DatasetOutline({}, rates={"x": 16000}), spec
    ) == ([], [])

    # 崩れたノードがあっても, 他のノードを比べる
    spec["subgraphs"]["encoder"]["nodes"]["odd"] = "壊れた"
    spec["nodes"]["odd"] = None
    assert len(pretrained_findings(outline, spec)[0]) == 1


@pytest.mark.parametrize(("unit", "step", "done", "instead"), [
    ("hf.AudioFeatures", "feature_extractor",
     "学習済みのモデルの特徴の抽出", "長さの統一"),
    ("hf.ImageFeatures", "image_processor",
     "学習済みのモデルの画像の前処理", "画像のリサイズ"),
])
def test_inner_findings(
    unit: str, step: str, done: str, instead: str
) -> None:
    """
    前処理をかけた入力を, 同じ前処理を中で行う部品につないだ所を, 直に置いて
    も, 値を変えない部品を通っても, 部分モデルの中でも見つけ, 他の部品では
    出さないことを確かめる関数

    Parameters
    ----------
    unit: str
        前処理を中で行う部品
    step: str
        入力にかけた前処理の項目
    done: str
        かけた手順の名前
    instead: str
        代わりに使う手順の名前

    Returns
    ----------
    None
    """
    outline = DatasetOutline(
        {"x": PretrainedRef(model="other/model")}, applied={"x": step}
    )
    spec = feature_spec()
    node = spec["nodes"]["backbone"]
    node["unit"] = unit
    message = f"「{done}」を「{instead}」に替え、データセットを書き出し直して"

    # 名前の違いは重ねて出さない (そろえても直らないため)
    found, warnings = pretrained_findings(outline, spec)
    assert [item["id"] for item in found] == ["nodes.backbone.inputs"]
    assert message in found[0]["message"] and warnings == []
    found, _ = pretrained_findings(outline, nested_spec(spec))
    assert [item["id"] for item in found] == [
        "subgraphs.encoder.nodes.backbone.inputs"
    ]
    assert "部分モデル encoder の backbone" in found[0]["message"]
    spec["nodes"]["shaped"] = {"unit": "nn.Identity", "inputs": "x"}
    node["inputs"] = "shaped"
    assert len(pretrained_findings(outline, spec)[0]) == 1

    # 重みを読まなくても, 前処理は中で行う
    node["params"]["pretrained"] = False
    assert len(pretrained_findings(outline, spec)[0]) == 1
    node["params"].pop("pretrained")

    # 値を変える部品の後ろと, 前処理をかけていない入力
    spec["nodes"]["shaped"]["unit"] = "op.Scale"
    assert pretrained_findings(outline, spec) == ([], [])
    node["inputs"] = "x"
    assert pretrained_findings(DatasetOutline({}), spec) == ([], [])

    # 前処理を中で行わない部品は, 今までどおり名前を比べる
    node["unit"] = "hf.AutoModel"
    found, _ = pretrained_findings(outline, spec)
    assert [item["id"] for item in found] == ["nodes.backbone.model_name"]

    # 部分モデルの中に同じ名前の重なる部品があっても, 本体の名前は比べる
    both = nested_spec(feature_spec())
    both["subgraphs"]["encoder"]["nodes"]["backbone"]["unit"] = unit
    both["nodes"]["backbone"] = node
    found, _ = pretrained_findings(outline, both)
    assert [item["id"] for item in found] == [
        "subgraphs.encoder.nodes.backbone.inputs",
        "nodes.backbone.model_name"
    ]

    # 本体にノードの無い定義は比べない
    both["nodes"] = None
    assert pretrained_findings(outline, both) == ([], [])

    # 種類の違う前処理は, 2 度かかるとは言えない
    other = {"feature_extractor": "image_processor",
             "image_processor": "feature_extractor"}[step]
    node["unit"] = unit
    assert pretrained_findings(
        DatasetOutline({}, applied={"x": other}), spec
    ) == ([], [])


def test_pretrained_message() -> None:
    """
    合わない所の種類ごとに, 件数と学習するとどうなるかを書くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def listed(*ends: str) -> list[dict[str, Any]]:
        return [{"id": f"nodes.body.{end}"} for end in ends]

    bad = "エラーにはならずに予測だけが悪くなります。"
    twice = "このまま学習すると、途中で止まるか、違う特徴を読むことがあります。"
    assert pretrained_message([]) == ""
    assert pretrained_message(listed("model_name", "revision")) == (
        "学習済みのモデルの名前かリビジョンが、データセットの前処理と違う所が 2 件"
        f"あります。このまま学習すると、{bad}"
    )
    assert pretrained_message(listed("sampling_rate")) == (
        "音声の周波数が、データセットの前処理と違う所が 1 件あります。"
        f"このまま学習すると、{bad}"
    )
    assert pretrained_message(listed("inputs")) == (
        f"学習済みのモデルの前処理が 2 度かかる所が 1 件あります。{twice}"
    )
    both = pretrained_message(listed("model_name", "sampling_rate", "inputs"))
    assert "名前かリビジョン、または音声の周波数が、" in both
    assert "違う所が 2 件" in both and "かかる所が 1 件" in both


def test_save_other_rate(
    dataset: Path, tmp_path: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音声の周波数が違う定義と, 前処理が 2 度かかる定義の保存を, 種類
    pretrained の 409 で断り, そろえずに書く指定では書き, 周波数が分からない
    ときは書いて警告することを確かめる関数

    Parameters
    ----------
    dataset: Path
        音声のデータセット (代わりの ML-EDA で読む)
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    # 形の確認は通す (形の推定に公開のモデルの設定が要るため)
    quest = pytest.importorskip("ml_quest")
    monkeypatch.setattr(
        project_module, "column_findings", lambda *args: ([], [])
    )
    problem = head_problem()
    place = tmp_path / "proj"
    quest.make_project(problem, place)
    recorded = quest.record_project(problem, place)
    recorded["project"]["dataset"] = str(dataset)
    saved = pathfinder_home / "problems" / "0123456789ab" / "problem.yaml"
    quest.save_problem(recorded, saved)
    app = create_app(
        data_dir=tmp_path / "home", token="secret",
        allowed_hosts=["testserver"]
    )
    client = TestClient(app)
    client.get("/api/auth?token=secret", follow_redirects=False)

    # 出す値の名前は, 学習のスクリプトの約束に合わせる
    spec = {**feature_spec(), "outputs": {"logits": "backbone"}}
    body = {"path": str(saved), "spec": spec}
    write_steps(dataset, [{"op": "resample", "rate": 8000}])
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "pretrained"
    assert [item["id"] for item in detail["findings"]] == [
        "nodes.backbone.sampling_rate"
    ]
    assert "音声の周波数が、データセットの前処理と違う所が 1 件" in (
        detail["message"]
    )
    response = client.put(
        "/api/project/model", json={**body, "accept_pretrained": True}
    )
    assert response.status_code == 200, response.text

    # 周波数が同じなら止めず, 分からなければ書いて警告する
    write_steps(dataset, [{"op": "resample", "rate": 16000}])
    body["overwrite"] = True
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["warnings"] == []
    write_steps(dataset, [{"op": "fix_length", "seconds": 5}])
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 200, response.text
    warnings = response.json()["warnings"]
    assert len(warnings) == 1 and "確かめられません" in warnings[0]

    # 特徴を取り出した入力
    info = sys.modules["ml_eda"].model_inputs(dataset)
    info["inputs"][0]["feature_extractor"] = {"model": "openai/whisper-tiny"}
    response = client.put("/api/project/model", json=body)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["kind"] == "pretrained"
    assert [item["id"] for item in detail["findings"]] == [
        "nodes.backbone.inputs"
    ]
    assert "前処理が 2 度かかる所が 1 件" in detail["message"]
    response = client.put(
        "/api/project/model", json={**body, "accept_pretrained": True}
    )
    assert response.status_code == 200, response.text
