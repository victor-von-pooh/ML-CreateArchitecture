import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from ml_createarchitecture.app import create_app
from ml_createarchitecture.dataset_mark import mark_path, write_mark

IDENT = "0123456789ab"


class StubQuest:
    def __init__(self, record: dict[str, Any]):
        # handoff が返す値を保存
        self.record = record
        # 書きかけの判定の値 (ml.use の答えと確認の結果)
        self.use: Any = True
        self.items: list[dict[str, Any]] = []
        # 問いの並びと節の名前 (直すところの名前に使う)
        self.asked: list[dict[str, Any]] = []
        self.titles: dict[int, str] = {}

    def upgrade_problem(self, problem: dict[str, Any]) -> dict[str, Any]:
        """
        問題の設定をそのまま返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定

        Returns
        ----------
        problem: dict[str, Any]
            同じ値
        """
        return problem

    def section_titles(self, problem: dict[str, Any]) -> dict[int, str]:
        """
        節の番号から名前への対応を返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)

        Returns
        ----------
        titles: dict[int, str]
            保存した名前
        """
        return self.titles

    def get_value(self, problem: dict[str, Any], key: str) -> Any:
        """
        ml.use の答えを返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)
        key: str
            鍵 (使わない)

        Returns
        ----------
        value: Any
            保存した答え
        """
        assert key == "ml.use"

        return self.use

    def check(self, problem: dict[str, Any]) -> list[dict[str, Any]]:
        """
        保存した確認の結果を返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)

        Returns
        ----------
        items: list[dict[str, Any]]
            確認の結果
        """
        return self.items

    def questions(self, problem: dict[str, Any]) -> list[dict[str, Any]]:
        """
        保存した問いの並びを返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (使わない)

        Returns
        ----------
        items: list[dict[str, Any]]
            問いの並び
        """
        return self.asked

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

    def stage_needs(self, problem: dict[str, Any]) -> dict[str, Any]:
        """
        問題の設定の needs をそのまま段階の要否として返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (model と data の要否を持つ)

        Returns
        ----------
        needs: dict[str, Any]
            段階ごとの要否 (書かない段階は要る)
        """
        given = problem["needs"]
        needs = {
            key: {"needed": given.get(key, True)} for key in ("model", "data")
        }

        return needs

    def model_answer_version(self, problem: dict[str, Any]) -> str:
        """
        問題の設定の answers をモデルの定義の形に効く答えのバージョンとして
        返す関数

        Parameters
        ----------
        problem: dict[str, Any]
            問題の設定 (answers を持てる)

        Returns
        ----------
        version: str
            answers (無ければ決まった値)
        """
        version = str(problem.get("answers", "a"))

        return version


class Setup:
    def __init__(
        self, client: TestClient, record: dict[str, Any], project: Path,
        dataset: Path, spec: Path, problem: Path
    ):
        # 試験の場の物を保存
        self.client = client
        self.record = record
        self.project = project
        self.dataset = dataset
        self.spec = spec
        self.problem = problem

    def progress(self) -> dict[str, Any]:
        """
        進みを引く関数

        Returns
        ----------
        progress: dict[str, Any]
            応答の JSON
        """
        response = self.client.get("/api/progress", params={"problem": IDENT})
        assert response.status_code == 200, response.text
        progress: dict[str, Any] = response.json()

        return progress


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
    app = create_app(
        data_dir=tmp_path / "home", token="secret",
        allowed_hosts=["testserver"]
    )
    client = TestClient(app)
    client.get("/api/auth?token=secret", follow_redirects=False)

    return client


@pytest.fixture
def setup(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> Setup:
    """
    記録が全て揃った問題 (定義は未保存) を作る関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        問題の保存場所の元
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    setup: Setup
        試験の場
    """
    project = (tmp_path / "proj").resolve()
    config = project / "configs" / "default" / "train.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model:\n  spec: models/model.yaml\n")
    dataset = project / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text("name: a\n")
    spec = project / "models" / "model.yaml"
    record = {
        "model": {"project_model_spec": str(spec)},
        "data": {"project_dataset": str(dataset)},
        "project": {"path": str(project)},
    }
    problem = pathfinder_home / "problems" / IDENT / "problem.yaml"
    problem.parent.mkdir(parents=True)
    problem.write_text("needs: {}\n")
    monkeypatch.setitem(sys.modules, "ml_quest", StubQuest(record))

    return Setup(client, record, project, dataset, spec, problem)


def save_spec(setup: Setup, mark: bool = True) -> None:
    """
    定義と目印を保存する関数

    Parameters
    ----------
    setup: Setup
        試験の場
    mark: bool
        目印も残すか

    Returns
    ----------
    None
    """
    setup.spec.parent.mkdir(exist_ok=True)
    setup.spec.write_text("name: m\n")
    if mark:
        write_mark(setup.spec, str(setup.dataset), setup.project)


def test_same_inputs(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データセットが変わっても, 入力と出力に関わる値が保存したときと同じなら
    done で, 値が違うか比べられなければ stale になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_createarchitecture import project as module

    setup.spec.parent.mkdir(exist_ok=True)
    setup.spec.write_text("name: m\n")
    write_mark(setup.spec, str(setup.dataset), setup.project, "a" * 64)
    now = {"value": "a" * 64}
    monkeypatch.setattr(module, "inputs_sha256", lambda *_: now["value"])
    monkeypatch.setattr(module, "PROGRESS_INPUTS", module.InputsCache())

    # 書き出し直しても入力と出力が同じなら done (変わっていないと書く)
    (setup.dataset / "dataset.yaml").write_text("name: b\n")
    progress = setup.progress()
    assert progress["state"] == "done" and progress["next"] is None
    assert "変わっていません" in progress["summary"]

    # 入力と出力が変わると stale
    (setup.dataset / "dataset.yaml").write_text("name: c\n")
    now["value"] = "b" * 64
    assert setup.progress()["state"] == "stale"

    # 今の値を求められなくても stale
    (setup.dataset / "dataset.yaml").write_text("name: d\n")
    now["value"] = None  # type: ignore[assignment]
    assert setup.progress()["state"] == "stale"

    # 目印に値が無ければ stale (前に残した目印)
    write_mark(setup.spec, str(setup.dataset), setup.project)
    (setup.dataset / "dataset.yaml").write_text("name: e\n")
    now["value"] = "a" * 64
    assert setup.progress()["state"] == "stale"


def test_inputs_values() -> None:
    """
    入力と出力に関わる値に, 行の数, 問題の名前, 作り方を入れないことを
    確かめる関数

    Returns
    ----------
    None
    """
    from ml_createarchitecture.project import (
        BasedMethod,
        DatasetInput,
        DatasetInputs,
        RankSize,
        inputs_values,
    )

    def info(rows: int, based: Any, vocabulary: int) -> DatasetInputs:
        return DatasetInputs(
            path=f"/d{rows}",
            inputs=[DatasetInput(
                name="x", shape=[4, 424], dtype="int64",
                dataset_shape=[None, 424], vocabulary=vocabulary
            )],
            task="classification", classes=["a", "b"], outputs=2,
            rank=RankSize(users=3, items=5, rows={"train": rows},
                          problem=f"p{rows}"),
            based=based,
        )

    head = BasedMethod(value="head", label="頭だけ")
    assert inputs_values(info(1, None, 8000)) == inputs_values(
        info(2, head, 8000)
    )
    assert inputs_values(info(1, None, 8000)) != inputs_values(
        info(1, None, 9000)
    )


def test_none(setup: Setup) -> None:
    """
    前提があり定義が無いと none になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    progress = setup.progress()
    assert progress["state"] == "none" and progress["back"] is None
    assert progress["next"] == {
        "label": "入力と出力を作る",
        "detail": "入力と出力を作ったら、「この場所に保存」で学習のプロジェクトに"
        "保存します。",
        "path": "/?dialog=project",
    }

    # 応答を変えても次の応答は変わらない (決まった次の操作のコピーを返す)
    progress["next"]["label"] = "x"
    assert setup.progress()["next"]["label"] == "入力と出力を作る"

    # models/ の下の別の名前の定義は数えない
    setup.spec.parent.mkdir()
    (setup.spec.parent / "other.yaml").write_text("name: o\n")
    assert setup.progress()["state"] == "none"


def test_done_and_stale(setup: Setup) -> None:
    """
    目印が今のデータセットと同じなら done, 違えば stale になり,
    目印が無い定義は done で新しさ不明と書くことを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    save_spec(setup)
    progress = setup.progress()
    assert progress["state"] == "done" and progress["back"] is None
    assert "分かりません" not in progress["summary"]
    assert progress["next"] is None

    # データセットを書き換えると古い (GET は目印を動かさない)
    (setup.dataset / "dataset.yaml").write_text("name: b\n")
    progress = setup.progress()
    assert progress["state"] == "stale" and progress["back"] == "data"
    assert progress["next"]["label"] == "入力と出力を作る"
    assert "変わりました" in progress["next"]["detail"]
    assert "「この場所に保存」" in progress["next"]["detail"]
    assert progress["next"]["path"] == "/?dialog=project"
    assert "作り直して" in progress["summary"]
    assert setup.spec.read_text() == "name: m\n"

    # 目印が無ければ新しさ不明の done
    mark_path(setup.spec).unlink()
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" in progress["summary"]
    assert progress["next"] is None


def test_blocked(setup: Setup) -> None:
    """
    前提が足りない各条件が blocked と戻る段階になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    # データセットの記録が無いか, 記録の場所に無い
    dataset = setup.record["data"].pop("project_dataset")
    assert setup.progress()["back"] == "data"
    setup.record["data"]["project_dataset"] = str(setup.project / "none")
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "data"
    setup.record["data"]["project_dataset"] = dataset

    # 学習のプロジェクトの記録の場所に config が無い
    (setup.project / "configs" / "default" / "train.yaml").unlink()
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"

    # 学習のプロジェクトの記録が無い (データセットより先に採る)
    setup.record["data"].pop("project_dataset")
    del setup.record["project"]["path"]
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"
    assert progress["next"] is None


def test_skip(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    要らない段階は skip, データが要らない問題はデータセットを前提に
    しないことを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    # データセットの記録が無くても, data が要らなければ前提に数えない
    setup.record["data"].clear()
    setup.problem.write_text("needs: {data: false}\n")
    progress = setup.progress()
    assert progress["state"] == "none"
    assert progress["next"]["label"] == "この場所に保存"
    assert "「調整する」を開き" in progress["next"]["detail"]
    assert progress["next"]["path"] is None
    save_spec(setup, mark=False)
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" in progress["summary"]

    # model が要らなければ, 前提が足りなくても skip
    setup.problem.write_text("needs: {model: false}\n")
    del setup.record["project"]["path"]
    progress = setup.progress()
    assert progress["state"] == "skip" and progress["back"] is None
    assert progress["next"] is None
    assert progress["summary"] == "この問題ではモデルの定義は必要ありません。"

    # 要らない理由の文があれば, その文を出す (合うテンプレートの無い問題)
    reason = "コードを自分で用意する問題なので、必要ありません。"
    needs = {"data": {"needed": False},
             "model": {"needed": False, "reason": reason}}
    stub = StubQuest({})
    monkeypatch.setattr(stub, "stage_needs", lambda problem: needs)
    monkeypatch.setitem(sys.modules, "ml_quest", stub)
    assert setup.progress()["summary"] == reason


def test_answers_stale(setup: Setup) -> None:
    """
    データが要らない問題で, 目印の答えのバージョンが今と違えば stale,
    同じなら done, 前の形の目印は新しさ不明の done になることを確かめる
    関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    # 保存したときの答えのバージョンを目印に残すと済み
    setup.record["data"].clear()
    setup.problem.write_text("needs: {data: false}\nanswers: v1\n")
    setup.spec.parent.mkdir()
    setup.spec.write_text("name: m\n")
    write_mark(setup.spec, None, setup.project, answers="v1")
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" not in progress["summary"]
    assert progress["next"] is None

    # 形に効く答えが変わると古い. 戻る段階は問題の設定で, 組み直して保存
    setup.problem.write_text("needs: {data: false}\nanswers: v2\n")
    progress = setup.progress()
    assert progress["state"] == "stale" and progress["back"] == "problem"
    assert progress["next"]["label"] == "この場所に保存"
    assert progress["next"]["path"] is None
    assert "変わりました" in progress["next"]["detail"]
    assert "変わりました" in progress["summary"]

    # 保存し直すと済みに戻る
    write_mark(setup.spec, None, setup.project, answers="v2")
    assert setup.progress()["state"] == "done"

    # 答えのバージョンを持たない前の形の目印は, 新しさ不明の済み
    write_mark(setup.spec, str(setup.dataset), setup.project)
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" in progress["summary"]

    # 定義を他で書き換えた後の目印も比べない
    write_mark(setup.spec, None, setup.project, answers="v1")
    setup.spec.write_text("name: changed\n")
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" in progress["summary"]


@pytest.mark.parametrize("ident", ["abc", "0123456789AB", "../" + IDENT])
def test_not_found_shape(setup: Setup, ident: str) -> None:
    """
    形の違う識別子と無い問題は 404 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    ident: str
        識別子

    Returns
    ----------
    None
    """
    response = setup.client.get("/api/progress", params={"problem": ident})
    assert response.status_code == 404
    response = setup.client.get(
        "/api/progress", params={"problem": "ffffffffffff"}
    )
    assert response.status_code == 404


def test_not_found_link(setup: Setup, tmp_path: Path) -> None:
    """
    problem.yaml がリンクなら 404 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real.yaml"
    real.write_text("needs: {}\n")
    setup.problem.unlink()
    setup.problem.symlink_to(real)
    response = setup.client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 404


def test_broken_problem(setup: Setup) -> None:
    """
    壊れた問題は 422 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    setup.problem.write_text("a: [1\n")
    response = setup.client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 422


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root は読める"
)
def test_unreadable(
    setup: Setup, caplog: pytest.LogCaptureFixture
) -> None:
    """
    読めない場所は 422 で理由の文だけを返し, 警告を残すことを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    caplog: pytest.LogCaptureFixture
        ログの取得

    Returns
    ----------
    None
    """
    save_spec(setup)
    setup.project.chmod(0)
    try:
        response = setup.client.get(
            "/api/progress", params={"problem": IDENT}
        )
    finally:
        setup.project.chmod(0o755)
    assert response.status_code == 422
    assert str(setup.project) not in response.text
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_shape_error_is_500(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    記録の形のエラー (KeyError など) は握らず 500 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    stub = StubQuest({})
    monkeypatch.setattr(stub, "stage_needs", lambda problem: {})
    monkeypatch.setitem(sys.modules, "ml_quest", stub)
    client = TestClient(setup.client.app, raise_server_exceptions=False)
    client.get("/api/auth?token=secret", follow_redirects=False)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 500


def test_unfinished_problem(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書きかけの問題 (ml.use が真でない, error が残る) は blocked になり,
    他の handoff の ValueError は 500, バージョンを読めない問題は固定の文の 422
    になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    stub = StubQuest(setup.record)

    def unfinished(problem: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("答えていません")

    monkeypatch.setitem(sys.modules, "ml_quest", stub)

    # 機械学習を使うか答えていない
    stub.use = None
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"

    # 確認に error が残る. 問いに結べない直すところは名前を書かない
    stub.use = True
    stub.items = [{"level": "error", "id": "data", "message": "データ"}]
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"
    assert progress["missing"] == [{
        "id": "data", "section": None, "section_title": None,
        "title": None, "answered": None, "message": "データ",
    }]
    assert progress["summary"] == (
        "問題の設定が完了していません。問題の設定の段階の確認で「直す」と"
        "出ているところを直してください。")

    # 問いに結べる直すところは, 問いの並びの順に節と題を書く. 答えていない
    # 問いだけなら「答えてください」
    stub.titles = {1: "課題", 5: "機械学習の役割"}
    stub.asked = [
        {"id": "issue.pain", "section": 1, "title": "何に困っていますか",
         "answered": False},
        {"id": "ml.group", "section": 5, "title": "まとめる列はどれですか",
         "answered": False},
    ]
    stub.items = [
        {"level": "error", "id": "ml.group", "message": "答えてください"},
        {"level": "warning", "id": "issue.pain", "message": "注意"},
        {"level": "error", "id": "issue.pain", "message": "答えてください"},
        {"level": "error", "id": "issue.pain", "message": "2 つ目"},
    ]
    progress = setup.progress()
    assert [item["id"] for item in progress["missing"]] == [
        "issue.pain", "ml.group"]
    assert progress["missing"][0]["section_title"] == "課題"
    assert progress["summary"] == (
        "問題の設定が完了していません。「1. 課題」の「何に困っていますか」"
        "など 2 件の問いに答えてください。")

    # 答えた値のエラー (範囲の外など) だけなら「直してください」
    for item in stub.asked:
        item["answered"] = True
    assert setup.progress()["summary"] == (
        "問題の設定が完了していません。「1. 課題」の「何に困っていますか」"
        "など 2 件の問いを直してください。")

    # 問いに結べない直すところも件数に入れ, 答えていない問いと混ざれば
    # 「答えるか直してください」
    stub.asked[0]["answered"] = False
    stub.items.append({"level": "error", "id": "data", "message": "データ"})
    progress = setup.progress()
    assert progress["missing"][-1]["id"] == "data"
    assert progress["summary"] == (
        "問題の設定が完了していません。「1. 課題」の「何に困っていますか」"
        "など 3 件に、答えるか直してください。")

    # 答えていない問いが 1 つだけなら件数を書かない
    stub.items = [
        {"level": "error", "id": "issue.pain", "message": "答えてください"}]
    assert setup.progress()["summary"] == (
        "問題の設定が完了していません。「1. 課題」の「何に困っていますか」"
        "に答えてください。")

    # 書きかけでない handoff の ValueError は固定の文の 422
    stub.items = [{"level": "warning"}]
    monkeypatch.setattr(stub, "handoff", unfinished)
    response = setup.client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 422
    assert "答えていません" not in response.text

    # 形のエラー (KeyError) は握らない (500)
    def broken(problem: dict[str, Any]) -> dict[str, Any]:
        raise KeyError("model")

    monkeypatch.setattr(stub, "handoff", broken)
    quiet = TestClient(setup.client.app, raise_server_exceptions=False)
    quiet.get("/api/auth?token=secret", follow_redirects=False)
    response = quiet.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 500

    # バージョンを読めない問題は例外の文を出さない
    monkeypatch.setattr(stub, "stage_needs", unfinished)
    response = setup.client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 422
    assert "答えていません" not in response.text


def test_broken_problem_message(setup: Setup) -> None:
    """
    壊れた問題の 422 は例外の文とパスを含まないことを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    setup.problem.write_text("a: [1\n")
    response = setup.client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 422
    assert "yaml" not in response.text.lower()
    assert str(setup.problem) not in response.text


def test_shape_error_section(setup: Setup) -> None:
    """
    辞書でない段階の値は握らず 500 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    setup.record["model"] = []
    client = TestClient(setup.client.app, raise_server_exceptions=False)
    client.get("/api/auth?token=secret", follow_redirects=False)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 500


def test_spec_outside_or_relative(setup: Setup, tmp_path: Path) -> None:
    """
    保存先が学習のプロジェクトの外 (.. とリンク) か相対なら
    blocked になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 外の場所 (.. を含む書き方)
    outside = tmp_path / "outside"
    outside.mkdir()
    setup.record["model"]["project_model_spec"] = str(
        setup.project / ".." / "outside" / "m.yaml"
    )
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"

    # プロジェクトの中のリンクが外を指す
    (setup.project / "models").mkdir()
    (setup.project / "models" / "out").symlink_to(outside)
    setup.record["model"]["project_model_spec"] = str(
        setup.project / "models" / "out" / "m.yaml"
    )
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"

    # 相対の記録
    setup.record["model"]["project_model_spec"] = "models/model.yaml"
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"
    setup.record["project"]["path"] = "proj"
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"


def test_config_is_directory(setup: Setup) -> None:
    """
    train.yaml がディレクトリなら blocked になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    config = setup.project / "configs" / "default" / "train.yaml"
    config.unlink()
    config.mkdir()
    progress = setup.progress()
    assert progress["state"] == "blocked" and progress["back"] == "problem"


def test_place_link_outside(setup: Setup, tmp_path: Path) -> None:
    """
    保存場所の外を指す問題のディレクトリのリンクは 404 になることを
    確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    other = tmp_path / "other"
    other.mkdir()
    (other / "problem.yaml").write_text("needs: {}\n")
    link = setup.problem.parent.parent / "abcdefabcdef"
    link.symlink_to(other)
    response = setup.client.get(
        "/api/progress", params={"problem": "abcdefabcdef"}
    )
    assert response.status_code == 404


def test_mark_of_other_dataset(setup: Setup, tmp_path: Path) -> None:
    """
    目印が別のデータセットを指すなら新しさ不明の done になることを
    確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    other = tmp_path / "other"
    other.mkdir()
    (other / "dataset.yaml").write_text("name: z\n")
    save_spec(setup)
    setup.record["data"]["project_dataset"] = str(other)
    progress = setup.progress()
    assert progress["state"] == "done"
    assert "分かりません" in progress["summary"]


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root は読める"
)
def test_unreadable_dataset(setup: Setup) -> None:
    """
    読めないデータセットは 422 になることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場

    Returns
    ----------
    None
    """
    setup.dataset.chmod(0)
    try:
        response = setup.client.get(
            "/api/progress", params={"problem": IDENT}
        )
    finally:
        setup.dataset.chmod(0o755)
    assert response.status_code == 422


def real_problem(
    setup_home: Path, change: Any = None
) -> None:
    """
    実物の ML-Quest の例の問題を保存場所に書く関数

    Parameters
    ----------
    setup_home: Path
        問題の保存場所の元
    change: Any
        問題の設定を書き換える関数 (無ければそのまま)

    Returns
    ----------
    None
    """
    quest = pytest.importorskip("ml_quest")
    problem = quest.example_problem(next(iter(quest.EXAMPLES)))
    if change is not None:
        change(problem)
    path = setup_home / "problems" / IDENT / "problem.yaml"
    quest.save_problem(problem, path)


def test_real_quest_skip(client: TestClient, pathfinder_home: Path) -> None:
    """
    実物の ML-Quest で, 機械学習を使わない問題が skip になることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    None
    """
    def change(problem: dict[str, Any]) -> None:
        problem["ml"] = {"use": False, "reason": "表で足りる"}

    real_problem(pathfinder_home, change)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "skip"


def test_real_quest_blocked(client: TestClient, pathfinder_home: Path) -> None:
    """
    実物の ML-Quest で, 何も書き出していない問題が blocked になることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    None
    """
    real_problem(pathfinder_home)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "blocked" and body["back"] == "problem"


def test_real_quest_missing(
    client: TestClient, pathfinder_home: Path
) -> None:
    """
    実物の ML-Quest で, 答えていない必須の問いが残る問題が blocked になり,
    その問いの節と題を ML-Quest の値で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    None
    """
    quest = pytest.importorskip("ml_quest")

    def blank(problem: dict[str, Any]) -> None:
        problem["issue"]["pain"] = None

    real_problem(pathfinder_home, blank)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    pain = next(item for item in quest.QUESTIONS
                if item["id"] == "issue.pain")
    assert body["missing"][0] == {
        "id": "issue.pain", "section": pain["section"],
        "section_title": quest.SECTIONS[pain["section"]],
        "title": pain["title"], "answered": False,
        "message": f"「{pain['title']}」に答えてください。",
    }
    assert f"「{pain['title']}」" in body["summary"]


def test_real_quest_section_title(
    client: TestClient, pathfinder_home: Path
) -> None:
    """
    実物の ML-Quest で, 行動の損得を聞かない課題の 7 の節を, 課題の種類に
    合わせた名前で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_quest")
    # 取り出す件数を答えていない異常の検知 (7 の節に直すところが残る)
    for kind, title in (("decide", "損得と制約"), ("learn", "制約")):
        def change(problem: dict[str, Any], kind: str = kind) -> None:
            problem["issue"]["kind"] = kind
            problem["ml"]["parts"][0]["target"]["kind"] = "anomaly"

        real_problem(pathfinder_home, change)
        response = client.get("/api/progress", params={"problem": IDENT})
        assert response.status_code == 200, response.text
        titles = {
            item["id"]: item["section_title"]
            for item in response.json()["missing"]
        }
        assert titles["ml.parts.0.anomaly.capacity"] == title


def test_real_quest_retired_method(
    client: TestClient, pathfinder_home: Path
) -> None:
    """
    実物の ML-Quest で, 選べなくなった作り方 (学習済みのモデルをそのまま) の
    答えが残る古い問題が blocked になり, 作り方の問いを返すことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    None
    """
    quest = pytest.importorskip("ml_quest")
    key = f"{quest.PART}.method"

    def retire(problem: dict[str, Any]) -> None:
        # 答える関数は選べない作り方を断るので, 古い問題の値を直接書く
        problem["ml"]["parts"][0]["method"] = "pretrained"

    real_problem(pathfinder_home, retire)
    response = client.get("/api/progress", params={"problem": IDENT})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert [item["id"] for item in body["missing"]] == [key]
    assert quest.METHOD_NAMES["pretrained"] in body["missing"][0]["message"]


def count_hashes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """
    ファイルを読んで sha256 を求めた回数を数える仕掛けを入れる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    calls: list[Path]
        データセットのファイルを求めた場所の記録
    """
    from ml_createarchitecture import dataset_mark

    calls: list[Path] = []
    original = dataset_mark.hash_file

    def counting(path: Path) -> Any:
        # 数える対象はデータセットの説明のファイルだけ (定義と目印は除く)
        if path.name == "dataset.yaml":
            calls.append(path)
        return original(path)

    monkeypatch.setattr(dataset_mark, "hash_file", counting)

    return calls


def test_sha256_reused(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    大きさと更新の時刻が同じなら数え直さず, 大きさか時刻が違えば数え直し,
    進みの判定が書き換えの後に正しく替わることを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_createarchitecture.project import PROGRESS_SHA256

    PROGRESS_SHA256.items.clear()
    save_spec(setup)
    target = setup.dataset / "dataset.yaml"
    calls = count_hashes(monkeypatch)

    # 1 回目だけ数え, 同じ間は数え直さない状態
    assert setup.progress()["state"] == "done"
    assert len(calls) == 1
    assert setup.progress()["state"] == "done"
    assert len(calls) == 1

    # 大きさが同じで時刻だけ違う場合の数え直しと, 中身が同じなら done のまま
    info = target.stat()
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
    assert setup.progress()["state"] == "done"
    assert len(calls) == 2

    # 時刻を戻して大きさが違う場合の数え直しと, 中身が替わった後の stale
    stamp = target.stat()
    target.write_text("name: bb\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert setup.progress()["state"] == "stale"
    assert len(calls) == 3
    assert setup.progress()["state"] == "stale"
    assert len(calls) == 3

    # 元の中身に戻した後の done
    target.write_text("name: a\n")
    assert setup.progress()["state"] == "done"
    assert len(calls) == 4


def test_sha256_reused_for_same_key(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    鍵が同じ間は使い回し, 大きさと時刻を戻しても状態の変わった時刻が
    替わるので中身だけ違う書き換えは数え直すことを確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_createarchitecture.project import PROGRESS_SHA256

    PROGRESS_SHA256.items.clear()
    save_spec(setup)
    target = setup.dataset / "dataset.yaml"
    calls = count_hashes(monkeypatch)
    assert setup.progress()["state"] == "done"
    assert setup.progress()["state"] == "done"
    assert len(calls) == 1

    # 同じ大きさで中身だけ替え, 更新の時刻を戻した書き換え
    stamp = target.stat()
    target.write_text("name: z\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert target.stat().st_ctime_ns != stamp.st_ctime_ns
    assert setup.progress()["state"] == "stale"
    assert len(calls) == 2


def test_sha256_cache_order(tmp_path: Path) -> None:
    """
    上限で古い順に捨て, 当たりは末尾へ動くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    None
    """
    from ml_createarchitecture.dataset_mark import Sha256Cache

    cache = Sha256Cache(limit=2)
    keys = []
    for name in ("a", "b"):
        (tmp_path / name).write_text(name)
        cache.sha256(str(tmp_path / name), tmp_path)
        keys.append(Sha256Cache.make_key(tmp_path / name))
    assert list(cache.items) == keys

    # a の当たりで a が末尾へ動く状態と, c の追加で古い b が捨てられる状態
    cache.sha256(str(tmp_path / "a"), tmp_path)
    assert list(cache.items) == [keys[1], keys[0]]
    (tmp_path / "c").write_text("c")
    cache.sha256(str(tmp_path / "c"), tmp_path)
    assert keys[1] not in cache.items and keys[0] in cache.items
    assert len(cache.items) == 2


def test_sha256_cache_unreadable_after_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    鍵を作った後に読めない場合はキャッシュせず, 読む間に書き換わった場合も
    キャッシュしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    from ml_createarchitecture import dataset_mark
    from ml_createarchitecture.dataset_mark import Sha256Cache

    table = tmp_path / "t.csv"
    table.write_text("a")
    cache = Sha256Cache()
    original = dataset_mark.hash_file

    # 読めない場合の試験
    monkeypatch.setattr(
        dataset_mark, "hash_file", lambda path: (None, "unreadable")
    )
    assert cache.sha256(str(table), tmp_path) == (None, "unreadable")
    assert not cache.items

    # 読む間に書き換わった場合の試験

    def racing(path: Path) -> Any:
        result = original(path)
        stamp = path.stat()
        os.utime(
            path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9)
        )
        return result

    monkeypatch.setattr(dataset_mark, "hash_file", racing)
    sha, reason = cache.sha256(str(table), tmp_path)
    assert sha is not None and reason is None
    assert not cache.items


def test_write_mark_ignores_cache(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    進みが鍵をキャッシュした後でも, 目印を残す側が新しい中身の sha256 を書くことを
    確かめる関数

    Parameters
    ----------
    setup: Setup
        試験の場
    monkeypatch: pytest.MonkeyPatch
        モジュールの差し替え

    Returns
    ----------
    None
    """
    import json

    from ml_createarchitecture.project import PROGRESS_SHA256

    PROGRESS_SHA256.items.clear()
    save_spec(setup)
    target = setup.dataset / "dataset.yaml"
    assert setup.progress()["state"] == "done"
    assert PROGRESS_SHA256.items

    # キャッシュした鍵のまま中身を替えた後に書く目印の sha256 (今の中身)
    stamp = target.stat()
    target.write_text("name: z\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    write_mark(setup.spec, str(setup.dataset), setup.project)
    mark = json.loads(mark_path(setup.spec).read_text())
    expected = hashlib.sha256(b"name: z\n").hexdigest()
    assert mark["dataset"]["sha256"] == expected


def test_sha256_cache_limit_and_failure(tmp_path: Path) -> None:
    """
    キャッシュする数に上限があり, 求められなかった結果はキャッシュしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    None
    """
    from ml_createarchitecture.dataset_mark import Sha256Cache

    cache = Sha256Cache(limit=2)
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name)
        sha, reason = cache.sha256(str(tmp_path / name), tmp_path)
        assert sha is not None and reason is None
    assert len(cache.items) == 2

    # 無い場所の理由と, キャッシュしない状態
    assert cache.sha256("none", tmp_path) == (None, "missing")
    assert len(cache.items) == 2
