import copy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from test_experiments import SPEC, make_project, make_run

from ml_createarchitecture.app import create_app
from ml_createarchitecture.carried import (
    CHAINED,
    CHANGED,
    LOST_RUN,
    NO_PROJECT,
    NO_RUN,
    UNSURE,
    UNSURE_BEFORE,
)

BEFORE = "0123456789ab"
AFTER = "ba9876543210"
RUN = "mlp/2026-11-20/10-00-00"
EXAMPLE = "解約の引き止め"


class Place:
    def __init__(self, client: TestClient, home: Path, project: Path):
        # API を呼ぶクライアント, 問題の保存場所と, 前の問題のプロジェクト
        self.client = client
        self.problems = home / "problems"
        self.project = project

    def file(self, ident: str) -> Path:
        """
        問題の設定のファイルの場所を返す関数

        Parameters
        ----------
        ident: str
            問題の識別子

        Returns
        ----------
        path: Path
            problem.yaml
        """
        path = self.problems / ident / "problem.yaml"

        return path

    def write(
        self, ident: str,
        change: Optional[Callable[[dict[str, Any]], None]] = None,
        example: str = EXAMPLE
    ) -> None:
        """
        実物の ML-Quest の例の問題を保存場所に書く関数

        Parameters
        ----------
        ident: str
            問題の識別子
        change: Optional[Callable[[dict[str, Any]], None]]
            問題の設定を書き換える関数 (無ければそのまま)
        example: str
            例の名前

        Returns
        ----------
        None
        """
        quest = pytest.importorskip("ml_quest")
        problem = quest.example_problem(example)
        problem["created_at"] = f"2026-12-01T00:00:00+09:00 {ident}"[:25]
        if change is not None:
            change(problem)
        quest.save_problem(problem, self.file(ident))

    def carry(self, run: Optional[str] = RUN) -> dict[str, Any]:
        """
        次の問題の始まりの定義を預ける関数

        Parameters
        ----------
        run: Optional[str]
            選んだモデルを学習した実験

        Returns
        ----------
        body: dict[str, Any]
            応答の JSON
        """
        response = self.client.post("/api/problems/carry", json={
            "path": str(self.file(AFTER)),
            "previous": str(self.file(BEFORE)), "run": run,
        })
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()

        return body

    def carried(self, ident: str = AFTER) -> Any:
        """
        預かった定義を引く関数

        Parameters
        ----------
        ident: str
            問題の識別子

        Returns
        ----------
        body: Any
            応答の JSON (頼まれていない問題は None)
        """
        response = self.client.get(
            "/api/problems/carried", params={"problem": ident}
        )
        assert response.status_code == 200, response.text
        body = response.json()

        return body


@pytest.fixture
def place(tmp_path: Path, pathfinder_home: Path) -> Place:
    """
    学習を終えた前の問題と, 作ったばかりの次の問題を用意する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        問題の保存場所の元

    Returns
    ----------
    place: Place
        試験の場
    """
    app = create_app(
        data_dir=tmp_path / "home", token="secret",
        allowed_hosts=["testserver"]
    )
    client = TestClient(app)
    client.get("/api/auth?token=secret", follow_redirects=False)
    project = make_project((tmp_path / "proj").resolve())
    make_run(project / "outputs", RUN)
    place = Place(client, pathfinder_home, project)

    def record(problem: dict[str, Any]) -> None:
        problem["name"] = "前の月の解約"
        problem["project"] = {
            "path": str(project), "dataset": str(project / "dataset"),
            "model_spec": str(project / "models" / "model.yaml"),
        }

    place.write(BEFORE, record)
    place.write(AFTER)

    return place


def test_carry(place: Place) -> None:
    # 保存した定義ではなく, 選んだモデルの実験に残る写しを預かる
    saved = place.project / "models" / "model.yaml"
    saved.parent.mkdir()
    saved.write_text(yaml.safe_dump({**SPEC, "name": "later"}))
    expected = place.carry()
    assert expected["name"] == "前の月の解約" and expected["reason"] is None
    assert expected["spec"]["name"] == "mlp"
    assert expected["spec"]["nodes"] == SPEC["nodes"]
    assert place.carried() == expected

    # 頼まれていない問題 (前の問題) には何も出さない
    assert place.carried(BEFORE) is None


def test_not_asked(place: Place, tmp_path: Path) -> None:
    # 頼まれなければ今までどおり (記録も保存場所も作らない)
    assert place.carried() is None
    assert place.client.get("/api/problems").status_code == 200
    assert not (tmp_path / "home" / "carried").exists()


def test_carry_twice(place: Place, tmp_path: Path) -> None:
    # 2 回頼まれても同じ結果で, 後の頼みが前の記録と入れ替わる
    first = place.carry()
    assert place.carry() == first
    assert place.carried() == first
    assert place.carry(None)["reason"] == NO_RUN
    assert place.carried()["spec"] is None
    assert place.carry() == first
    assert place.carried() == first
    [kept] = (tmp_path / "home" / "carried").iterdir()
    assert kept.name == f"{AFTER}.json"


def test_copy_is_kept(place: Place) -> None:
    # 前の問題とプロジェクトを消しても, 預かった定義は変わらない
    expected = place.carry()
    shutil.rmtree(place.project)
    shutil.rmtree(place.file(BEFORE).parent)
    assert place.carried() == expected


@pytest.mark.parametrize("run, reason", [
    (None, NO_RUN),
    ("mlp/2026-11-20/11-11-11", LOST_RUN),
    ("../../etc", LOST_RUN),
])
def test_run_reasons(place: Place, run: Optional[str], reason: str) -> None:
    # 実験をたどれなければ, 引き継がずに理由を残す
    expected = {"name": "前の月の解約", "spec": None, "reason": reason}
    assert place.carry(run) == expected
    assert place.carried() == expected


def test_project_reason(place: Place) -> None:
    # 前の問題のプロジェクトを開けない
    shutil.rmtree(place.project)
    assert place.carry()["reason"] == NO_PROJECT
    assert place.carried()["reason"] == NO_PROJECT


def test_changed_copy(place: Place) -> None:
    # 実験の写しが学習の後に書き換わっていれば, 学習に使った定義ではない
    path = place.project / "outputs" / RUN / "model_spec.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "name": "changed"}))
    body = place.carry()
    assert body["spec"] is None
    assert "学習に使った定義を読めないため" in body["reason"]
    assert "。）" not in body["reason"]


def set_part(**values: Any) -> Callable[[dict[str, Any]], None]:
    """
    段の答えを書き換える関数を作る関数

    Parameters
    ----------
    values: Any
        段の鍵と値

    Returns
    ----------
    change: Callable[[dict[str, Any]], None]
        問題の設定を書き換える関数
    """
    def change(problem: dict[str, Any]) -> None:
        problem["ml"]["parts"][0].update(copy.deepcopy(values))

    return change


def set_target(problem: dict[str, Any]) -> None:
    """
    目的変数を別の列にする関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    None
    """
    set_part(target={
        "source": "column", "kind": "column", "column": "plan"
    })(problem)
    problem["information"]["known"].remove("plan")


@pytest.mark.parametrize("key, example, change", [
    ("kind", "総菜を作る量", None),
    ("target", EXAMPLE, set_target),
    ("method", EXAMPLE, set_part(method="partial")),
])
def test_changed_answers(
    place: Place, key: str, example: str,
    change: Optional[Callable[[dict[str, Any]], None]]
) -> None:
    # 作った後に問いの答えを変えたら引き継がず, 戻せばまた引き継ぐ
    expected = place.carry()
    place.write(AFTER, change, example)
    assert place.carried() == {
        "name": "前の月の解約", "spec": None, "reason": CHANGED[key]
    }
    place.write(AFTER)
    assert place.carried() == expected


def test_unsure(place: Place) -> None:
    # 直すところが残り, 同じ種類の問題かを比べられなければ引き継がない
    expected = place.carry()
    lost = set_part(target={
        "source": "column", "kind": "column", "column": "無い列"
    })
    place.write(AFTER, lost)
    assert place.carried()["spec"] is None
    assert place.carried()["reason"] == UNSURE
    place.write(AFTER)
    assert place.carried() == expected
    place.write(BEFORE, lost)
    assert place.carry()["reason"] == UNSURE_BEFORE
    assert place.carried()["reason"] == UNSURE_BEFORE


def test_chained(place: Place) -> None:
    # 段に分けた問題は引き継がない (次の問題を後で段に分けたときも)
    def split(problem: dict[str, Any]) -> None:
        part = problem["ml"]["parts"][0]
        problem["ml"]["parts"] = [
            {**copy.deepcopy(part), "id": name} for name in ("a", "b")
        ]

    place.carry()
    place.write(AFTER, split)
    assert place.carried()["reason"] == CHAINED
    place.write(AFTER)
    place.write(BEFORE, split)
    assert place.carry()["reason"] == CHAINED
    assert place.carried()["reason"] == CHAINED


def test_other_problem(place: Place) -> None:
    # 同じ識別子で作り直した別の問題には使わない
    place.carry()

    def again(problem: dict[str, Any]) -> None:
        problem["created_at"] = "2026-12-09T00:00:00+09:00"

    place.write(AFTER, again)
    assert place.carried() is None


def test_delete(place: Place, tmp_path: Path) -> None:
    # 問題と一緒に預かった定義を消し, 無くても同じ応答を返す
    place.carry()
    body = {
        "problem_id": AFTER, "problem_file": str(place.file(AFTER)),
        "projects": [],
    }
    for _ in range(2):
        response = place.client.post("/api/problems/owned/delete", json=body)
        assert response.status_code == 200, response.text
        assert response.json() == {"remove": [], "keep": [], "busy": None}
        assert list((tmp_path / "home" / "carried").iterdir()) == []
    assert place.carried() is None

    # 消すのは預かった定義だけ
    assert place.file(AFTER).is_file()
    assert (place.project / "outputs" / RUN).is_dir()
    body["problem_id"] = "../../secret"
    response = place.client.post("/api/problems/owned/delete", json=body)
    assert response.status_code == 404


def test_sweep(place: Place, tmp_path: Path) -> None:
    # 知らされずに消えた問題の記録は, 問題の一覧を開いたときに片付ける
    place.carry()
    kept = tmp_path / "home" / "carried" / f"{AFTER}.json"
    assert place.client.get("/api/problems").status_code == 200
    assert kept.is_file()
    shutil.rmtree(place.file(AFTER).parent)
    assert place.client.get("/api/problems").status_code == 200
    assert not kept.exists()


def test_outside(place: Place, tmp_path: Path) -> None:
    # 保存場所の外のファイルと無い問題は受け付けず, 記録も残さない
    outside = tmp_path / "other" / AFTER / "problem.yaml"
    outside.parent.mkdir(parents=True)
    shutil.copy(place.file(AFTER), outside)
    good = str(place.file(BEFORE))
    gone = str(place.file("ffffffffffff"))
    for path, previous in [
        (str(outside), good), (good, str(outside)), (gone, good),
        (good, gone), ("relative/problem.yaml", good)
    ]:
        response = place.client.post("/api/problems/carry", json={
            "path": path, "previous": previous, "run": RUN
        })
        assert response.status_code in (404, 422), response.text
    assert not (tmp_path / "home" / "carried").exists()


def test_broken(place: Place, tmp_path: Path) -> None:
    # 壊れた問題は固定の文で断り, 壊れた記録は頼まれていないのと同じ
    place.carry()
    (tmp_path / "home" / "carried" / f"{AFTER}.json").write_text("{")
    assert place.carried() is None
    place.file(BEFORE).write_text("a: [")
    response = place.client.post("/api/problems/carry", json={
        "path": str(place.file(AFTER)), "previous": str(place.file(BEFORE)),
        "run": RUN,
    })
    assert response.status_code == 422
    assert "問題の設定を読めません" in response.text


def test_token(place: Place) -> None:
    # トークンの確認の外には出さない
    guest = TestClient(place.client.app)
    assert guest.get(
        "/api/problems/carried", params={"problem": AFTER}
    ).status_code in (401, 403)
    for path in ("/api/problems/carry", "/api/problems/owned/delete"):
        assert guest.post(path, json={}).status_code in (401, 403)
