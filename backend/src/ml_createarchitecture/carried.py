"""
前の問題で選んだモデルの定義を, 次の問題の始まりの定義として預かる API

ML-Studio が次の問題を作った直後に, 2 つの問題の場所と, 選んだモデルを学習した
実験を渡す. 次の問題はまだ学習のプロジェクトを持たないので, 定義はこのアプリの
保存場所に写しておき, 次の問題を開いたときに画面がテンプレートの代わりに開く. 写す元を
プロジェクトの models/model.yaml にしないのは, 候補を比べて選んだときや, 学習の
後に定義を直したときに, 選んだモデルの定義と違うため
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any, NamedTuple, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_createarchitecture.experiments import (
    find_run,
    parse_copy,
    project_dir,
    read_copy,
    spec_record,
)
from ml_createarchitecture.parts import part_names
from ml_createarchitecture.project import (
    ID_PATTERN,
    PROBLEM_FILE,
    READ_ERRORS,
    absolute_path,
    load_library,
    section,
    stored_place,
)
from ml_createarchitecture.store import write_atomic

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 引き継がなかった理由 (画面では「前の問題「…」のモデルの定義は引き継いでい
# ません。」の後に出す)
NO_RUN = (
    "どの学習で作ったモデルかが分からないためです（学習・評価の段階を使わずに"
    "学習したときなど）。"
)
NO_PROJECT = "前の問題の学習のプロジェクトを開けないためです。"
LOST_RUN = "そのモデルを作った実験が残っていないためです。"
UNREAD = (
    "そのモデルを作った実験から、学習に使った定義を読めないためです（{reason}）。"
)
CHAINED = "段に分けた問題では、モデルの定義を引き継がないためです。"
UNSURE_BEFORE = (
    "前の問題の設定に直すところがあり、同じ種類の問題かを確かめられないため"
    "です。"
)
UNSURE = (
    "今の問題の設定では、前と同じ種類の問題かを確かめられないためです。問題の"
    "設定を直すと、引き継げるかをもう一度確かめます。"
)

# 次の問題の答えで変わると引き継がない項目と, その理由. 項目は sorts_of の鍵
CHANGED = {
    "kind": "問題の種類が前と違うためです。",
    "target": "目的変数が前と違うためです。",
    "method": (
        "モデルの作り方（一から学習するか、学習済みの重みを使うか）が前と違うため"
        "です。"
    ),
}


class ModelCarry(BaseModel):
    # 次の問題, 前の問題と, 選んだモデルを学習した実験
    path: str = Field(description="次の問題の problem.yaml の場所")
    previous: str = Field(description="前の問題の problem.yaml の場所")
    run: Optional[str] = Field(
        default=None,
        description="選んだモデルを学習した実験 (前の問題の学習のプロジェクト"
        "の実験の保存場所からの <名前>/<日付>/<時刻>. 分からなければ無し)"
    )


class ModelCarried(BaseModel):
    # 次の問題の始まりの定義
    name: str = Field(description="前の問題の名前")
    spec: Optional[dict[str, Any]] = Field(
        default=None,
        description="前の問題で選んだモデルの定義 (引き継がなければ無し)"
    )
    reason: Optional[str] = Field(
        default=None, description="引き継がなかった理由 (引き継げば無し)"
    )


class OwnedDelete(BaseModel):
    # ML-Studio が, 問題と一緒に消す物を各段階に頼むときの値
    problem_id: str
    problem_file: str = ""
    projects: list[str] = Field(default_factory=list)


class OwnedDeleted(BaseModel):
    # 消した物と残した物 (預かった定義は使う人が作った物ではないので数えない)
    remove: list[dict[str, Any]] = Field(default_factory=list)
    keep: list[dict[str, Any]] = Field(default_factory=list)
    busy: Optional[str] = None


# 写した定義か, 引き継がなかった理由 (どちらか一方だけを持つ)
class Copied(NamedTuple):
    spec: Optional[dict[str, Any]]
    reason: Optional[str]


# 次の問題ごとに, 預かった定義を 1 つのファイルに残すもの
class CarriedStore:
    def __init__(self, root: Path) -> None:
        # ファイルを置くディレクトリ (書き込むときに作成) と, 書く間のロック
        self.root = root
        self.lock = threading.Lock()

    def place(self, problem_id: str) -> Path:
        """
        次の問題の識別子から, 預かった定義のファイルを求める関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (形を確かめたもの)

        Returns
        ----------
        path: Path
            ファイル (無いこともある)
        """
        path = self.root / f"{problem_id}.json"

        return path

    def read(self, problem_id: str) -> Optional[dict[str, Any]]:
        """
        預かった定義の記録を読む関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (形を確かめたもの)

        Returns
        ----------
        record: Optional[dict[str, Any]]
            keep で残した記録 (頼まれていないか, 読めなければ None)
        """
        try:
            record = json.loads(
                self.place(problem_id).read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as error:
            LOGGER.warning("預かった定義を読めません", exc_info=error)
            return None
        if not isinstance(record, dict):
            return None

        return record

    def keep(self, problem_id: str, record: dict[str, Any]) -> None:
        """
        預かった定義の記録を, 前の記録と入れ替える関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (形を確かめたもの)
        record: dict[str, Any]
            created (次の問題を作った時刻), name (前の問題の名前), sorts
            (前の問題の sorts_of の値), spec と reason (Copied の値)

        Returns
        ----------
        None

        Raises
        ----------
        OSError
            書けない場合
        """
        text = json.dumps(record, ensure_ascii=False)
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            write_atomic(self.place(problem_id), text)

    def drop(self, problem_id: str) -> None:
        """
        預かった定義の記録を消す関数 (無ければ何もしない)

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (形を確かめたもの)

        Returns
        ----------
        None

        Raises
        ----------
        OSError
            消せない場合
        """
        with self.lock:
            self.place(problem_id).unlink(missing_ok=True)

    def sweep(self, problems_dir: Path) -> None:
        """
        もう無い問題のために預かった定義の記録を消す関数

        片付けるだけなので, 消せない記録は残して次の機会に任せる

        Parameters
        ----------
        problems_dir: Path
            問題の設定の保存場所 (あることを確かめたもの)

        Returns
        ----------
        None
        """
        try:
            for path in self.root.glob("*.json"):
                if ID_PATTERN.fullmatch(path.stem) and not (
                    problems_dir / path.stem / PROBLEM_FILE
                ).exists():
                    self.drop(path.stem)
        except OSError as error:
            LOGGER.warning("預かった定義を片付けられません", exc_info=error)


def get_carried(request: Request) -> CarriedStore:
    """
    預かった定義を残すものを, アプリから取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: CarriedStore
        預かった定義を残すもの
    """
    store: CarriedStore = request.app.state.carried

    return store


def problem_id_of(request: Request, text: str) -> tuple[str, Path]:
    """
    送られた problem.yaml の場所を, 保存場所の問題の識別子にする関数

    Parameters
    ----------
    request: Request
        リクエスト
    text: str
        problem.yaml の場所

    Returns
    ----------
    found: tuple[str, Path]
        識別子と, 保存場所の problem.yaml

    Raises
    ----------
    HTTPException
        保存場所の問題のファイルでなければ 404
    """
    # 場所は比べるだけで, 開くのは識別子から求めた保存場所のファイル
    given = absolute_path(text)
    path = stored_place(request, given.parent.name)
    if given.resolve() != path.resolve():
        raise HTTPException(404, f"問題 {given} が見つかりません。")

    return given.parent.name, path


def read_whole(path: Path) -> dict[str, Any]:
    """
    問題の設定を, 段を選ばずに読む関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501, 読めないファイルは 422
    """
    quest = load_library("ml_quest", "handoff")
    try:
        problem: dict[str, Any] = quest.load_problem(path)
    except READ_ERRORS as error:
        LOGGER.warning("問題を読めません", exc_info=error)
        raise HTTPException(
            422, "問題の設定を読めません (ファイルが壊れているか、バージョンが"
            "合いません)。"
        ) from error

    return problem


def sorts_of(problem: dict[str, Any]) -> Optional[dict[str, str]]:
    """
    定義を引き継げるかを決める, 問題の種類, 目的変数, 作り方を取り出す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段が 1 つの問題の設定

    Returns
    ----------
    sorts: Optional[dict[str, str]]
        CHANGED の鍵ごとの, 比べるための文字 (答えが揃わず, 受け渡しの値を
        作れなければ None)
    """
    quest = load_library("ml_quest", "handoff")
    try:
        stages = quest.handoff(problem)
    except READ_ERRORS:
        return None
    part, data = section(stages, "part"), section(stages, "data")
    values = {
        "kind": [
            part.get("role"), part.get("unit"), part.get("output"),
            part.get("target_kind"), data.get("task")
        ],
        "target": data.get("targets") or [data.get("target")],
        "method": part.get("method"),
    }
    sorts = {
        key: json.dumps(value, ensure_ascii=False, default=str)
        for key, value in values.items()
    }

    return sorts


def copy_spec(previous: Path, run: Optional[str]) -> Copied:
    """
    前の問題の実験に残っている, 学習に使った定義を読む関数

    Parameters
    ----------
    previous: Path
        前の問題の problem.yaml (段が 1 つの問題)
    run: Optional[str]
        実験 (<名前>/<日付>/<時刻>. 分からなければ None)

    Returns
    ----------
    copied: Copied
        定義か, 引き継がなかった理由
    """
    if run is None:
        return Copied(None, NO_RUN)
    try:
        project = project_dir(str(previous))
    except HTTPException as error:
        LOGGER.warning("前の問題のプロジェクト: %s", error.detail)
        return Copied(None, NO_PROJECT)
    try:
        run_dir = find_run(project, run, None)[1]
    except HTTPException as error:
        LOGGER.warning("前の問題の実験: %s", error.detail)
        return Copied(None, LOST_RUN)
    data, reason = read_copy(run_dir, spec_record(run_dir))
    if data is not None:
        try:
            return Copied(parse_copy(data), None)
        except ValueError as error:
            reason = str(error)
    copied = Copied(None, UNREAD.format(reason=str(reason).rstrip("。")))

    return copied


def changed_reason(sorts: Any, after: dict[str, Any]) -> Optional[str]:
    """
    次の問題の今の答えで, 定義を引き継がない理由を求める関数

    Parameters
    ----------
    sorts: Any
        前の問題の sorts_of の値
    after: dict[str, Any]
        次の問題の設定

    Returns
    ----------
    reason: Optional[str]
        引き継がない理由 (引き継げれば None. 比べられないときも理由を返す)
    """
    if part_names(after):
        return CHAINED
    now = sorts_of(after)
    if now is None or not isinstance(sorts, dict):
        return UNSURE
    reason = next(
        (text for key, text in CHANGED.items()
         if now.get(key) != sorts.get(key)), None
    )

    return reason


@router.post("/problems/carry")
def carry_model(request: Request, body: ModelCarry) -> ModelCarried:
    """
    前の問題で選んだモデルの定義を, 次の問題の始まりの定義として預かる関数

    今の定義を写しておくので, 後で前の問題を変えても消しても, 次の問題は
    変わらない. 引き継げないときも, 理由を画面に出すために記録を残す. 同じ
    問題にもう一度頼まれたら, 前の記録と入れ替える

    Parameters
    ----------
    request: Request
        リクエスト
    body: ModelCarry
        次の問題と前の問題の場所と, 選んだモデルを学習した実験

    Returns
    ----------
    carried: ModelCarried
        預かった定義か, 引き継がなかった理由

    Raises
    ----------
    HTTPException
        保存場所に無い問題は 404, 読めないか, 記録を書けなければ 422
    """
    problem_id, path = problem_id_of(request, body.path)
    previous = problem_id_of(request, body.previous)[1]
    after, before = read_whole(path), read_whole(previous)
    sorts = None if part_names(before) else sorts_of(before)
    if part_names(before):
        copied = Copied(None, CHAINED)
    elif sorts is None:
        copied = Copied(None, UNSURE_BEFORE)
    else:
        copied = copy_spec(previous, body.run)
    name = str(before.get("name"))
    record = {
        "created": str(after.get("created_at")), "name": name, "sorts": sorts,
        "spec": copied.spec, "reason": copied.reason,
    }
    try:
        get_carried(request).keep(problem_id, record)
    except OSError as error:
        raise HTTPException(
            422, f"モデルの作成・選定の保存場所に書けません: {error}"
        ) from error
    carried = ModelCarried(name=name, spec=copied.spec, reason=copied.reason)

    return carried


@router.get("/problems/carried")
def read_carried(request: Request, problem: str) -> Optional[ModelCarried]:
    """
    問題の始まりの定義として預かった, 前の問題のモデルの定義を返す関数

    次の問題を作った後に, 使う人が問題の答えを変えることがあるので, 引き継げる
    かは開くたびに確かめる

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)

    Returns
    ----------
    carried: Optional[ModelCarried]
        預かった定義か, 引き継がなかった理由 (頼まれていない問題は None)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 読めない問題は 422
    """
    path = stored_place(request, problem)
    record = get_carried(request).read(problem)
    if record is None:
        return None
    after = read_whole(path)
    # 同じ識別子で作り直した別の問題には使わない
    if record.get("created") != str(after.get("created_at")):
        return None

    spec, reason = record.get("spec"), record.get("reason")
    if spec is not None:
        reason = changed_reason(record.get("sorts"), after)
        spec = spec if reason is None else None
    carried = ModelCarried(
        name=str(record.get("name")), spec=spec, reason=reason
    )

    return carried


@router.post("/problems/owned/delete")
def delete_owned(request: Request, body: OwnedDelete) -> OwnedDeleted:
    """
    消す問題のために預かった定義を消す関数

    呼び方と返す形は, ほかの段階の消す API と同じ. 学習のプロジェクトに
    保存した定義は, プロジェクトのフォルダと一緒に扱うので触らない

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedDelete
        消す問題の識別子 (ほかの値は使わない)

    Returns
    ----------
    deleted: OwnedDeleted
        空の並び

    Raises
    ----------
    HTTPException
        形の違う識別子は 404, 消せなければ 500
    """
    if not ID_PATTERN.fullmatch(body.problem_id):
        raise HTTPException(404, f"問題 {body.problem_id} が見つかりません。")
    try:
        get_carried(request).drop(body.problem_id)
    except OSError as error:
        LOGGER.warning("預かった定義を消せません", exc_info=error)
        raise HTTPException(
            500, "前の問題から引き継いだモデルの定義を消せません (保存場所の"
            "権限を確認してください)。"
        ) from error
    deleted = OwnedDeleted()

    return deleted
