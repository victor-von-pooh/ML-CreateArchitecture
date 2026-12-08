"""
学習の実験に残ったモデルの定義のコピーを開く API

ML-Found は実験のディレクトリ (<output_dir>/<名前>/<日付>/<時刻>/) に, 学習
に使った定義を model_spec.yaml としてコピーし, 中身の sha256 を source.yaml の
model_spec に書く. 候補を比べて選んだ定義を, 名前を付けてプロジェクトの
models/ に保存し直すために, そのコピーを画面に開く. 読むのはプロジェクトの
中の実験の保存場所だけで, リンクはたどらない
"""

import datetime as dt
import hashlib
import math
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import yaml
from fastapi import APIRouter, HTTPException
from ml_modelcontrol import load_spec
from pydantic import BaseModel, Field

from ml_createarchitecture.project import (
    PROBLEM_FILE,
    PROJECT_CONFIG,
    PathBody,
    absolute_path,
    from_problem,
    missing_record,
    modified_at,
    resolve_target,
    section,
)
from ml_createarchitecture.store import NAME_PATTERN

router = APIRouter()

# 実験の保存場所を書く config (ML-Dashboard の get_output_dirs と同じ. 既定の
# config の値 (無ければ ML-Found の既定の outputs) に, 他の default の config
# と experiment の config の値を足す)
DEFAULT_DIR = Path("configs/default")
EXPERIMENT_DIR = Path("configs/experiment")
DEFAULT_OUTPUT = "outputs"

# 実験のディレクトリのファイル (ML-Found の docs/FORMAT.md)
SPEC_COPY = "model_spec.yaml"
RUN_FILES = ("config.yaml", "source.yaml")

# 読む大きさの上限 (コピーは ML-Found が写す上限と同じ 16 MiB, config と記録
# は 1 MiB)
MAX_SPEC_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 1024 * 1024

# コピーの入れ子の深さの上限 (ML-Dashboard がコピーを使う決まりと同じ)
MAX_SPEC_DEPTH = 100
OPEN_EVENTS = (yaml.MappingStartEvent, yaml.SequenceStartEvent)
CLOSE_EVENTS = (yaml.MappingEndEvent, yaml.SequenceEndEvent)

# 一覧で辿るディレクトリの数の上限 (大きな保存場所で長く止まらないため)
MAX_VISITS = 5000

# 実験の 3 段 (<名前>/<日付>/<時刻>)
RUN_DEPTH = 3

# リンクを辿らず (O_NOFOLLOW), 待たずに (O_NONBLOCK) 開く旗
FILE_FLAGS = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)

# ML-Found の source.yaml の model_spec.status ごとの, 写していない理由
COPY_REASONS = {
    "missing": "学習を始めたときに config の model.spec の定義が"
    "無かったため、コピーしていません。",
    "outside": "config の model.spec が学習のプロジェクトの外を指して"
    "いたため、コピーしていません。",
    "link": "config の model.spec のパスの途中か本体がシンボリックリンク"
    "だったため、コピーしていません。",
    "not_file": "config の model.spec が通常のファイルでなかったため、"
    "コピーしていません。",
    "unreadable": "学習を始めたときに config の model.spec の定義を"
    "読めなかったため、コピーしていません。",
    "too_large": "config の model.spec の定義が 16 MiB を超えていたため、"
    "コピーしていません。",
    "invalid": "config の model.spec がパスとして解釈できない書き方"
    "だったため、コピーしていません。",
    "write_failed": "実験のフォルダに書き込めなかったため、コピーしていま"
    "せん。",
}


class ExperimentBody(BaseModel):
    path: str = Field(
        description="プロジェクトのディレクトリか問題の設定のファイルの絶対"
        "のパス (~ から書ける)"
    )
    run: str = Field(
        description="実験の保存場所からの実験のディレクトリ (<名前>/<日付>/"
        "<時刻>. 一覧の run)"
    )
    root: Optional[str] = Field(
        default=None,
        description="実験の保存場所 (一覧の root. 保存場所が複数で run が重なる"
        "場合に見分ける)"
    )


class ExperimentEntry(BaseModel):
    # 実験と, その定義のコピーを開けるか
    run: str = Field(description="実験の保存場所からの <名前>/<日付>/<時刻>")
    root: str = Field(description="実験の保存場所")
    path: str = Field(description="実験のディレクトリ")
    spec: Optional[str] = Field(
        default=None,
        description="写した元の定義の場所 (source.yaml の model_spec.path)"
    )
    name: str = Field(description="保存する名前の候補")
    status: Optional[str] = Field(
        default=None, description="run.json の状態"
    )
    updated_at: Optional[str] = None
    usable: bool
    reason: Optional[str] = None


class ExperimentList(BaseModel):
    # プロジェクト, 探した実験の保存場所, 新しい順の実験, 読まなかった理由
    project: str
    roots: list[str]
    experiments: list[ExperimentEntry]
    notes: list[str] = Field(default_factory=list)


class ExperimentSpec(BaseModel):
    # 開く定義, 保存する名前の候補, 実験
    name: str
    spec: dict[str, Any]
    run: str
    path: str


class ProjectModel(BaseModel):
    # 記録の保存先, あるか, あれば定義
    path: str = Field(description="モデルの定義の保存先")
    exists: bool
    spec: Optional[dict[str, Any]] = Field(
        default=None, description="保存先の定義 (無ければ無し)"
    )


def project_dir(text: str) -> Path:
    """
    プロジェクトのディレクトリか問題の設定のファイルから, プロジェクトの
    ディレクトリを求める関数

    Parameters
    ----------
    text: str
        プロジェクトのディレクトリか問題の設定のファイル

    Returns
    ----------
    project: Path
        学習のプロジェクトのディレクトリ

    Raises
    ----------
    HTTPException
        場所が無い場合は 404, 学習のプロジェクトを決められない場合は 422,
        ML-Quest が要るのに無い場合は 501
    """
    # 問題の設定は記録のプロジェクト (保存先と同じ決め方)
    path = absolute_path(text)
    if path.is_dir() and (path / PROJECT_CONFIG).is_file():
        project = path
        return project
    problem = path if path.is_file() else path / PROBLEM_FILE
    if not path.exists():
        raise HTTPException(404, f"ファイルかフォルダ {path} が見つかりません。")
    if not problem.is_file():
        raise HTTPException(
            422,
            f"{path} は学習のプロジェクト ({PROJECT_CONFIG} がある"
            "フォルダ) ではありません。学習のプロジェクトのフォルダ"
            "か問題のファイルを選んでください。"
        )
    found = from_problem(problem)
    if found is None or found.project is None:
        raise HTTPException(
            422, f"{problem.name} を選べません: {missing_record(problem)}"
        )
    project = Path(found.project)

    return project




def read_plain(path: Path, limit: int) -> Optional[bytes]:
    """
    リンクでない普通のファイルを, 上限の大きさまで読む関数

    確かめてから読むまでの間にリンクや FIFO に置き換えられても外を読まず
    止まらないように, リンクを辿らず待たずに開き, lstat で確かめたファイル
    と開いたファイルが同じ普通のファイルかを確かめてから, 上限 + 1 バイト
    まで読む (ML-Dashboard の評価のファイルの読み方)

    Parameters
    ----------
    path: Path
        ファイル
    limit: int
        読む大きさの上限 (バイト)

    Returns
    ----------
    content: Optional[bytes]
        中身 (無い, リンク, 普通でない, 上限を超える, 読めない場合は None)
    """
    try:
        found = path.lstat()
        if not stat.S_ISREG(found.st_mode) or found.st_size > limit:
            return None
        fd = os.open(path, FILE_FLAGS)
    except (OSError, ValueError):
        return None
    chunks: list[bytes] = []
    total = 0
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (
            (opened.st_dev, opened.st_ino) != (found.st_dev, found.st_ino)
        ):
            return None
        while total <= limit:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    content = b"".join(chunks) if total <= limit else None

    return content


def read_record(path: Path) -> Any:
    """
    小さな YAML (JSON も) のファイルを読む関数

    Parameters
    ----------
    path: Path
        config, source.yaml か run.json

    Returns
    ----------
    value: Any
        読んだ値 (無い, リンク, 1 MiB を超える, 読めない場合は None)
    """
    content = read_plain(path, MAX_RECORD_BYTES)
    if content is None:
        return None
    try:
        value = yaml.safe_load(content)
    except (yaml.YAMLError, RecursionError):
        value = None

    return value


def output_values(project: Path) -> list[str]:
    """
    config の experiment.output_dir の値を集める関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    values: list[str]
        既定の config の値 (無ければ outputs), 他の default の config と
        experiment の config の値
    """
    def value_of(path: Path) -> Optional[str]:
        value = section(read_record(path), "experiment").get("output_dir")
        text = value.strip() if isinstance(value, str) else ""
        return text or None

    # 別の config で出力先を変えた実験も探す (ML-Dashboard と同じ)
    values = [value_of(project / PROJECT_CONFIG) or DEFAULT_OUTPUT]
    files = sorted((project / DEFAULT_DIR).glob("*.yaml"))
    if (project / EXPERIMENT_DIR).is_dir():
        files += sorted((project / EXPERIMENT_DIR).rglob("*.yaml"))
    for file in files:
        value = value_of(file)
        if value and value not in values:
            values.append(value)

    return values


def output_roots(project: Path) -> tuple[list[Path], list[str]]:
    """
    config の experiment.output_dir から実験の保存場所を求める関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    roots: list[Path]
        プロジェクトの中の実験の保存場所 (重なりは 1 つに)
    notes: list[str]
        読まない保存場所の理由
    """
    # プロジェクトの中で, 途中にリンクの無い保存場所だけを読む (決まった
    # 場所の外を読まないため)
    roots: list[Path] = []
    notes: list[str] = []
    for value in output_values(project):
        if "${" in value or "://" in value:
            notes.append(f"実験の保存場所 {value} は参照か URL なので読みません。")
            continue
        try:
            raw = Path(os.path.normpath(project / Path(value).expanduser()))
            root = raw.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if not root.is_relative_to(project) or root == project:
            notes.append(
                f"実験の保存場所 {value} が学習のプロジェクトの外か、"
                "学習のプロジェクトそのものなので読みません。"
            )
            continue
        if root != raw:
            notes.append(
                f"実験の保存場所 {value} の途中にリンクがあるので読みません。"
            )
            continue
        if root.is_dir() and root not in roots:
            roots.append(root)

    return roots, notes


def child_dirs(folder: Path) -> list[Path]:
    """
    リンクでない子のディレクトリを返す関数

    Parameters
    ----------
    folder: Path
        ディレクトリ

    Returns
    ----------
    children: list[Path]
        名前の順の子のディレクトリ (読めなければ空)
    """
    # リンクはたどらない (保存場所の外を読まないため)
    try:
        children = sorted(
            child for child in folder.iterdir()
            if not child.is_symlink() and child.is_dir()
        )
    except OSError:
        children = []

    return children


def is_run_dir(path: Path) -> bool:
    """
    ML-Found の実験のディレクトリ (config.yaml と source.yaml を持つ) か

    Parameters
    ----------
    path: Path
        ディレクトリ

    Returns
    ----------
    found: bool
        実験のディレクトリなら真
    """
    found = all(
        (path / file).is_file() and not (path / file).is_symlink()
        for file in RUN_FILES
    )

    return found


def copy_reason(record: dict[str, Any]) -> Optional[str]:
    """
    source.yaml の model_spec から, コピーを開けない理由を返す関数

    Parameters
    ----------
    record: dict[str, Any]
        source.yaml の model_spec (無ければ空)

    Returns
    ----------
    reason: Optional[str]
        写した記録が無い理由 (写した場合は None)
    """
    # 欄の無い古い記録と, 知らない値も写していないものとして読む
    status = record.get("status")
    if not record or status is None:
        return "定義のコピーの記録がありません。"
    if status == "copied" and isinstance(record.get("sha256"), str):
        return None
    reason = COPY_REASONS.get(str(status), "定義をコピーしていません。")

    return reason


def spec_record(run_dir: Path) -> dict[str, Any]:
    """
    実験の source.yaml の model_spec を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    record: dict[str, Any]
        source.yaml の model_spec (無い, 読めない場合は空)
    """
    record = section(read_record(run_dir / "source.yaml"), "model_spec")

    return record


def read_copy(
    run_dir: Path, record: dict[str, Any]
) -> tuple[Optional[bytes], Optional[str]]:
    """
    実験の定義のコピーを読み, 記録の sha256 と合うかを確かめる関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    record: dict[str, Any]
        source.yaml の model_spec (spec_record で読んだもの)

    Returns
    ----------
    data: Optional[bytes]
        コピーの中身 (開けない場合は None)
    reason: Optional[str]
        開けない理由 (開ける場合は None)
    """
    # 学習を始めたときの定義かは, ファイルがあることでなく記録で見分ける
    # (ML-Found の docs/FORMAT.md)
    reason = copy_reason(record)
    if reason is not None:
        return None, reason
    path = run_dir / SPEC_COPY
    try:
        found = path.lstat()
    except FileNotFoundError:
        return None, f"{SPEC_COPY} がありません。"
    except OSError:
        return None, f"{SPEC_COPY} を読めません。"
    if stat.S_ISLNK(found.st_mode):
        return None, f"{SPEC_COPY} がシンボリックリンクです。"
    if not stat.S_ISREG(found.st_mode):
        return None, f"{SPEC_COPY} が通常のファイルではありません。"
    if found.st_size > MAX_SPEC_BYTES:
        return None, f"{SPEC_COPY} が 16 MiB を超えています。"
    data = read_plain(path, MAX_SPEC_BYTES)
    if data is None:
        return None, f"{SPEC_COPY} を読めません。"
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        return None, (
            f"{SPEC_COPY} の中身が記録 (学習を始めたときの定義) と違います。"
        )

    return data, None


def parse_copy(data: bytes) -> dict[str, Any]:
    """
    コピーの中身を定義として読む関数

    Parameters
    ----------
    data: bytes
        コピーの中身

    Returns
    ----------
    spec: dict[str, Any]
        定義 (バージョンを今のバージョンに直したもの)

    Raises
    ----------
    ValueError
        YAML の別名を使う, 入れ子が深すぎる, YAML として読めない, 定義と
        して読めない場合
    """
    # 別名 (&a と *a) と深い入れ子は読む前の字句の段で断つ (自分を指す別名,
    # 別名を重ねて膨らむ定義, 深い入れ子で長く止まらないため. ML-Dashboard
    # がコピーを使う決まりと同じ)
    depth = 0
    try:
        for event in yaml.parse(data, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.AliasEvent):
                raise ValueError(
                    "YAML のエイリアス (*) を使っているため開きません。"
                )
            if isinstance(event, OPEN_EVENTS):
                depth += 1
                if depth > MAX_SPEC_DEPTH:
                    raise ValueError(
                        f"入れ子が {MAX_SPEC_DEPTH} 段を超えるので、YAML "
                        "として読めません。"
                    )
            elif isinstance(event, CLOSE_EVENTS):
                depth -= 1
        raw = yaml.safe_load(data)
    except (yaml.YAMLError, RecursionError) as error:
        raise ValueError("YAML として読めません。") from error
    if not isinstance(raw, dict):
        raise ValueError("定義が辞書ではありません。")
    try:
        spec: dict[str, Any] = load_spec(raw)
    except (TypeError, KeyError, RecursionError) as error:
        raise ValueError(str(error)) from error
    check_plain(spec)
    for key in ("inputs", "nodes", "outputs"):
        if key in spec and not isinstance(spec[key], dict):
            raise ValueError(f"{key} が辞書ではありません。")

    return spec


def check_plain(value: Any, depth: int = 0) -> None:
    """
    定義が JSON にできる値 (辞書は文字のキー) だけでできているかを確かめる関数

    Parameters
    ----------
    value: Any
        確かめる値
    depth: int
        今の入れ子の深さ

    Raises
    ----------
    ValueError
        文字でないキーや, JSON にできない値 (バイト列, 日付など) を含む場合
    """
    if depth > MAX_SPEC_DEPTH:
        raise ValueError("入れ子が深すぎます。")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("文字列でないキーがあります。")
            check_plain(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            check_plain(item, depth + 1)
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError("JSON に変換できない値があります。")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON に変換できない数値があります。")


def suggested_name(spec_path: Optional[str], run: str) -> str:
    """
    保存する名前の候補を決める関数

    Parameters
    ----------
    spec_path: Optional[str]
        コピーした元の定義の場所
    run: str
        実験 (<名前>/<日付>/<時刻>)

    Returns
    ----------
    name: str
        元の定義の名前, 無ければ実験の名前 (どちらも規則に合わなければ
        model)
    """
    # コピーから起動し直した実験の元は model_spec.yaml なので実験の名前に
    stem = Path(spec_path).stem if spec_path else ""
    for candidate in (stem, run.split("/")[0]):
        if candidate != "model_spec" and NAME_PATTERN.fullmatch(candidate):
            return candidate
    name = "model"

    return name


def updated_time(run_dir: Path) -> Optional[str]:
    """
    一覧に出す実験の更新時刻を求める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    stamp: Optional[str]
        定義のコピーがリンクでない普通のファイルならその更新時刻, そうで
        なければ実験のディレクトリの更新時刻
    """
    # コピーは lstat で見て, リンクはたどらない (他の読みと同じ決まり)
    try:
        found = (run_dir / SPEC_COPY).lstat()
    except OSError:
        found = None
    if found is None or not stat.S_ISREG(found.st_mode):
        stamp = modified_at(run_dir)
        return stamp
    moment = dt.datetime.fromtimestamp(found.st_mtime)
    stamp = moment.astimezone().isoformat(timespec="seconds")

    return stamp


def experiment_entry(
    root: Path, run_dir: Path, record: dict[str, Any],
    reason: Optional[str]
) -> ExperimentEntry:
    """
    実験のディレクトリ 1 つを一覧の 1 件にする関数

    Parameters
    ----------
    root: Path
        実験の保存場所
    run_dir: Path
        実験のディレクトリ
    record: dict[str, Any]
        source.yaml の model_spec (spec_record で読んだもの)
    reason: Optional[str]
        コピーを開けない理由 (開ける場合は None)

    Returns
    ----------
    entry: ExperimentEntry
        実験と, 定義のコピーを開けるか
    """
    run = run_dir.relative_to(root).as_posix()
    spec_path = record.get("path")
    spec = spec_path if isinstance(spec_path, str) else None
    state = read_record(run_dir / "run.json")
    status = state.get("status") if isinstance(state, dict) else None
    entry = ExperimentEntry(
        run=run, root=str(root), path=str(run_dir), spec=spec,
        name=suggested_name(spec, run),
        status=status if isinstance(status, str) else None,
        updated_at=updated_time(run_dir),
        usable=reason is None, reason=reason
    )

    return entry


def walk_runs(roots: list[Path], notes: list[str]) -> Iterator[
    tuple[Path, Path]
]:
    """
    実験の保存場所の 3 段を辿り, 実験のディレクトリを返す関数

    Parameters
    ----------
    roots: list[Path]
        実験の保存場所
    notes: list[str]
        辿る数の上限で打ち切った知らせを足すリスト

    Returns
    ----------
    runs: Iterator[tuple[Path, Path]]
        保存場所と実験のディレクトリ
    """
    # 辿るディレクトリの数に上限 (大きな保存場所で長く止まらないため)
    visits = 0
    for root in roots:
        level = [root]
        for _ in range(RUN_DEPTH):
            next_level: list[Path] = []
            for folder in level:
                for child in child_dirs(folder):
                    visits += 1
                    if visits > MAX_VISITS:
                        notes.append(
                            f"フォルダの数が {MAX_VISITS} を超えるため、"
                            "途中までの実験だけを表示します。"
                        )
                        return
                    next_level.append(child)
            level = next_level
        for run_dir in level:
            if is_run_dir(run_dir):
                yield root, run_dir


def find_experiments(project: Path) -> ExperimentList:
    """
    プロジェクトの実験を探す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    found: ExperimentList
        実験の保存場所と, 新しい順の実験
    """
    # 実験のディレクトリは <保存場所>/<名前>/<日付>/<時刻>/ で, config と
    # source.yaml を持つもの (ML-Found の形)
    roots, notes = output_roots(project)
    # source.yaml は実験 1 件ごとに 1 回だけ読む
    entries: list[ExperimentEntry] = []
    for root, run_dir in walk_runs(roots, notes):
        record = spec_record(run_dir)
        entries.append(
            experiment_entry(
                root, run_dir, record, read_copy(run_dir, record)[1]
            )
        )
    entries.sort(key=lambda entry: entry.updated_at or "", reverse=True)
    found = ExperimentList(
        project=str(project), roots=[str(root) for root in roots],
        experiments=entries, notes=notes
    )

    return found


def find_run(
    project: Path, run: str, root_text: Optional[str]
) -> tuple[Path, Path]:
    """
    保存場所の 3 段を名前で辿り, 一覧の run の実験のディレクトリを探す関数

    送られた文字は, 保存場所の中の子のディレクトリの名前と比べるだけで, 場所
    を組み立てない

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    run: str
        <名前>/<日付>/<時刻>
    root_text: Optional[str]
        実験の保存場所 (無ければ全ての保存場所から探す)

    Returns
    ----------
    found: tuple[Path, Path]
        保存場所と実験のディレクトリ

    Raises
    ----------
    HTTPException
        無い場合は 404, 保存場所が複数で run が重なり保存場所を送っていない
        場合は 409
    """
    parts = run.split("/")
    roots, _ = output_roots(project)
    if root_text is not None:
        roots = [root for root in roots if str(root) == root_text]
    matches: list[tuple[Path, Path]] = []
    if len(parts) == RUN_DEPTH:
        for root in roots:
            folder: Optional[Path] = root
            for part in parts:
                assert folder is not None
                folder = next(
                    (child for child in child_dirs(folder)
                     if child.name == part), None
                )
                if folder is None:
                    break
            if folder is not None and is_run_dir(folder):
                matches.append((root, folder))
    if not matches:
        raise HTTPException(404, f"実験 {run} が見つかりません。")
    if len(matches) > 1:
        raise HTTPException(
            409, f"実験 {run} が複数の保存場所にあります。保存場所を選んでください。"
        )
    found = matches[0]

    return found


@router.post("/project/experiments")
def list_experiments(body: PathBody) -> ExperimentList:
    """
    プロジェクトの実験と, 定義のコピーを開けるかの一覧を返す関数

    Parameters
    ----------
    body: PathBody
        プロジェクトのディレクトリか問題の設定のファイル

    Returns
    ----------
    found: ExperimentList
        実験の保存場所と, 新しい順の実験
    """
    found = find_experiments(project_dir(body.path))

    return found


@router.post("/project/model/read")
def read_project_model(body: PathBody) -> ProjectModel:
    """
    プロジェクトの保存先の定義を読む関数 (ML-Studio で選んだ問題の定義を
    開くため)

    Parameters
    ----------
    body: PathBody
        プロジェクトのディレクトリか問題の設定のファイル

    Returns
    ----------
    found: ProjectModel
        既定の保存先と, あればその定義 (バージョンを今のバージョンに直したもの)

    Raises
    ----------
    HTTPException
        保存先を決められない場合は保存先を決めるときと同じ, 保存先を
        開けないか定義として読めない場合は 422
    """
    target = resolve_target(body.path)
    if not target.exists:
        return ProjectModel(path=target.path, exists=False)
    path = Path(target.path)
    data = read_plain(path, MAX_SPEC_BYTES)
    if data is None:
        raise HTTPException(
            422, f"{path.name} を開けません。シンボリックリンク、通常でない"
            "ファイル、16 MiB を超えるファイル、読めないファイルのいずれか"
            "です。"
        )
    try:
        spec = parse_copy(data)
    except ValueError as error:
        raise HTTPException(
            422, f"{path.name} を定義として読めません: {error}"
        ) from error
    found = ProjectModel(path=target.path, exists=True, spec=spec)

    return found


@router.post("/project/experiment-spec")
def open_experiment_spec(body: ExperimentBody) -> ExperimentSpec:
    """
    実験の定義のコピーを読む関数

    Parameters
    ----------
    body: ExperimentBody
        プロジェクトの場所, 実験と保存場所

    Returns
    ----------
    opened: ExperimentSpec
        定義と保存する名前の候補

    Raises
    ----------
    HTTPException
        実験が無い場合は 404, 保存場所が重なる場合は 409, コピーを開けないか
        定義として読めない場合は 422
    """
    root, run_dir = find_run(project_dir(body.path), body.run, body.root)
    record = spec_record(run_dir)
    data, reason = read_copy(run_dir, record)
    if data is None:
        raise HTTPException(422, f"実験 {body.run} の定義を開けません: {reason}")
    try:
        spec = parse_copy(data)
    except ValueError as error:
        raise HTTPException(
            422, f"実験 {body.run} の定義を読めません: {error}"
        ) from error
    entry = experiment_entry(root, run_dir, record, None)
    opened = ExperimentSpec(
        name=entry.name, spec=spec, run=entry.run, path=entry.path
    )

    return opened
