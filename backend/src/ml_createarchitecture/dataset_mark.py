"""
モデルの定義の隣に残す, データセットの目印

定義を保存するときに, 元にしたデータセットの dataset.yaml の sha256 と,
モデルの入力と出力に関わる値の sha256 を models/<名前>.dataset.json に残す.
データセットの要らない問題では, データセットの代わりに, 問題の設定の答えの
うちモデルの定義の形に効くもののバージョン (ML-Quest の
model_answer_version) を残す. 定義の中には入れない (ML-ModelControl が
知らない項目をエラーにし, 定義の sha256 も替わるため). 進みが, データ
セットか問題の設定が変わった後に定義が古いかを比べるために読む
"""

import hashlib
import json
import os
import stat
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

from ml_createarchitecture.store import FILE_MODE

# 目印のファイルの拡張子 (YAML でない. 学習・評価の段階が models/ の下の YAML
# を定義の候補に並べるため)
MARK_SUFFIX = ".dataset.json"

# データセットのディレクトリが持つ説明のファイルの名前
DATASET_FILE = "dataset.yaml"

# 一定の大きさずつ読む大きさ
CHUNK_BYTES = 1 << 20

# 目印のファイルとして読む大きさの上限
MAX_MARK_BYTES = 1 << 16

# 末尾が区切りの書き方 (table.csv/) はディレクトリの書き方
TRAILING_SEPARATORS = ("/", "/.", os.sep, os.sep + ".")

# 目印の形のバージョン
MARK_VERSION = 1

# 使い回す sha256 をキャッシュする数の上限
CACHE_LIMIT = 64


def open_regular(path: Path) -> tuple[Optional[int], Optional[str]]:
    """
    普通のファイルを待たずに開く関数

    FIFO で止まらないよう O_NONBLOCK で開き, 開いたものが普通のファイルか
    を開いた後に確かめる (確かめた後の入れ替えに備えるため)

    Parameters
    ----------
    path: Path
        ファイルの場所 (リンクは辿る)

    Returns
    ----------
    fd: Optional[int]
        開いた記述子 (開けなかった場合は None)
    reason: Optional[str]
        開けなかった理由 (missing, invalid, not_file, unreadable)
    """
    # 開けない理由の分類
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except ValueError:
        return None, "invalid"
    except OSError:
        return None, "unreadable"

    # 普通のファイルでなければ閉じる処理
    try:
        regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        os.close(fd)
        return None, "unreadable"
    if not regular:
        os.close(fd)
        return None, "not_file"

    return fd, None


def hash_file(path: Path) -> tuple[Optional[str], Optional[str]]:
    """
    普通のファイルの中身の sha256 を, 全体を持たずに求める関数

    Parameters
    ----------
    path: Path
        ファイルの場所 (リンクは辿る)

    Returns
    ----------
    sha256: Optional[str]
        中身の SHA-256 (16 進の小文字), 求められなかった場合は None
    reason: Optional[str]
        求められなかった理由 (missing, invalid, not_file, unreadable),
        求めた場合は None
    """
    # 一定の大きさずつ読み, 途中のエラーは読めないものと判定
    fd, reason = open_regular(path)
    if fd is None:
        return None, reason
    digest = hashlib.sha256()
    try:
        while chunk := os.read(fd, CHUNK_BYTES):
            digest.update(chunk)
    except (OSError, ValueError):
        return None, "unreadable"
    finally:
        os.close(fd)

    return digest.hexdigest(), None


def climb_reason(path: Path) -> Optional[str]:
    """
    正規化する前の場所の .. が, OS の辿り方と同じ場所に上がるかを確かめる
    関数

    Parameters
    ----------
    path: Path
        正規化する前の絶対パス

    Returns
    ----------
    reason: Optional[str]
        .. の直前がリンクなら link (正規化で .. を消すと OS が開く場所と
        違う場所を求めるため), 無いかディレクトリでなければ missing. 問題が
        無ければ None
    """
    # 先頭から 1 つずつ辿り, .. の直前の場所を確認
    current = Path(path.anchor)
    for part in path.parts[1:]:
        if part != "..":
            current = current / part
            continue
        if current.is_symlink():
            return "link"
        if not current.is_dir():
            return "missing"
        current = current.parent

    return None


def dataset_target(
    value: str, project: Path
) -> tuple[Optional[Path], Optional[str]]:
    """
    データセットの場所から, sha256 を求めるファイルの場所を決める関数

    ディレクトリは中の dataset.yaml, ファイル 1 つのデータセットはその
    ファイル自身にする

    Parameters
    ----------
    value: str
        データセットの場所 (相対ならプロジェクトから. ~ から書ける)
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    target: Optional[Path]
        求めるファイルの場所, 決められなかった場合は None
    reason: Optional[str]
        決められなかった理由 (missing, invalid, not_file, unreadable)
    """
    # リンクの後の .. は正規化で別の場所になるので求めない
    try:
        raw = Path(value).expanduser()
        if not raw.is_absolute():
            raw = project / raw
        reason = climb_reason(raw)
        path = Path(os.path.normpath(raw))
        is_dir = path.is_dir()
    except ValueError:
        return None, "invalid"
    except (OSError, RuntimeError):
        return None, "unreadable"
    if reason == "link":
        return None, "invalid"
    if reason is not None:
        return None, reason

    # 末尾が区切りの書き方はディレクトリの書き方なので, ファイルがあっても
    # 普通のファイルとは見なさない
    if not is_dir and value.endswith(TRAILING_SEPARATORS):
        return None, "not_file" if path.exists() else "missing"
    target = path / DATASET_FILE if is_dir else path

    return target, None


def dataset_sha256(
    value: str, project: Path
) -> tuple[Optional[str], Optional[str]]:
    """
    データセットの場所から, 目印にする sha256 を求める関数

    ディレクトリは中の dataset.yaml, ファイル 1 つのデータセットはその
    ファイルの中身の sha256 にする

    Parameters
    ----------
    value: str
        データセットの場所 (相対ならプロジェクトから. ~ から書ける)
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    sha256: Optional[str]
        中身の SHA-256, 求められなかった場合は None
    reason: Optional[str]
        求められなかった理由 (missing, invalid, not_file, unreadable)
    """
    target, reason = dataset_target(value, project)
    if target is None:
        return None, reason

    return hash_file(target)


# 求めた sha256 を, 場所と ino と大きさと更新の時刻と状態の変わった時刻が
# 同じ間だけ使い回す入れ物. 状態の変わった時刻 (ctime) は utime で戻せない
# ので, 時刻の刻みが粗くても同じ大きさの書き換えを見逃さない. 上限を超えたら
# 古い順に捨て, 排他で同時の要求でも壊れない
class Sha256Cache:
    def __init__(self, limit: int = CACHE_LIMIT):
        # キャッシュする数の上限
        self.limit = limit
        self.lock = threading.Lock()
        self.items: OrderedDict[tuple[str, int, int, int, int], str] = (
            OrderedDict()
        )

    @staticmethod
    def make_key(target: Path) -> tuple[str, int, int, int, int]:
        """
        ファイルの今の状態から鍵を作る関数

        Parameters
        ----------
        target: Path
            ファイルの場所 (リンクは辿る)

        Returns
        ----------
        key: tuple[str, int, int, int, int]
            解決後の場所, ino, 大きさ, 更新の時刻 (ns), 状態の変わった時刻
            (ns)

        Raises
        ----------
        OSError
            普通のファイルでないか, 状態を読めない場合
        """
        info = os.stat(target)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("通常のファイルではありません")
        key = (
            os.path.realpath(target), info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns
        )

        return key

    def sha256(
        self, value: str, project: Path
    ) -> tuple[Optional[str], Optional[str]]:
        """
        dataset_sha256 と同じ結果を, 使い回せるなら読まずに返す関数

        Parameters
        ----------
        value: str
            データセットの場所
        project: Path
            プロジェクトのディレクトリ

        Returns
        ----------
        sha256: Optional[str]
            中身の SHA-256, 求められなかった場合は None
        reason: Optional[str]
            求められなかった理由 (dataset_sha256 と同じ)
        """
        target, reason = dataset_target(value, project)
        if target is None:
            return None, reason

        # 鍵を作れない場合は読んで理由を得る (結果はキャッシュしない)
        try:
            key = self.make_key(target)
        except (OSError, ValueError):
            return hash_file(target)
        with self.lock:
            found = self.items.get(key)
            if found is not None:
                self.items.move_to_end(key)
                return found, None

        # 読んだ後の鍵が前と同じときだけキャッシュする (読む間の書き換えをキャッシュしない)
        sha256, reason = hash_file(target)
        if sha256 is None:
            return sha256, reason
        try:
            after = self.make_key(target)
        except (OSError, ValueError):
            return sha256, reason
        if after == key:
            with self.lock:
                self.items[key] = sha256
                self.items.move_to_end(key)
                while len(self.items) > self.limit:
                    self.items.popitem(last=False)

        return sha256, reason


def mark_path(spec_path: Path) -> Path:
    """
    モデルの定義の隣の目印のファイルの場所を返す関数

    Parameters
    ----------
    spec_path: Path
        モデルの定義のファイル (models/<名前>.yaml)

    Returns
    ----------
    path: Path
        models/<名前>.dataset.json
    """
    path = spec_path.with_name(spec_path.stem + MARK_SUFFIX)

    return path


def remove_mark(spec_path: Path) -> None:
    """
    定義の隣の目印を消す関数 (無いか消せなければ何もしない)

    Parameters
    ----------
    spec_path: Path
        モデルの定義のファイル

    Returns
    ----------
    None
    """
    # 消せない場合は目印の中の定義の sha256 が合わず無視される
    try:
        mark_path(spec_path).unlink(missing_ok=True)
    except OSError:
        pass


def write_mark(
    spec_path: Path, dataset: Optional[str], project: Path,
    inputs: Optional[str] = None, answers: Optional[str] = None,
    output: Optional[dict[str, Any]] = None,
    spec_sha256: Optional[str] = None
) -> Optional[str]:
    """
    書いた定義の隣に, データセットの目印を残す関数

    データセットを読めない場合は目印を残さず前の目印を消し (読めない通知は
    骨組みの約束の確認が出す), 目印を書けない場合は前の目印を消して理由を
    返す. どちらも例外は出さない (保存を落とさない). データセットの要らない
    問題では, データセットの代わりにモデルの定義の形に効く答えのバージョン
    を残す

    Parameters
    ----------
    spec_path: Path
        書いたモデルの定義のファイル
    dataset: Optional[str]
        記録のデータセットの場所 (無ければ目印を残さない)
    project: Path
        プロジェクトのディレクトリ
    inputs: Optional[str] = None
        モデルの入力と出力に関わる値の sha256 (求められなければ None で,
        目印に残さない)
    answers: Optional[str] = None
        データセットの要らない問題の, モデルの定義の形に効く答えの
        バージョン (データセットの要る問題と, 求められない場合は None)
    output: Optional[dict[str, Any]] = None
        列の予測の問題で, 書いた定義から出力の形を推定した結果 (進みが
        推定せずに形を比べるため. 無ければ残さない)
    spec_sha256: Optional[str] = None
        output を求めたときに読んだ定義の中身の sha256 (無ければ定義の
        ファイルを読んで求める. 推定の結果と同じ中身を指すため)

    Returns
    ----------
    note: Optional[str]
        目印を書けなかった理由の文 (残した場合と, 残さない場合は None)
    """
    # データセットの記録も答えのバージョンも無い場合は前の目印の削除だけ
    if not dataset and answers is None:
        remove_mark(spec_path)
        return None

    # 書いた定義の sha256 は, 書いたファイルを読んで求める (学習・評価の
    # 段階が求める値と同じにするため)
    sha256, _ = dataset_sha256(dataset, project) if dataset else (None, None)
    if spec_sha256 is None:
        spec_sha256, _ = hash_file(spec_path)
    if (dataset and sha256 is None) or spec_sha256 is None:
        remove_mark(spec_path)
        return None
    record: dict[str, Any] = {
        "format_version": MARK_VERSION,
        "dataset": (
            {"path": dataset, "sha256": sha256} if dataset else None
        ),
        "spec_sha256": spec_sha256,
    }
    if inputs is not None:
        record["inputs_sha256"] = inputs
    if answers is not None:
        record["model_answer_version"] = answers
    if output is not None and dataset:
        record["output_shape"] = output
    target = mark_path(spec_path)
    temp: Optional[str] = None
    try:
        # 隣がリンクなら書かない (リンクの先を書き換えないため)
        if target.is_symlink():
            raise OSError("シンボリックリンクです")
        handle, temp = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.stem}.", suffix=".tmp"
        )
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, indent=2))
            file.write("\n")
        os.chmod(temp, FILE_MODE)
        Path(temp).replace(target)
    except OSError as error:
        remove_mark(spec_path)
        return f"データセットの記録を書けません: {error}"
    finally:
        # 置き換えた後も失敗した後も一時ファイルは残さない
        if temp is not None:
            Path(temp).unlink(missing_ok=True)

    return None


def read_mark(spec_path: Path) -> Optional[dict[str, Any]]:
    """
    定義の隣の目印を, 今の定義の目印として読む関数

    目印が無い, 読めない, 形が違う, 目印と一緒に書いた定義の sha256 が今の定義
    と合わない (定義を他で書き換えた) 場合は, 目印が無いものとして None

    Parameters
    ----------
    spec_path: Path
        モデルの定義のファイル

    Returns
    ----------
    dataset: Optional[dict[str, Any]]
        データセットの目印 (path, sha256 と, 入力と出力に関わる値の
        sha256 の inputs と, モデルの定義の形に効く答えのバージョンの
        answers と, 出力の形を推定した結果の output. データセットを
        残していない目印は path と sha256 が None. inputs, answers と output
        は残していなければ None). 目印が無い場合は None
    """
    # 小さいファイルだけを待たずに読む
    fd, _ = open_regular(mark_path(spec_path))
    if fd is None:
        return None
    try:
        data = os.read(fd, MAX_MARK_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) > MAX_MARK_BYTES:
        return None
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None

    # 形と今の定義の目印かの確認
    if not isinstance(record, dict):
        return None
    # データセットの形の確認 (答えのバージョンを残した目印は null も可)
    dataset = record.get("dataset")
    answers = record.get("model_answer_version")
    answers = answers if isinstance(answers, str) else None
    if dataset is None and answers is not None:
        dataset = {"path": None, "sha256": None}
    elif not (
        isinstance(dataset, dict)
        and isinstance(dataset.get("path"), str)
        and isinstance(dataset.get("sha256"), str)
    ):
        return None
    if (
        type(record.get("format_version")) is not int
        or record["format_version"] != MARK_VERSION
        or not isinstance(record.get("spec_sha256"), str)
    ):
        return None
    current, _ = hash_file(spec_path)
    if current is None or current != record["spec_sha256"]:
        return None

    # 入力と出力に関わる値と出力の形は無くてもよい (残せなかった目印と,
    # 欄を足す前の目印)
    inputs = record.get("inputs_sha256")

    return {
        "path": dataset["path"],
        "sha256": dataset["sha256"],
        "inputs": inputs if isinstance(inputs, str) else None,
        "answers": answers,
        "output": output_shape(
            record.get("output_shape"), record["spec_sha256"]
        ),
    }


def output_shape(value: Any, spec_sha256: str) -> Optional[dict[str, Any]]:
    """
    目印に残した推定の結果 (出力の形) を, 中身の形を確かめて取り出す関数

    Parameters
    ----------
    value: Any
        目印の output_shape の値
    spec_sha256: str
        目印の spec_sha256 (結果に添え, 進みが読んだ定義と同じ中身かを
        確かめる)

    Returns
    ----------
    output: Optional[dict[str, Any]]
        name, value (kind と shape を持つ辞書か None), error, reason,
        basis (推定の土台) と spec_sha256. 無いか形の違う値は None (進みが
        推定し直す)
    """
    # 形の違う値は残していないものと同じ (推定し直せば正しい答えになる)
    if not isinstance(value, dict):
        return None
    inferred = value.get("value")
    reason = value.get("reason")
    if (
        not isinstance(value.get("name"), str)
        or type(value.get("error")) is not bool
        or not (reason is None or isinstance(reason, str))
        or not (inferred is None or isinstance(inferred, dict))
        or not isinstance(value.get("basis"), str)
    ):
        return None
    output = {
        "name": value["name"], "value": inferred, "error": value["error"],
        "reason": reason, "basis": value["basis"],
        "spec_sha256": spec_sha256,
    }

    return output
