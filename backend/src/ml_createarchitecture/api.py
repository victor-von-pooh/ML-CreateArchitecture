import importlib
import re
import threading
from pathlib import Path
from typing import Annotated, Any, Optional

from fastapi import APIRouter, HTTPException, Request
from ml_found.experiment import RUN_STATUS_NAMES, UNKNOWN_RUN_STATUS_NAME
from ml_modelcontrol import (
    ARG_NAMES,
    LICENSE_STATUS_NAMES,
    SpecError,
    build_model,
    describe_units,
    dump_spec,
    export_python,
    get_unit,
    infer,
    list_examples,
    load_example,
    load_spec,
    pretrained_info,
    validate,
)
from ml_modelcontrol.pretrained import gated_error, loads_weights
from pydantic import AfterValidator, BaseModel

from ml_createarchitecture.settings import MODULES_ENV
from ml_createarchitecture.store import (
    ModelError,
    ModelNotFoundError,
    ModelStore,
)

router = APIRouter()

# ML-ModelControl が部品を使えない理由に書く, ライブラリの入れ方
LIBRARY_INSTALL = re.compile(r'pip install -e "\.\[(\w+)\]"')


def setup_words(text: str) -> str:
    """
    ML-ModelControl の文にあるライブラリの入れ方を, このアプリの入れ方に
    直す関数

    ML-ModelControl の文は, ML-ModelControl だけを使う場合の入れ方を案内する.
    このアプリは make setup で入れるので, 画面に出す前に直す

    Parameters
    ----------
    text: str
        ML-ModelControl の理由かエラーの文

    Returns
    ----------
    words: str
        入れ方を直した文. 既定の project も書く (EXTRAS を付けると既定が
        置き換わるため)
    """
    words = LIBRARY_INSTALL.sub(r'make setup EXTRAS="project \1"', text)

    return words


# 画面に出す ML-ModelControl の文
LibraryText = Annotated[str, AfterValidator(setup_words)]


class Issue(BaseModel):
    # エラーか注意か, 識別子, 説明, ノードの名前, 場所, 部分モデルの名前
    severity: str
    code: str
    message: LibraryText
    node: Optional[str] = None
    location: Optional[str] = None
    # 部分モデルの中のエラーの場合の部分モデルの名前
    subgraph: Optional[str] = None


class NodeResult(BaseModel):
    # 計算の結果 (ok, error, skipped), 出力ポートごとの形, パラメータ数, エラー
    status: str
    outputs: dict[str, Any] = {}
    params: int = 0
    trainable: int = 0
    error: Optional[LibraryText] = None


class CheckResult(BaseModel):
    # エラーと注意, 形の推定をしたか, ノードごとの結果, 出力の形, パラメータ数,
    # 上限を超えて計算しなかったか, 保存する形の YAML
    issues: list[Issue]
    inferred: bool
    ok: bool = False
    nodes: dict[str, NodeResult] = {}
    outputs: dict[str, Any] = {}
    params: Optional[int] = None
    trainable: Optional[int] = None
    estimated_only: bool = False
    yaml: str = ""


class SpecBody(BaseModel):
    # モデルの定義と, 形の推定もするか
    spec: dict[str, Any]
    infer: bool = True


class ExportBody(BaseModel):
    # モデルの定義と, 書き出すクラスの名前
    spec: dict[str, Any]
    class_name: str = "Model"


class ExportResult(BaseModel):
    # 書き出した Python のコード
    code: str


class ModelSummary(BaseModel):
    # 定義の名前と更新時刻
    name: str
    updated_at: str


class ModelFile(BaseModel):
    # 定義の名前と中身
    name: str
    spec: dict[str, Any]


def get_store(request: Request) -> ModelStore:
    """
    アプリに保存した定義のファイルの保存場所を取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: ModelStore
        定義のファイルの保存場所
    """
    store: ModelStore = request.app.state.store

    return store


# 形の推定で作る入力の例の要素数の上限 (大きすぎる形でメモリを使い切らない)
MAX_INPUT_ELEMENTS = 10_000_000


def input_too_large(spec: dict[str, Any]) -> Optional[str]:
    """
    入力の例の要素数が上限を超えるかを確かめる関数

    Parameters
    ----------
    spec: dict[str, Any]
        モデルの定義

    Returns
    ----------
    message: Optional[str]
        超える場合の説明, 超えない場合は None
    """
    # 入力ごとに形の要素数を掛け合わせて確認
    message = None
    inputs = spec.get("inputs")
    if not isinstance(inputs, dict):
        return message
    for name, value in inputs.items():
        shape = value.get("shape") if isinstance(value, dict) else None
        if not isinstance(shape, list):
            continue
        count = 1
        for size in shape:
            if isinstance(size, int) and size > 0:
                count *= size
        if count > MAX_INPUT_ELEMENTS:
            message = (
                f"入力 {name} の例の要素数 ({count}) が上限 "
                f"({MAX_INPUT_ELEMENTS}) を超えるので、形を推定しません。"
            )

    return message


@router.get("/units")
def list_units() -> list[dict[str, Any]]:
    """
    部品の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    units: list[dict[str, Any]]
        ML-ModelControl の部品ごとの名前, 説明, 引数, ポート
    """
    # 使えない部品の理由の入れ方は, このアプリの入れ方に直す
    units: list[dict[str, Any]] = [
        {**unit, "reason": setup_words(unit["reason"])}
        for unit in describe_units()
    ]

    return units


class AppInfo(BaseModel):
    # このアプリを動かしているユーザーのホームの実パス
    home: str


@router.get("/info")
def get_info() -> AppInfo:
    """
    画面が場所を ~ から書くための, このアプリを動かしているユーザーのホームを
    返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    info: AppInfo
        home (ホームの実パス. 記録や表示の場所は expanduser().resolve() なので,
        リンクを通るホームでも合うように解決する)
    """
    info = AppInfo(home=str(Path.home().resolve()))

    return info


class Names(BaseModel):
    # 画面に出すタスクの名前 (キーは問題の設定とデータセットの task)
    tasks: dict[str, str]
    # 画面に出す項目の種類の名前 (キーはデータセットの target_kind など)
    entries: dict[str, str]
    # 画面に出すデータの種類の名前 (キーはデータの kind. reactions など)
    kinds: dict[str, str]
    # 画面に出す学習済みの重みのライセンスの分類の名前 (キーは
    # pretrained_info の status)
    licenses: dict[str, str]
    # 画面に出す実験の状態の名前 (キーは run.json の status. 表に無い値と
    # 状態の分からない実験は unknown の名前)
    states: dict[str, str]
    # 画面に出す雛形の書き換える引数の名前 (キーは雛形の引数の名前)
    args: dict[str, str]


def library_names(module_name: str, table: str) -> dict[str, str]:
    """
    ライブラリの名前の表を読む関数

    Parameters
    ----------
    module_name: str
        表を持つライブラリ (ml_quest か ml_eda)
    table: str
        表の名前 (TASK_NAMES など)

    Returns
    ----------
    names: dict[str, str]
        キーから画面の名前. ライブラリが入っていない場合や, 表の無い
        古いバージョンの場合は空 (画面はキーをそのまま出す)
    """
    # 追加の依存 project で入れるので, 無くても他の画面は動くようにする
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return {}
    names = {
        str(key): str(value)
        for key, value in getattr(module, table, {}).items()
    }

    return names


def task_names() -> dict[str, str]:
    """
    ML-Quest のタスクの名前の表を読む関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict[str, str]
        task から画面の名前. ML-Quest が入っていない場合や, 表の無い
        古いバージョンの場合は空 (画面は task をそのまま出す)
    """
    names = library_names("ml_quest", "TASK_NAMES")

    return names


@router.get("/names")
def get_names() -> Names:
    """
    画面に出す名前の表を返す関数 (画面は名前の表を持たず, ここから読む)

    Parameters
    ----------
    None

    Returns
    ----------
    names: Names
        tasks (ML-Quest の TASK_NAMES), entries (ML-EDA の
        ENTRY_KIND_NAMES), kinds (ML-EDA の KIND_NAMES), licenses
        (ML-ModelControl の LICENSE_STATUS_NAMES), states (ML-Found の
        RUN_STATUS_NAMES と, unknown に UNKNOWN_RUN_STATUS_NAME), args
        (ML-ModelControl の ARG_NAMES)
    """
    names = Names(
        tasks=task_names(),
        entries=library_names("ml_eda", "ENTRY_KIND_NAMES"),
        kinds=library_names("ml_eda", "KIND_NAMES"),
        licenses=dict(LICENSE_STATUS_NAMES),
        states={**RUN_STATUS_NAMES, "unknown": UNKNOWN_RUN_STATUS_NAME},
        args=dict(ARG_NAMES),
    )

    return names


class CustomModule(BaseModel):
    # 起動の設定に書いたモジュールの名前と, 読み込んだ部品の名前
    name: str
    units: list[str]


class ModulesInfo(BaseModel):
    # 起動の設定の環境変数の名前と, 読み込んだモジュール (書いた順)
    env: str
    modules: list[CustomModule]


@router.get("/modules")
def list_custom_modules(request: Request) -> ModulesInfo:
    """
    起動の設定で読み込んだ自作の部品のモジュールを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    info: ModulesInfo
        環境変数の名前と, モジュールごとの部品の名前
    """
    loaded: dict[str, list[str]] = request.app.state.custom_modules
    info = ModulesInfo(
        env=MODULES_ENV,
        modules=[
            CustomModule(name=name, units=units)
            for name, units in loaded.items()
        ]
    )

    return info


@router.post("/check")
def check_spec(body: SpecBody) -> CheckResult:
    """
    モデルの定義を確かめ, エラーがなければ形を推定する関数

    Parameters
    ----------
    body: SpecBody
        モデルの定義と, 形の推定もするか

    Returns
    ----------
    result: CheckResult
        エラーと注意, ノードごとの形とパラメータ数, YAML
    """
    # 確かめて, エラーが無ければ形を推定 (エラーがある場合は確認の結果だけ)
    # 予期しないエラー (極端な形など) は, 定義全体のエラーとして返却
    try:
        result = run_check(body)
    except Exception as error:
        result = CheckResult(
            issues=[Issue(
                severity="error", code="check_failed",
                message=f"確認できません: {type(error).__name__}: {error}"
            )],
            inferred=False
        )

    return result


def run_check(body: SpecBody) -> CheckResult:
    """
    確認と形の推定を行う関数

    Parameters
    ----------
    body: SpecBody
        モデルの定義と, 形の推定もするか

    Returns
    ----------
    result: CheckResult
        エラーと注意, ノードごとの形とパラメータ数, YAML
    """
    # 定義として読めない場合と, 入力の例の要素数が大きすぎる場合は形を
    # 推定しない. 他のエラーがあっても, エラーのあるノードとその先を除いて
    # 推定する (組み立ての途中でも形を確かめられるように)
    issues = validate(body.spec)
    unreadable = any(issue["code"] == "invalid_spec" for issue in issues)
    yaml_text = ""
    if not unreadable:
        yaml_text = dump_spec(load_spec(body.spec))
    too_large = input_too_large(body.spec)
    if too_large is not None:
        issues.append({
            "severity": "warning", "code": "input_too_large",
            "message": too_large, "node": None, "location": "inputs"
        })
    if unreadable or not body.infer or too_large is not None:
        result = CheckResult(
            issues=[Issue(**issue) for issue in issues], inferred=False,
            yaml=yaml_text
        )
        return result
    inferred = infer(body.spec)
    result = CheckResult(
        issues=[Issue(**issue) for issue in inferred["issues"]],
        inferred=bool(inferred["nodes"]), ok=inferred["ok"],
        nodes={
            name: NodeResult(**value)
            for name, value in inferred["nodes"].items()
        },
        outputs=inferred["outputs"], params=inferred["params"],
        trainable=inferred["trainable"],
        estimated_only=inferred["estimated_only"], yaml=yaml_text
    )

    return result


@router.post("/export")
def export_spec(body: ExportBody) -> ExportResult:
    """
    モデルの定義から Python のコードを書き出す関数

    Parameters
    ----------
    body: ExportBody
        モデルの定義とクラスの名前

    Returns
    ----------
    result: ExportResult
        Python のコード
    """
    # 定義にエラーがある場合と, 書き出せない場合は 400
    try:
        code = export_python(body.spec, class_name=body.class_name)
    except (SpecError, ValueError, TypeError) as error:
        raise HTTPException(400, str(error)) from error
    result = ExportResult(code=code)

    return result


class PretrainedBody(BaseModel):
    # 部品の名前と引数の値
    unit: str
    params: dict[str, Any] = {}


class PretrainedInfo(BaseModel):
    # 学習済みの重みのライセンスの情報 (ML-ModelControl の pretrained_info).
    # 分類 (commercial, noncommercial, unknown), 警告するか, 画面に出す説明,
    # どこから読んだか, 推論パッケージに写せるか, 読んだバージョン, 作者, 表示の
    # 義務, 出どころの表記の例, 重みの大きさ (バイト数), パラメータ数,
    # 分からない理由の印, 分類の元 (配布元の記載なら source, 使う人の記載
    # なら user)
    unit: str
    library: str
    model: str
    hub_id: Optional[str] = None
    revision: Optional[str] = None
    pinned_revision: Optional[str] = None
    license: Optional[str] = None
    licenses: list[str] = []
    confirmed: bool = False
    status: str
    redistributable: bool
    gated: bool
    alert: bool
    message: str
    source: str
    url: Optional[str] = None
    author: Optional[str] = None
    attribution: str = ""
    credit: Optional[str] = None
    size_bytes: Optional[int] = None
    num_params: Optional[int] = None
    unknown_reason: Optional[str] = None
    basis: str = "source"


@router.post("/pretrained")
def read_pretrained(body: PretrainedBody) -> Optional[PretrainedInfo]:
    """
    ノードが読む学習済みの重みのライセンスを, 配布元から読んで返す関数

    結果は ML-ModelControl がプロセスの中にキャッシュするので, 同じモデルを何度
    選んでもネットワークは 1 回だけ使う

    Parameters
    ----------
    body: PretrainedBody
        部品の名前と引数の値

    Returns
    ----------
    info: Optional[PretrainedInfo]
        ライセンスの情報, 重みを読まない場合は null
    """
    # 登録簿に無い部品は 404 (情報を読む途中のエラーと分けるため先に確認)
    try:
        get_unit(body.unit)
    except KeyError as error:
        raise HTTPException(
            404, f"部品 {body.unit} が見つかりません。"
        ) from error
    found = pretrained_info(body.unit, body.params)
    info = None if found is None else PretrainedInfo(**found)

    return info


class WeightsBody(BaseModel):
    # モデルの定義
    spec: dict[str, Any]


class WeightsLicense(PretrainedInfo):
    # 外部の重みのライセンス (Hugging Face の保存場所から読む場合は部品が無い)
    unit: Optional[str] = None  # type: ignore[assignment]


class WeightsReport(BaseModel):
    # 外部の重みを読んだノード (部分モデルの中は . でつなぐ), 出どころ,
    # 合わない重みで止めるか, 読めた / 形の違う / 新しい / 使わない重みの
    # 数とキーの一部 (形の違うものはキー, ファイルの形, ノードの形),
    # ライセンス
    node: str
    source: str
    strict: bool
    loaded: int
    mismatched: int
    new: int
    unused: int
    mismatched_keys: list[list[Any]] = []
    new_keys: list[str] = []
    unused_keys: list[str] = []
    license: Optional[WeightsLicense] = None
    # 注意の文 (共有するパラメータをファイルから読まなかったなど)
    warnings: list[str] = []


class GatedInfo(BaseModel):
    # 申請制の重みを読めなかった理由 (no_token, invalid_token,
    # not_granted), 保存場所の名前, 配布元のページ
    reason: str
    hub_id: Optional[str] = None
    url: Optional[str] = None


class WeightsResult(BaseModel):
    # 読めたか, ノードごとの報告, 読めない場合のエラーメッセージ, 申請制の
    # 重みを読めなかった場合の理由
    ok: bool
    reports: list[WeightsReport] = []
    error: Optional[str] = None
    gated: Optional[GatedInfo] = None


# 外部の重みの読み込みを 1 つずつにする鍵 (大きな重みを並べて読まないため)
WEIGHTS_LOCK = threading.Lock()


def uses_weights(spec: dict[str, Any]) -> bool:
    """
    定義 (本体か部分モデル) のノードに外部の重み (weights) があるかを返す
    関数

    Parameters
    ----------
    spec: dict[str, Any]
        モデルの定義

    Returns
    ----------
    found: bool
        weights を持つノードがあれば True
    """
    # 本体と部分モデルのノードの確認
    graphs = [spec]
    subgraphs = spec.get("subgraphs")
    if isinstance(subgraphs, dict):
        graphs += list(subgraphs.values())
    nodes: list[Any] = []
    for graph in graphs:
        found_nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if isinstance(found_nodes, dict):
            nodes += list(found_nodes.values())
    found = any(
        isinstance(node, dict) and "weights" in node for node in nodes
    )

    return found


def too_large_to_build(spec: dict[str, Any]) -> Optional[str]:
    """
    確認 (POST /api/check) と同じ見積もりで, 組み立てるには大きすぎるかを
    確かめる関数

    Parameters
    ----------
    spec: dict[str, Any]
        モデルの定義

    Returns
    ----------
    message: Optional[str]
        大きすぎる場合の説明, 組み立ててよい場合は None
    """
    # 入力の例の要素数と, パラメータ数の上限 (形の推定と同じ) の確認.
    # 読めない定義は組み立てでエラーメッセージになるので, ここでは止めない
    message = input_too_large(spec)
    if message is not None:
        return message
    try:
        estimated = infer(spec)
    except Exception:
        return message
    if estimated["estimated_only"]:
        message = (
            f"パラメータ数 ({estimated['params']}) が形の推定の上限を超える"
            "ので、重みを読んで組み立てません。"
        )

    return message


@router.post("/weights")
def read_weights(body: WeightsBody, request: Request) -> WeightsResult:
    """
    定義を組み立てて外部の重みを読み, ノードごとの報告を返す関数

    ファイルとネットワークを使い重みも作るので, 編集のたびの確認では
    呼ばず, 画面のボタンを押したときだけ呼ぶ

    Parameters
    ----------
    body: WeightsBody
        モデルの定義
    request: Request
        リクエスト (相対のパスの元にする定義の保存場所を取り出す)

    Returns
    ----------
    result: WeightsResult
        読めたか, ノードごとの報告, 読めない場合のエラーメッセージ
    """
    # 外部の重みが無ければ組み立てない (学習済みの重みの取得を避けるため).
    # 読んでいる途中なら待たずに知らせる
    if not uses_weights(body.spec):
        result = WeightsResult(ok=True)
        return result
    # 確認と同じ大きさの見積もりで, 大きすぎるモデルは組み立てない
    too_large = too_large_to_build(body.spec)
    if too_large is not None:
        result = WeightsResult(ok=False, error=too_large)
        return result
    if not WEIGHTS_LOCK.acquire(blocking=False):
        result = WeightsResult(
            ok=False, error="別の重みを読み込んでいます。終わってから押して"
            "ください。"
        )
        return result

    # 相対のパスは定義の保存場所から (保存した定義の保存場所と同じ)
    # 定義のエラーと読み込みのエラーは, エラーメッセージとして返却
    base_dir = get_store(request).root
    try:
        model = build_model(body.spec, base_dir=base_dir)
    except SpecError as error:
        result = WeightsResult(ok=False, error=str(error))
        return result
    except Exception as error:
        result = build_error(error)
        return result
    finally:
        WEIGHTS_LOCK.release()
    result = WeightsResult(
        ok=True,
        reports=[WeightsReport(**item) for item in model.weights_report]
    )

    return result


def build_error(error: Exception) -> WeightsResult:
    """
    組み立てで起きたエラーを, 画面に出すエラーメッセージにする関数

    Parameters
    ----------
    error: Exception
        組み立てか重みの読み込みで起きたエラー

    Returns
    ----------
    result: WeightsResult
        読めなかった結果. 申請制の重みのエラーは, 型の名前を付けない日本語の
        理由と次にすること, 理由と配布元のページ. それ以外は型の名前を
        付けたエラーメッセージ
    """
    # ノードのエラー (NodeBuildError) は申請制のエラーを持ち, 文にノードの
    # 名前がある. 他の道 (外部の重みの hub など) は原因のエラーから探す
    gated = getattr(error, "gated", None)
    message = str(error)
    if gated is None:
        gated = gated_error(error)
        message = str(gated)
    if gated is None:
        result = WeightsResult(
            ok=False, error=f"{type(error).__name__}: {error}"
        )
        return result
    result = WeightsResult(
        ok=False, error=message,
        gated=GatedInfo(
            reason=gated.reason, hub_id=gated.hub_id, url=gated.url
        )
    )

    return result


class ExampleWeights(BaseModel):
    # 例の中で学習済みの重みを読むノード (部分モデルの中は . でつなぐ),
    # 部品の名前, 引数の値 (POST /api/pretrained にそのまま渡せるもの)
    node: str
    unit: str
    params: dict[str, Any] = {}


class ExampleSummary(BaseModel):
    # 例の名前と説明, 学習済みの重みを読むノード
    name: str
    description: str
    weights: list[ExampleWeights] = []


def example_weights(spec: dict[str, Any]) -> list[ExampleWeights]:
    """
    例の定義から, 学習済みの重みを読むノードを取り出す関数

    開く前にライセンスと大きさを出すための材料で, ネットワークは使わない
    (配布元の情報は画面が POST /api/pretrained で読む)

    Parameters
    ----------
    spec: dict[str, Any]
        例の定義

    Returns
    ----------
    weights: list[ExampleWeights]
        重みを読むノード (本体, 部分モデルの順)
    """
    # 本体と部分モデルのノードを, 部品の引数の値で重みを読むかを見て集める
    graphs = [("", spec.get("nodes") or {})]
    for sub, graph in (spec.get("subgraphs") or {}).items():
        graphs.append((f"{sub}.", (graph or {}).get("nodes") or {}))
    weights = []
    for prefix, nodes in graphs:
        for name, node in nodes.items():
            params = node.get("params") or {}
            try:
                unit = get_unit(node.get("unit", ""))
            except KeyError:
                continue
            if isinstance(params, dict) and loads_weights(unit, params):
                weights.append(ExampleWeights(
                    node=f"{prefix}{name}", unit=unit.name, params=params
                ))

    return weights


@router.get("/examples")
def list_example_models() -> list[ExampleSummary]:
    """
    ML-ModelControl に同梱した例のモデルの一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    examples: list[ExampleSummary]
        例の名前と説明, 学習済みの重みを読むノード
    """
    examples = [
        ExampleSummary(
            **item, weights=example_weights(load_example(item["name"]))
        )
        for item in list_examples()
    ]

    return examples


@router.get("/examples/{name}")
def get_example(name: str) -> ModelFile:
    """
    例のモデルの定義を読み込む関数

    Parameters
    ----------
    name: str
        例の名前

    Returns
    ----------
    model: ModelFile
        例の名前と定義
    """
    # 一覧に無い名前は 404
    try:
        spec = load_example(name)
    except KeyError as error:
        raise HTTPException(404, f"例 {name} が見つかりません。") from error
    model = ModelFile(name=name, spec=spec)

    return model


@router.get("/models")
def list_models(request: Request) -> list[ModelSummary]:
    """
    保存した定義の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    models: list[ModelSummary]
        名前と更新時刻 (新しい順)
    """
    models = [
        ModelSummary(**item) for item in get_store(request).list_models()
    ]

    return models


@router.get("/models/{name}")
def get_model(name: str, request: Request) -> ModelFile:
    """
    保存した定義を読み込む関数

    Parameters
    ----------
    name: str
        定義の名前
    request: Request
        リクエスト

    Returns
    ----------
    model: ModelFile
        定義の名前と中身
    """
    # 無いか読めない場合は 404
    try:
        spec = get_store(request).load(name)
    except ModelError as error:
        raise HTTPException(404, str(error)) from error
    model = ModelFile(name=name, spec=spec)

    return model


@router.put("/models/{name}")
def save_model(name: str, body: SpecBody, request: Request) -> ModelSummary:
    """
    定義を保存する関数 (エラーがあっても途中の状態として保存できる)

    Parameters
    ----------
    name: str
        定義の名前
    body: SpecBody
        モデルの定義
    request: Request
        リクエスト

    Returns
    ----------
    summary: ModelSummary
        保存した定義の名前と更新時刻
    """
    # 名前の規則に合わない場合と, バージョンの読めない定義は 400
    try:
        saved = get_store(request).save(name, body.spec)
    except ModelError as error:
        raise HTTPException(400, str(error)) from error
    summary = ModelSummary(**saved)

    return summary


@router.delete("/models/{name}", status_code=204)
def delete_model(name: str, request: Request) -> None:
    """
    保存した定義を消す関数

    Parameters
    ----------
    name: str
        定義の名前
    request: Request
        リクエスト

    Returns
    ----------
    None
    """
    # 名前の規則に合わない場合は 400, 無い場合は 404, 消せない場合は 500
    store = get_store(request)
    try:
        store.path_for(name)
    except ModelError as error:
        raise HTTPException(400, str(error)) from error
    try:
        store.delete(name)
    except ModelNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except ModelError as error:
        raise HTTPException(500, str(error)) from error
