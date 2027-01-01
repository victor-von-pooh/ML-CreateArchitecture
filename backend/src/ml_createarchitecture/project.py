"""
データセットとプロジェクトにつなぐ API

データセットの説明は ML-EDA, 問題の設定は ML-Quest を通して読む (他の段階
のファイルは, その約束を持つライブラリを通して読む決まり). どちらも追加の
依存 project で入る
"""

import copy
import datetime as dt
import functools
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, NamedTuple, Optional

import yaml
from fastapi import APIRouter, HTTPException, Request
from ml_modelcontrol import (
    ARG_NAMES,
    array_values,
    get_unit,
    infer,
    list_examples,
)
from ml_modelcontrol.spec import SUBGRAPH_PREFIX, parse_ref
from pydantic import BaseModel, Field, ValidationError

from ml_createarchitecture.dataset_mark import (
    DATASET_FILE,
    Sha256Cache,
    read_mark,
    remove_mark,
    write_mark,
)
from ml_createarchitecture.names import library_names
from ml_createarchitecture.parts import CURRENT_PART, part_names, scoped
from ml_createarchitecture.store import (
    NAME_PATTERN,
    ModelError,
    spec_text,
    write_atomic,
)
from ml_createarchitecture.unexpected import is_unexpected, leaks, message_of

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 進みが求めるデータセットの sha256 の使い回し (場所, 大きさ, 更新の時刻が
# 同じ間)
PROGRESS_SHA256 = Sha256Cache()

# 問題の識別子 (ML-Pathfinder と同じ 12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# 追加の依存の入れ方 (無い場合の案内)
SETUP_HINT = "make setup (EXTRAS を書く場合は project も含める)"

# 形の推定の例に使う, 決まらない次元 (バッチなど) の大きさ (1 はブロード
# キャストで形のエラーを見逃すので使わない)
EXAMPLE_SIZE = 4

# 問題の設定の記録が無いプロジェクトを見分ける config と, その既定の保存先
# (ML-Quest の骨組みの config の model.spec)
PROJECT_CONFIG = Path("configs/default/train.yaml")
DEFAULT_SPEC = Path("models/model.yaml")

# 名前で選ぶ保存先のディレクトリ (ML-Dashboard のモデルの定義の候補の場所)
MODELS_DIR = "models"

# プロジェクトのディレクトリの問題の設定 (ML-Pathfinder の保存場所でも同じ
# 名前)
PROBLEM_FILE = "problem.yaml"

# 読んだ問題の設定の記憶の上限 (問題の一覧が毎回, 全ての problem.yaml を読み直さない
# ため. これを超えたら全て捨てる)
PROBLEM_CACHE_LIMIT = 512

# 学習の設定を置くプロジェクトのディレクトリ (モデルの定義は書かない)
CONFIG_DIR = "configs"

# モデルの定義を書かない, プロジェクトの直下のディレクトリと理由 (ML-Quest
# が写したデータ, ML-EDA のデータセットと ML-Found の実験の保存場所)
RESERVED_DIRS = {
    "data": "コピーしたデータのフォルダ",
    "outputs": "データセットと実験のフォルダ",
}

# 出力を (件数,) か (件数, 数) に reshape して読む骨組みの型 (出力の大きさ
# をバッチの次元を除いた積で比べる. 他の骨組みは出力をそのまま使うので,
# (件数, 数) の 2 次元で比べる)
RESHAPED_SKELETONS = frozenset({"uplift", "price", "demand"})
# 列の予測の骨組みで, 出力の大きさをデータセットの出す値の数と比べる
# タスクと, その数の説明 (回帰と時系列の予測は 1)
COLUMN_TASKS = MappingProxyType({
    "classification": "クラスの数",
    "regression": "",
    "forecasting": "",
})

# 書けるモデルの定義の拡張子
SPEC_SUFFIXES = (".yaml", ".yml")

# ML-EDA がデータセットに書き出す, 当てはめたレシピのファイルの名前と,
# 音声の周波数をそろえる手順の名前
RECIPE_FILE = "recipe.yaml"
RESAMPLE_STEP = "resample"

# 他の段階のファイルを読めないときの例外 (ライブラリの中の形の崩れも
# 含む. 表を読む部品が無い場合は, 表を読む所で missing_reader が 501 に
# する)
READ_ERRORS = (
    OSError, ValueError, TypeError, KeyError, AttributeError,
    yaml.YAMLError
)

# 学習済みの重みを元に学ぶ作り方 (ML-Quest の作り方の値)
BASED_METHODS = ("head", "partial", "finetune")

# データセットの文の入力の種類 (input_kind. 自前の語彙の番号と, 学習済みの
# モデルの tokenizer の番号)
TEXT_KINDS = ("text", "pretrained_text")

# 特徴を取り出していない音声の入力の種類 (input_kind)
WAVEFORM_KIND = "waveform"

# 学習済みのモデルの前処理を中で行う部品から, 同じ前処理をかけるレシピの手順
# (ML-EDA の model_inputs の項目) への表. 画面の
# frontend/src/lib/dataset.ts の INNER_STEPS と同じにする
INNER_STEPS: Mapping[str, str] = MappingProxyType({
    "hf.AudioFeatures": "feature_extractor",
    "hf.ImageFeatures": "image_processor",
})

# その手順と, 部品の中で行うときに代わりに使う手順 (レシピの op. ML-Quest の
# recipe_fault と同じ組で, 画面の REPLACED_STEPS と同じにする)
REPLACED_STEPS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "feature_extractor": ("pretrained_feature_extractor", "fix_length"),
    "image_processor": ("pretrained_image_processor", "resize"),
})

# 入力の値を変えずに, 重ねる, 並べ替える, 取り出すだけの部品. 後ろの部品は
# 入力の値をそのまま読むので, 学習済みのモデルを前処理と比べるときは, これらを
# 通ったつながりもたどる. 値を変える部品 (op.Scale など) は, 前処理と違う
# モデルに合わせて直すために置くことがあるので, たどらない. 画面の
# frontend/src/lib/graph.ts の CARRYING_UNITS と同じにする
CARRYING_UNITS = frozenset({
    "op.Stack", "op.Concat", "op.Reshape", "op.Permute", "op.Transpose",
    "op.Index", "op.Select", "op.Chunk", "op.CheckSize", "op.Detach",
    "nn.Flatten", "nn.Unflatten", "nn.Identity",
})

# parquet の表を読む部品 (pandas が使う. 追加の依存 project で pyarrow を
# 入れる)
PARQUET_READERS = ("pyarrow", "fastparquet")

# pandas が parquet を読む部品を見つけられないときの文
NO_PARQUET_ENGINE = "Unable to find a usable engine"


class PathBody(BaseModel):
    path: str = Field(description="絶対のパス (~ から書ける)")


class ModelBody(PathBody):
    network: Optional[str] = Field(
        default=None,
        description="2 つ以上のモデルを学ぶ課題で選ぶモデルの名前 (config の "
        "networks にある名前. 無いか空なら既定のモデル)"
    )


class DatasetBody(BaseModel):
    path: str = Field(description="データセットの絶対のパス (~ から書ける)")
    problem: Optional[str] = Field(
        default=None,
        description="問題の設定のファイルの絶対のパス. 渡すと, 問題の種類ごとに"
        "次のように入力と出力の大きさを決める. 表の生成は, 入力と出力の幅を"
        "エンコード後の列数にする. ランキングは, path を反応の表のファイルに"
        "し, 入力 user と item の大きさを学習用のユーザーの数とアイテムの数に"
        "する. クラスタリングは, path を群を作る表のファイルにし, 入力 x の幅を"
        "エンコード後の列数にする. 異常の検知は, 度合いの決め方を問題の設定で"
        "答えた内容から読む. 効果の見積もりは, データセットの説明に無い処置の列と"
        "行の id の列を, 問題の設定で答えた内容から読む. 価格の最適化は, "
        "データセットの説明に無い値段, 原価, 商品の id, 行の id の列を, 問題の"
        "設定で答えた内容から読む. 需要の予測と発注は, 出す値の数を学ぶ分位点の"
        "水準の数にする. 水準は, 記録したプロジェクトの学習の設定の "
        "demand.levels から読み, 無ければ問題の設定の demand.levels から読む. "
        "作り方が学習済みの重みを元に学ぶ場合は, その作り方を応答の based に入れる. "
        "元にする公開のモデルと層の記録があれば, 部品に入れる値を応答の base に"
        "入れる"
    )


class TargetBody(BaseModel):
    path: str = Field(
        description="プロジェクトのディレクトリか問題の設定のファイルの絶対"
        "のパス (~ から書ける)"
    )
    name: Optional[str] = Field(
        default=None,
        description="models/ の下の名前 (拡張子無し. 無いか空なら既定)"
    )
    network: Optional[str] = Field(
        default=None,
        description="2 つ以上のモデルを学ぶ課題で選ぶモデルの名前 (config の "
        "networks にある名前. 無いか空なら既定のモデル)"
    )


class PretrainedRef(BaseModel):
    # 入力にかけた学習済みのモデルの前処理 (ML-EDA の model_inputs の
    # tokenizer, feature_extractor, image_processor のどれか)
    model: str = Field(
        description="モデルの名前 (Hugging Face の名前か手元のディレクトリ)"
    )
    revision: Optional[str] = Field(
        default=None, description="リビジョン (ブランチかコミット)"
    )


class DatasetInput(BaseModel):
    # モデルの入力の名前, 形の例 (バッチの次元を含む), 型と, データセットの
    # 形 (決まらない次元は null)
    name: str
    shape: list[int]
    dtype: str
    dataset_shape: list[Optional[int]] = Field(
        default_factory=list,
        description="model_inputs の形 (決まらない次元は null)"
    )
    vocabulary: Optional[int] = Field(
        default=None,
        description="文の語の番号の入力の語彙の大きさ (埋め込みの数)"
    )
    tokenizer: Optional[PretrainedRef] = Field(
        default=None,
        description="学習済みのモデルの tokenizer で番号にした文の入力 "
        "(input_ids) の, 当てはめた tokenizer のモデルの名前と revision"
    )
    feature_extractor: Optional[PretrainedRef] = Field(
        default=None,
        description="学習済みのモデルの feature extractor で特徴を取り出した"
        "音声の入力の, 当てはめた feature extractor のモデルの名前と "
        "revision"
    )
    image_processor: Optional[PretrainedRef] = Field(
        default=None,
        description="画像の前処理器 (学習済みのモデルのもの) で書き出した "
        "pixel_values に当てはめた, 前処理器のモデルの名前と revision"
    )


class TableWidth(BaseModel):
    # 表の生成のエンコード後の列数と, その内訳 (ML-Quest の table_encoding)
    width: int = Field(description="エンコード後の列数 (入力と出力の幅)")
    numbers: int = Field(description="数の列の数 (1 ずつ)")
    categories: int = Field(description="種類の列の数")
    values: int = Field(description="種類の列の値の種類の数の和")
    columns: int = Field(description="学習に使う列の数")
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class GroupWidth(BaseModel):
    # 群分けの符号化した行の幅と, その内訳 (ML-EDA の describe_groups の
    # width. ML-Fathom の群の要約と同じ数え方)
    width: int = Field(description="エンコード後の列数 (入力 x の幅)")
    numbers: int = Field(description="数の列の数 (1 ずつ)")
    categories: int = Field(description="種類の列の数")
    values: int = Field(description="種類の列の値の種類の数の和")
    columns: int = Field(description="群を作る列の数")
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class RankSize(BaseModel):
    # ランキングの学習用のユーザーと品物の数と, その決め方 (ML-Quest の
    # rank_encoding)
    users: int = Field(description="学習用のユーザーの数 (入力 user の大きさ)")
    items: int = Field(description="学習用のアイテムの数 (入力 item の大きさ)")
    rows: dict[str, int] = Field(
        description="分割の名前から反応の行の数 (時刻の順に分けたもの)"
    )
    valid: Optional[float] = Field(
        default=None,
        description="プロジェクトの config の検証用の反応の行の割合 (書いて"
        "いなければ無し. 学習のスクリプトの既定)"
    )
    test: Optional[float] = Field(
        default=None,
        description="プロジェクトの config のテスト用の反応の行の割合 (書いて"
        "いなければ無し. 学習のスクリプトの既定)"
    )
    notes: list[str] = Field(
        default_factory=list, description="除いた行の通知"
    )
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class BasedMethod(BaseModel):
    # 学習済みの重みを元に学ぶ作り方 (頭だけ, 一部, 全体の微調整) の答え
    value: str = Field(
        description="作り方の値 (ML-Quest の作り方の head, partial か "
        "finetune)"
    )
    label: str = Field(
        description="作り方の名前 (ML-Quest の作り方の選択肢の名前. 無ければ"
        "値)"
    )
    text_example: Optional[str] = Field(
        default=None,
        description="入力が学習済みのモデルの tokenizer で番号にした文のときに, "
        "この作り方で勧める同梱の例の名前 (ML-Quest の "
        "column_model_example. 無ければ無し)"
    )


class BaseLayer(BaseModel):
    # 問題の設定に記録した, 元にする公開のモデルと層 (ML-Quest の base) を,
    # テンプレートの部品に入れる値にしたもの
    text: str = Field(
        description="モデルの名前と層の言い方 (ML-Quest の base_text)"
    )
    params: dict[str, dict[str, Any]] = Field(
        description="ノードの名前から, 部品の引数の名前と入れる値への表 "
        "(ML-Quest の example_params)"
    )


class AnomalyWidth(BaseModel):
    # 異常の検知の入力と出力の幅 (学習に使う列の数) と, その決め方
    columns: Optional[int] = Field(
        description="学習に使う列の数 (自己符号化器の入力と出力の幅. 正解の"
        "列と行の id の列は数えず, one_hot で増えた列は数える)"
    )
    target: Optional[str] = Field(
        default=None,
        description="異常の正解の列 (正解の無い表は無し)"
    )
    score: Optional[str] = Field(
        default=None,
        description="問題の設定の度合いの決め方 (autoencoder か distance. "
        "問題の設定を渡していなければ無し)"
    )
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class UpliftWidth(BaseModel):
    # 効果の見積もりの入力の幅 (処置の列を除いた学習に使う列の数) と,
    # 数えない列
    columns: Optional[int] = Field(
        description="学習に使う列の数 (入力 x の幅. 処置の列, 結果の列と"
        "行の id の列は数えず, one_hot で増えた列は数える)"
    )
    outcome: Optional[str] = Field(
        default=None, description="結果の列 (データセットの目的変数の列)"
    )
    treatment: Optional[str] = Field(
        default=None,
        description="処置の列 (データセットの説明の uplift.treatment. 無け"
        "れば問題の設定の答え. どちらにも無ければ無し)"
    )
    id: Optional[str] = Field(
        default=None,
        description="行の id の列 (データセットの説明の uplift.id. 無けれ"
        "ば問題の設定の答え. どちらにも無ければ無し)"
    )
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class PriceWidth(BaseModel):
    # 価格の最適化の入力の幅 (商品の特徴の列と値段の列の数) と, 列の
    # 名前
    columns: Optional[int] = Field(
        description="特徴の列と値段の列の数 (入力 x の幅. 値段の列は最後. "
        "売れた数, 元の値段, 原価, 商品の id と行の id の列は数えず, "
        "one_hot で増えた列は数える)"
    )
    price: Optional[str] = Field(
        default=None,
        description="値段の列 (データセットの説明の price.price. 説明に無け"
        "れば問題の設定の答え. どちらにも無ければ無し)"
    )
    units: Optional[str] = Field(
        default=None, description="売れた数の列 (データセットの目的変数の列)"
    )
    cost: Optional[str] = Field(
        default=None,
        description="原価の列 (データセットの説明の price.cost. 説明に項目"
        "が無ければ問題の設定の答え. 説明が null か, どちらにも無ければ無し)"
    )
    product: Optional[str] = Field(
        default=None,
        description="商品の id の列 (データセットの説明の price.product. "
        "説明に項目が無ければ問題の設定の答え. 説明が null か, どちらにも"
        "無ければ無し)"
    )
    id: Optional[str] = Field(
        default=None,
        description="行の id の列 (データセットの説明の price.id. 説明に"
        "無ければ問題の設定の答え. どちらにも無ければ無し)"
    )
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class DemandWidth(BaseModel):
    # 需要の予測と発注の入力の幅 (学習に使う列の数), 数えない列と,
    # 出力 quantiles の値の数にする学ぶ分位点の水準
    columns: Optional[int] = Field(
        description="学習に使う列の数 (入力 x の幅. 日ごとの売れた数, 先の"
        "期間と前の期間の合計, 商品の id, 日付, 在庫の数と行の id の列は"
        "数えず, one_hot で増えた列は数える)"
    )
    units: Optional[str] = Field(
        default=None,
        description="日ごとの売れた数の列 (データセットの説明の "
        "demand.units. 説明に無ければ問題の設定の答え. どちらにも無ければ"
        "無し)"
    )
    product: Optional[str] = Field(
        default=None,
        description="商品の id の列 (データセットの説明の demand.product. "
        "説明に無ければ問題の設定の答え. どちらにも無ければ無し)"
    )
    date: Optional[str] = Field(
        default=None,
        description="日付の列 (データセットの説明の demand.date. 説明に"
        "無ければ問題の設定の答え. どちらにも無ければ無し)"
    )
    stock: Optional[str] = Field(
        default=None,
        description="在庫の数の列 (データセットの説明の demand.stock. 説明"
        "に項目が無ければ問題の設定の答え. 説明が null か, どちらにも無け"
        "れば無し)"
    )
    id: Optional[str] = Field(
        default=None,
        description="行の id の列 (データセットの説明の demand.id. 説明に"
        "無ければ問題の設定の答え. どちらにも無ければ無し)"
    )
    levels: Optional[list[float]] = Field(
        default=None,
        description="学ぶ分位点の水準 (出力 quantiles の列の順. 記録の"
        "プロジェクトの学習の設定の demand.levels を先, 無ければ問題の設定の"
        "受け渡しの demand.levels. 需要の予測と発注の問題の設定を渡して"
        "いないか, どちらも読めなければ無し)"
    )
    levels_from: Optional[str] = Field(
        default=None,
        description="水準をどこから読んだか (config は学習の設定, problem "
        "は問題の設定. 水準が無ければ無し)"
    )
    notes: list[str] = Field(
        default_factory=list,
        description="水準の決め方の通知 (学習の設定と問題の設定の水準の数"
        "の食い違い, 学習の設定や問題の設定を読めないことなど)"
    )
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )


class ArrayFit(BaseModel):
    # 数値の配列のデータセットの形と, その形に合うテンプレート (ML-Quest の
    # array_model_example と ML-ModelControl の array_values が決める)
    input_shape: list[int] = Field(
        description="1 件の入力の形 (チャンネル, 空間...)"
    )
    target_shape: list[int] = Field(
        description="1 件の正解の形 (チャンネル, 空間...)"
    )
    example: Optional[str] = Field(
        default=None,
        description="形に合うテンプレート (ML-ModelControl の同梱の例の名前. 合う"
        "ものが無ければ無し)"
    )
    values: Optional[dict[str, int]] = Field(
        default=None,
        description="テンプレートの引数の名前ごとの, 形から求めた値 (array_values. "
        "テンプレートが無いか, 値を求められなければ無し)"
    )
    note: Optional[str] = Field(
        default=None,
        description="形に合うテンプレートが無い理由か, 値を求められなかった理由の"
        "案内"
    )


class DatasetInputs(BaseModel):
    # データセットの場所と, ML-EDA の model_inputs の結果
    path: str
    inputs: list[DatasetInput]
    task: Optional[str] = None
    target: Optional[str] = None
    classes: Optional[list[Any]] = None
    target_kind: Optional[str] = Field(
        default=None,
        description="正解の種類 (ファイルの組の mask, point_cloud と, 正解が"
        "文のデータセットの text など)"
    )
    target_tokenizer: Optional[PretrainedRef] = Field(
        default=None,
        description="正解の文を番号にした tokenizer のモデルの名前と "
        "revision (ML-EDA の model_inputs の target_tokenizer. 正解が文で"
        "ないデータセットは無し)"
    )
    outputs: Optional[int] = None
    array: Optional[ArrayFit] = Field(
        default=None,
        description="正解が数値の配列のデータセットの, 入力と正解の形と, "
        "形に合うテンプレートの引数の値 (他の種類のデータセットは無し)"
    )
    table: Optional[TableWidth] = Field(
        default=None,
        description="表の生成の問題の設定で, 入力と出力の幅にしたエンコード後の"
        "列数 (他の種類の問題では無し)"
    )
    rank: Optional[RankSize] = Field(
        default=None,
        description="ランキングの問題の設定で, 入力 user と item の大きさにした"
        "学習用のユーザーとアイテムの数 (他の種類の問題では無し)"
    )
    group: Optional[GroupWidth] = Field(
        default=None,
        description="クラスタリングの問題の設定で, 入力 x の幅にしたエンコード後の"
        "列数 (他の種類の問題では無し)"
    )
    anomaly: Optional[AnomalyWidth] = Field(
        default=None,
        description="異常の検知のデータセットか問題の設定で, 入力と出力の幅"
        "にした学習に使う列の数と度合いの決め方 (他の種類の問題では無し)"
    )
    uplift: Optional[UpliftWidth] = Field(
        default=None,
        description="効果の見積もりのデータセットか問題の設定で, 入力 x の幅"
        "にした学習に使う列の数と数えない列 (他の種類の問題では無し)"
    )
    price: Optional[PriceWidth] = Field(
        default=None,
        description="価格の最適化のデータセットか問題の設定で, 入力 x "
        "の幅にした特徴の列と値段の列の数と列の名前 (他の種類の問題では無し)"
    )
    demand: Optional[DemandWidth] = Field(
        default=None,
        description="需要の記録のデータセットか需要の予測と発注の問題の"
        "設定で, 入力 x の幅にした学習に使う列の数, 数えない列と, 出力の"
        "値の数にした学ぶ分位点の水準 (他の種類の問題では無し)"
    )
    based: Optional[BasedMethod] = Field(
        default=None,
        description="問題の設定の作り方が学習済みの重みを元に学ぶ (頭だけ, 一部, "
        "全体の微調整) なら, その作り方 (他と, 問題の設定を渡していなければ"
        "無し)"
    )
    base: Optional[BaseLayer] = Field(
        default=None,
        description="問題の設定に, 元にする公開のモデルと層の記録があり, この"
        "データセットで使うなら, テンプレートの部品に入れる値 (記録が無いか使わない"
        "問題と, 問題の設定を渡していなければ無し)"
    )
    offsets: dict[str, int] = Field(
        default_factory=dict,
        description="入力の名前から, 骨組みがデータセットの入力の最後の"
        "次元に足す数 (ML-Quest の model_contract の入力の offset. 効果の"
        "見積もりの s_learner の処置の列の 1. 足さない入力は無し)"
    )


class AssemblyParts(BaseModel):
    # 型 assembly の問題で使う部品の組 (ML-Quest の受け渡しの assembly)
    output_part: str = Field(description="出力の部品の識別子 (text など)")
    method_part: Optional[str] = Field(
        default=None, description="作り方の部品 (scratch か based)"
    )
    shape: Optional[str] = Field(
        default=None,
        description="1 件あたりの出力の形 (ML-Quest の ITEM_SHAPES の "
        "vector, sequence, grid, set)"
    )
    width: Optional[str] = Field(
        default=None,
        description="最後の次元の大きさのキー (vocabulary など)"
    )


class ProjectNetwork(BaseModel):
    # 式で組み立てる課題の, 学習のスクリプトが定義を読むモデル
    name: str = Field(description="config の networks にある名前")
    path: str = Field(description="モデルの定義の場所")
    mark: Optional[str] = Field(
        default=None,
        description="名前に添える短い語 (固定, G を追う. 普通に学習する"
        "モデルは無し)"
    )
    note: Optional[str] = Field(
        default=None,
        description="定義を直すときに守ること (無ければ無し)"
    )


class ProjectTarget(BaseModel):
    # モデルの定義の保存先と, どこから決めたか
    path: str
    source: str = Field(
        description="problem (問題の設定の記録), project (config の "
        "model.spec か networks の初めのモデル), network (config の networks "
        "から選んだモデル) か name (models/ の下の名前)"
    )
    exists: bool
    project: Optional[str] = None
    dataset: Optional[str] = None
    problem: Optional[str] = Field(
        default=None, description="問題の設定の名前"
    )
    problem_path: Optional[str] = Field(
        default=None,
        description="記録を読んだ問題の設定のファイル (データセットから入力と"
        "出力を作るときに渡す)"
    )
    example: Optional[str] = Field(
        default=None,
        description="問題の設定の役割に合うテンプレート (ML-ModelControl の"
        "同梱の例の名前. 合うものが無ければ無し)"
    )
    example_note: Optional[str] = Field(
        default=None,
        description="役割に合うテンプレートが無い理由の案内 (書き出した数値の配列の"
        "データセットの形に合うテンプレートが無いときだけ. 他は無し)"
    )
    assembly: Optional[AssemblyParts] = Field(
        default=None,
        description="型 assembly の問題で使う部品の組 (ML-Quest の受け渡しの "
        "assembly. 型 assembly でない問題と, 問題の記録から決めていない"
        "保存先は無し)"
    )
    default: bool = Field(
        default=False,
        description="名前の保存先が既定の保存先 (記録か config の "
        "model.spec) と同じファイルか"
    )
    composed: bool = Field(
        default=False,
        description="式で組み立てる課題のプロジェクトか (モデルが受け取る"
        "ものと出すものを式が決めるので, データセットの入力と比べない)"
    )
    network: Optional[str] = Field(
        default=None,
        description="保存先の定義を読むモデルの名前 (networks のどれでもない"
        "保存先は無し)"
    )
    networks: list[ProjectNetwork] = Field(
        default_factory=list,
        description="式で組み立てる課題の, 定義のファイルを持つモデル (config "
        "の networks の順. ほかの課題は空)"
    )


class ProblemEntry(BaseModel):
    # ML-Pathfinder の保存場所の問題の設定の 1 件と, そのプロジェクトの記録
    path: str = Field(description="problem.yaml の場所")
    name: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    usable: bool = Field(description="保存先を決められるか")
    reason: Optional[str] = Field(
        default=None, description="使えない理由"
    )
    project: Optional[str] = None
    dataset: Optional[str] = None
    target: Optional[str] = Field(
        default=None, description="モデルの定義の保存先"
    )
    example: Optional[str] = Field(
        default=None,
        description="役割に合うテンプレート (ML-ModelControl の同梱の例の名前)"
    )
    composed: bool = Field(
        default=False,
        description="式で組み立てる課題のプロジェクトか (モデルの入力を"
        "データセットの入力と比べない)"
    )


class ProblemList(BaseModel):
    # 保存場所の problems, 問題の設定 (更新の新しい順), 保存場所を読めない理由
    root: str
    problems: list[ProblemEntry]
    error: Optional[str] = None


class ProjectSaveBody(BaseModel):
    # 保存先を決める場所, models/ の下の名前, 定義, 既にある場合に上書き
    # するか
    path: str
    name: Optional[str] = Field(
        default=None,
        description="models/ の下の名前 (拡張子無し. 無いか空なら既定)"
    )
    network: Optional[str] = Field(
        default=None,
        description="2 つ以上のモデルを学ぶ課題で選ぶモデルの名前 (config の "
        "networks にある名前. 無いか空なら既定のモデル)"
    )
    spec: dict[str, Any]
    overwrite: bool = False
    target: Optional[str] = Field(
        default=None,
        description="確かめた保存先 (POST /api/project/target の path). 送る"
        "と, 書くときに決め直した保存先と違えば 409"
    )
    accept_contract: bool = Field(
        default=False,
        description="骨組みの約束に合わない所か, データセットと形が合わない"
        "所があっても書くか (偽なら, 合わない所を detail の findings に"
        "付けて 409). 学習済みのモデルの名前とリビジョンの比べは飛ばさない"
    )
    accept_pretrained: bool = Field(
        default=False,
        description="学習済みのモデルの名前かリビジョンか, 音声の周波数がデータ"
        "セットの前処理と違うか, 前処理が 2 度かかっても書くか (偽なら, "
        "合わない所を detail の findings に付けて 409. "
        "約束と形の確認は飛ばさない)"
    )


class ProjectSaved(BaseModel):
    # 書いたファイル, 更新時刻と, 骨組みの約束の確認の通知
    path: str
    updated_at: str
    notes: list[str] = Field(
        default_factory=list,
        description="骨組みの約束の確認の通知 (データセットを読めず, "
        "入力と出力の形の大きさを確かめていない, 出力の形を推定でき"
        "ないなど)"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="学習済みのモデルのリビジョンがデータセットの前処理と同じ"
        "中身かを確かめられなかった警告 (どちらかがコミットのハッシュで"
        "ない場合) と, データセットの入力の形では計算できない警告"
    )


def dataset_reason(error: Exception) -> str:
    """
    データセットを読めない理由を, 注意の文に入れる文にする関数

    Parameters
    ----------
    error: Exception
        読み込みで起きた例外 (HTTPException なら原因の例外も見る)

    Returns
    ----------
    reason: str
        HTTPException の文か例外の文. 想定外の例外の文が入るなら, ログに
        残して固定の文
    """
    failed = "データセットの読み込みに失敗しました"
    if not isinstance(error, HTTPException):
        reason = message_of(error, failed, str(error) or type(error).__name__)
        return reason
    cause, text = error.__cause__, str(error.detail)
    if cause is not None and is_unexpected(cause) and leaks(text, cause):
        reason = message_of(cause, failed)
    else:
        reason = text

    return reason

def load_library(name: str, attribute: str) -> ModuleType:
    """
    追加の依存のライブラリを読み込む関数

    Parameters
    ----------
    name: str
        モジュールの名前 (ml_eda か ml_quest)
    attribute: str
        使う関数の名前 (古いバージョンで無い場合を見分けるため)

    Returns
    ----------
    module: ModuleType
        読み込んだモジュール

    Raises
    ----------
    HTTPException
        入っていない場合と, 使う関数の無い古いバージョンの場合は 501
    """
    # 入っていなければ入れ方, 古ければ入れ直し方の案内
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        raise HTTPException(
            501,
            f"{name} がインストールされていません。{SETUP_HINT} で"
            "インストールしてから起動し直してください。"
        ) from error
    if not hasattr(module, attribute):
        raise HTTPException(
            501,
            f"{name} が古いため、{attribute} がありません。{SETUP_HINT} で"
            "インストールし直してから起動し直してください。"
        )

    return module


def missing_reader(error: ImportError) -> HTTPException:
    """
    データセットの表を読む部品が無い場合のエラーを作る関数

    Parameters
    ----------
    error: ImportError
        表を読むときの例外

    Returns
    ----------
    exception: HTTPException
        欠けている部品の名前と入れ方を書いた 501

    Raises
    ----------
    ImportError
        表を読む部品 (pyarrow か fastparquet) の欠落でない場合 (ライブラリ
        の中の import のエラーなど. 握らずにそのまま出す)
    """
    # 欠けている部品の名前 (pandas が部品を見つけられない場合は, 追加の
    # 依存 project で入れる pyarrow)
    if (isinstance(error, ModuleNotFoundError)
            and error.name in PARQUET_READERS):
        name = error.name
    elif NO_PARQUET_ENGINE in str(error):
        name = PARQUET_READERS[0]
    else:
        raise error
    exception = HTTPException(
        501,
        f"データセットの parquet の表を読む {name} がインストールされて"
        "いません。"
        f"{SETUP_HINT} でインストールしてから起動し直してください。"
    )

    return exception


def absolute_path(text: str) -> Path:
    """
    画面から受け取った場所を絶対のパスにする関数

    Parameters
    ----------
    text: str
        絶対のパス (~ から書ける)

    Returns
    ----------
    path: Path
        リンクをたどった絶対のパス

    Raises
    ----------
    HTTPException
        空, 相対のパス, パスとして読めない場合は 422
    """
    # 起動した場所に依る相対のパスは受け取らない
    try:
        raw = Path(text.strip()).expanduser()
        if not text.strip() or not raw.is_absolute():
            raise HTTPException(
                422, "場所は絶対パス (/ か ~ で始まる) で入力してください。"
            )
        path = raw.resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(
            422, f"パスとして解釈できません: {error}"
        ) from error

    return path


def positive_ints(value: Any) -> Optional[tuple[int, ...]]:
    """
    正の整数の並びならタプルにし, 他は None を返す関数

    Parameters
    ----------
    value: Any
        model_inputs の値 (正解の配列の形など)

    Returns
    ----------
    numbers: Optional[tuple[int, ...]]
        正の整数だけの空でない並び (他は None)
    """
    # 並びでない値と, 正の整数でない要素を含む並びは読まない
    numbers = None
    if isinstance(value, (list, tuple)) and value and all(
        positive_int(item) is not None for item in value
    ):
        numbers = tuple(int(item) for item in value)

    return numbers


def positive_int(value: Any) -> Optional[int]:
    """
    正の整数ならそのまま, 他は None を返す関数

    Parameters
    ----------
    value: Any
        model_inputs の値 (語彙の大きさなど)

    Returns
    ----------
    number: Optional[int]
        正の整数 (真偽は除く), 他は None
    """
    # 真偽は int の仲間なので除く
    number = (
        value if isinstance(value, int) and not isinstance(value, bool)
        and value > 0 else None
    )

    return number


def pretrained_ref(value: Any) -> Optional[PretrainedRef]:
    """
    model_inputs の入力の前処理 (tokenizer, feature_extractor,
    image_processor のどれか) を, モデルの名前と revision にする関数

    Parameters
    ----------
    value: Any
        model_inputs の入力の前処理 ({model, revision})

    Returns
    ----------
    source: Optional[PretrainedRef]
        モデルの名前と revision (名前が文字列でなければ None)
    """
    # 名前の無いものは使わない (部品の model_name にそろえられないため)
    source = None
    if not isinstance(value, dict):
        return source
    model = value.get("model")
    revision = value.get("revision")
    if isinstance(model, str) and model:
        source = PretrainedRef(
            model=model,
            revision=revision if isinstance(revision, str) and revision
            else None
        )

    return source


def example_shape(shape: Any) -> list[int]:
    """
    データセットの入力の形を, 形の推定に使う例の形にする関数

    Parameters
    ----------
    shape: Any
        model_inputs の形 (決まらない次元は None)

    Returns
    ----------
    example: list[int]
        決まらない次元を例の大きさにした形

    Raises
    ----------
    HTTPException
        形が整数と None の並びでない場合は 422
    """
    # 決まらない次元 (バッチなど) は例の大きさ, 他は正の整数だけ
    if not isinstance(shape, list):
        raise HTTPException(422, f"入力の形 {shape!r} を読めません。")
    example: list[int] = []
    for size in shape:
        if size is None:
            example.append(EXAMPLE_SIZE)
        elif isinstance(size, int) and not isinstance(size, bool) and (
            size > 0
        ):
            example.append(size)
        else:
            raise HTTPException(422, f"入力の形 {shape!r} を読めません。")

    return example


def read_problem(problem_path: Path) -> Any:
    """
    データセットから入力と出力を作るときに渡された問題の設定を読む関数

    Parameters
    ----------
    problem_path: Path
        問題の設定のファイル

    Returns
    ----------
    problem: Any
        ML-Quest の load_problem で読んだ問題の設定

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501, ファイルが無い場合は 404, 読めない場合は
        422
    """
    # 読み方とバージョンの確認は ML-Quest に任せる
    if not problem_path.is_file():
        raise HTTPException(404, f"問題 {problem_path} が見つかりません。")
    quest = load_library("ml_quest", "load_problem")
    try:
        problem = quest.load_problem(problem_path)
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"問題を読めません: {error}"
        ) from error
    # 段に分けた問題は, リクエストで選んだ段だけを持つ問題の設定に
    problem = scoped(quest, problem, CURRENT_PART.get())

    return problem


def problem_name(problem: Any) -> Optional[str]:
    """
    問題の設定の名前を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    name: Optional[str]
        名前 (文字でなければ None)
    """
    # 手で崩した値は使わない
    value = problem.get("name") if isinstance(problem, dict) else None
    name = value if isinstance(value, str) else None

    return name


def table_width(problem: Any, dataset: Path) -> Optional[TableWidth]:
    """
    表の生成の問題の設定なら, データセットの符号化した行の幅を求める関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    dataset: Path
        データセットのディレクトリ

    Returns
    ----------
    table: Optional[TableWidth]
        符号化した行の幅と内訳 (表の生成でなければ None)

    Raises
    ----------
    HTTPException
        ML-Quest が古い場合と, 表を読む部品 (parquet の pyarrow) が
        無い場合は 501, 幅を求められない場合 (目的の列か欠損の
        ある列がある, 種類の値が多すぎる列があるなど) は 422
    """
    # 列の符号化の決まりは ML-Quest に任せる (学習のスクリプトと同じ幅に
    # するため)
    quest = load_library("ml_quest", "table_encoding")
    try:
        encoding = quest.table_encoding(problem, dataset)
    except ImportError as error:
        raise missing_reader(error) from error
    except READ_ERRORS as error:
        raise HTTPException(
            422,
            "表の生成の問題で、エンコード後の列数 (入力と出力の幅) を"
            f"求められません: {error}"
        ) from error
    if encoding is None:
        table = None
        return table

    # 幅と内訳 (形の崩れた値は 422)
    try:
        columns = encoding["columns"]
        values = sum(
            len(column["categories"]) for column in columns
            if column["type"] == "category"
        )
        table = TableWidth(
            width=encoding["width"], numbers=encoding["numbers"],
            categories=encoding["categories"], values=values,
            columns=len(columns), problem=problem_name(problem)
        )
    except (*READ_ERRORS, ValidationError) as error:
        raise HTTPException(
            422,
            f"エンコード後の列数 (入力と出力の幅) を読めません: {error}"
        ) from error
    if table.width < 1:
        raise HTTPException(
            422,
            "表の生成の問題で、エンコード後の列数 (入力と出力の幅) が "
            "0 です (学習に使う項目がありません)。"
        )

    return table


def is_group(problem: Any) -> bool:
    """
    問題の設定の骨組みが, 行の符号化器を学ぶまとめるかを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    group: bool
        ML-Quest の skeleton_type が group か (読めなければ False)
    """
    # 骨組みの型の見分け方は ML-Quest に任せる
    quest = load_library("ml_quest", "skeleton_type")
    try:
        kind = quest.skeleton_type(problem)
    except READ_ERRORS:
        kind = None
    group = bool(kind == "group")

    return group


def group_width(problem: Any, table: Path) -> GroupWidth:
    """
    クラスタリングの問題の設定で, 群を作る表の符号化した行の幅を求める関数

    幅は ML-EDA の describe_groups の width (数の列は 1 つずつ, 種類の
    列は値の種類の数. ML-Fathom の群の要約と同じ数え方). 全ての行で数える
    (群分けの骨組みも全ての行で符号化を決めるため). 群を作る列と
    表の読み方は問題の設定の答え (骨組みの config の group.columns と
    同じ)

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    table: Path
        群を作る表のファイル

    Returns
    ----------
    group: GroupWidth
        符号化した行の幅と内訳

    Raises
    ----------
    HTTPException
        ML-EDA か ML-Quest が無いか古い場合と, 表を読む部品 (parquet の
        pyarrow) が無い場合は 501, 表が無い場合は 404, 群を作る列に
        答えていない場合と幅を求められない場合 (列が無い, 行が無い, 幅が
        大きすぎる, 表が大きすぎてメモリが足りないなど. ライブラリの中の
        他のエラーも含む) は 422
    """
    # 群を作る列と表の読み方 (問題の設定の答え)
    quest = load_library("ml_quest", "active_value")
    try:
        columns = quest.active_value(problem, f"{quest.PART}.group.columns")
        loader = quest.get_value(problem, "data.loader")
        options = quest.get_value(problem, "data.options")
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"クラスタリングに使う列を読めません: {error}"
        ) from error
    if not isinstance(columns, list) or not columns:
        raise HTTPException(
            422,
            "クラスタリングの問題ですが、クラスタリングに使う列 "
            "(group.columns) に答えていません。"
        )
    if not table.is_file():
        raise HTTPException(
            404, f"クラスタリングする表 {table} が見つかりません。"
        )

    # 符号化の決まりは ML-EDA に任せる (群は幅を求めるためだけに 2 つ.
    # 作り直しは 1 回)
    eda = load_library("ml_eda", "describe_groups")
    try:
        summary = eda.describe_groups(
            table, columns=[str(name) for name in columns], k=2, repeats=1,
            loader=loader if isinstance(loader, str) else None,
            **(options if isinstance(options, dict) else {})
        )
    except FileNotFoundError as error:
        raise HTTPException(
            404, f"クラスタリングする表 {table} が見つかりません: {error}"
        ) from error
    except ImportError as error:
        raise missing_reader(error) from error
    except MemoryError as error:
        raise HTTPException(
            422,
            "クラスタリングする表が大きすぎるため、エンコード後の列数 "
            "(入力 x の幅) を求められません。"
        ) from error
    except Exception as error:
        # 表の読み込みと k-means の中のエラー (READ_ERRORS の外も. 500 に
        # せずに理由を出す)
        raise HTTPException(422, message_of(
            error, "エンコード後の列数 (入力 x の幅) の計算に失敗しました",
            "クラスタリングの問題で、エンコード後の列数 (入力 x の幅) を"
            f"求められません: {error}"
        )) from error

    # 幅と内訳 (形の崩れた値は 422)
    try:
        numbers = len(summary["columns"]["numeric"])
        categories = len(summary["columns"]["categorical"])
        group = GroupWidth(
            width=summary["width"], numbers=numbers, categories=categories,
            values=summary["width"] - numbers,
            columns=numbers + categories, problem=problem_name(problem)
        )
    except (*READ_ERRORS, ValidationError) as error:
        raise HTTPException(
            422,
            "クラスタリングの問題で、エンコード後の列数を読めません: "
            f"{error}"
        ) from error
    if group.width < 1:
        raise HTTPException(
            422,
            "クラスタリングの問題で、エンコード後の列数が 0 です "
            "(クラスタリングに使う列がありません)。"
        )

    return group


def group_inputs(path: Path, group: GroupWidth) -> DatasetInputs:
    """
    クラスタリングの符号化器の入力 (行の特徴) を作る関数

    Parameters
    ----------
    path: Path
        群を作る表のファイル
    group: GroupWidth
        符号化した行の幅

    Returns
    ----------
    result: DatasetInputs
        入力 x ((件数, 符号化した行の幅)) の float32 (出す値の数は無し.
        出力の埋め込みの幅は定義が決める)
    """
    # 名前は学習のスクリプトと同梱の例 contrastive_encoder の入力
    inputs = [DatasetInput(
        name="x", shape=[EXAMPLE_SIZE, group.width], dtype="float32",
        dataset_shape=[None, group.width]
    )]
    result = DatasetInputs(path=str(path), inputs=inputs, group=group)

    return result


def project_config(problem: Any) -> tuple[bool, Optional[dict[str, Any]]]:
    """
    問題の設定が記録したプロジェクトの学習の設定 (config) を読む関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    found: bool
        記録のプロジェクトに config のファイルがあるか
    config: Optional[dict[str, Any]]
        config の中身 (無いか, 読めないか, 辞書でなければ None)
    """
    # プロジェクトの場所は ML-Quest の記録の読み方に任せる
    quest = load_library("ml_quest", "project_of")
    try:
        place = quest.project_of(problem).get("path")
    except READ_ERRORS:
        place = None
    if not isinstance(place, str) or not (
        Path(place) / PROJECT_CONFIG
    ).is_file():
        return False, None
    try:
        loaded = yaml.safe_load(
            (Path(place) / PROJECT_CONFIG).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        loaded = None
    config = loaded if isinstance(loaded, dict) else None

    return True, config


def split_rates(problem: Any) -> tuple[dict[str, float], list[str]]:
    """
    問題の設定が記録したプロジェクトの config から, 反応を時刻の順に分ける
    割合を読む関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    rates: dict[str, float]
        valid と test のうち config に数で書いてあるもの (プロジェクトの
        記録か config が無いか読めなければ空. 学習のスクリプトの既定に
        任せる)
    notes: list[str]
        config があるのに読めない場合の, 既定の割合に戻した通知 (他は
        空)
    """
    # 既定に任せるだけなので, 読めない config は止めずに知らせる
    found, config = project_config(problem)
    rates: dict[str, float] = {}
    notes: list[str] = []
    if not found:
        return rates, notes
    if config is None:
        notes.append(
            f"学習の設定 ({PROJECT_CONFIG}) を読めないため、データを分ける"
            "割合は既定の値にしました。"
        )
        return rates, notes
    data = section(config, "data")
    for key in ("valid", "test"):
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rates[key] = float(value)

    return rates, notes


def is_rank(problem: Any) -> bool:
    """
    問題の設定の役割が並べるかを返す関数

    並べる以外では rank_encoding を求めない (rank_encoding の無い古い
    ML-Quest でも, 表の生成や列の予測を止めないため)

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    rank: bool
        役割の答えが並べる (rank) か (要らなくなった問いの古い答えは
        除外. 読めなければ False)
    """
    # 答えの読み方は ML-Quest に任せる
    quest = load_library("ml_quest", "active_value")
    try:
        role = quest.active_value(problem, f"{quest.PART}.role")
    except READ_ERRORS:
        role = None
    rank = bool(isinstance(role, str) and role == "rank")

    return rank


def anomaly_score(problem: Any) -> Optional[str]:
    """
    問題の設定の役割が異常の検知なら, 度合いの決め方を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    score: Optional[str]
        度合いの決め方 (autoencoder か distance. 答えていなければ空の文字.
        予測で正解の種類が異常の役割でなければ None. 要らなくなった問いの
        古い答えは除外)
    """
    # ML-Quest の答えの読み方 (ML-Quest の異常の検知の役割と同じ
    # 見分け方)
    quest = load_library("ml_quest", "active_value")
    try:
        role = quest.active_value(problem, f"{quest.PART}.role")
        kind = quest.active_value(problem, f"{quest.PART}.target.kind")
        value = quest.active_value(problem, f"{quest.PART}.anomaly.score")
    except READ_ERRORS:
        role = kind = value = None
    if role != "predict" or kind != "anomaly":
        score = None
        return score
    score = value if isinstance(value, str) else ""

    return score


def based_method(problem: Any) -> Optional[BasedMethod]:
    """
    問題の設定の作り方が学習済みの重みを元に学ぶなら, その作り方を返す関数

    画面は, 入力が自前の語彙で番号にした文のときにこれを見て, 一から学習の
    文のテンプレートを勧めずに, 文を学習済みのモデルの tokenizer で書き出し直す案内を
    出す (学習済みのモデルは自前の語彙の番号を読めず, 学習のスクリプトは, 作り方
    が学習済みの重みを元に学ぶのに定義に学習済みの重みを読むノードが無いと止まる
    ため). 書き出し直したときに勧める例の名前も添える

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    method: Optional[BasedMethod]
        作り方の値と名前と, 文の入力で勧める例の名前 (作り方が頭だけ, 一部,
        全体の微調整でないか, 読めなければ None. 要らなくなった問いの古い
        答えは除外)
    """
    # 答えの読み方と作り方の名前は ML-Quest に任せる
    quest = load_library("ml_quest", "active_value")
    try:
        value = quest.active_value(problem, f"{quest.PART}.method")
    except READ_ERRORS:
        value = None
    if value not in BASED_METHODS:
        return None
    labels = {
        item.get("value"): item.get("label")
        for item in getattr(quest, "METHODS", [])
        if isinstance(item, dict)
    }
    label = labels.get(value)

    # 文の入力で勧める例 (対応表は ML-Quest. 古い ML-Quest と, 段に分けた
    # 問題などで引けなければ無し)
    choose = getattr(quest, "column_model_example", None)
    try:
        example = None if choose is None else known_example(
            choose(problem, "text")
        )
    except READ_ERRORS:
        example = None
    method = BasedMethod(
        value=value, label=label if isinstance(label, str) else value,
        text_example=example
    )

    return method


def base_layer(problem: Any, dataset: Path) -> Optional[BaseLayer]:
    """
    問題の設定に記録した, 元にする公開のモデルと層を, テンプレートの部品に入れる値に
    する関数

    記録を使うかと, どのノードのどの引数に何を入れるかは ML-Quest が決める

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    dataset: Path
        書き出したデータセットのディレクトリ

    Returns
    ----------
    base: Optional[BaseLayer]
        モデルと層の言い方と, 入れる値 (記録が無いか, 使わない問題か, 記録を
        知らない古い ML-Quest なら None)
    """
    # 記録の無い問題では, 入力の種類も調べない. 記録を知らない古い ML-Quest は
    # 関数を持たないので, 読めないときと同じく None にする
    quest = load_library("ml_quest", "active_value")
    try:
        chosen = quest.base_of(problem)
        if chosen is None:
            return None
        params = quest.example_params(
            problem, quest_kind(problem, input_kind(dataset))
        )
        base = (
            BaseLayer(text=quest.base_text(chosen), params=params)
            if params else None
        )
    except READ_ERRORS:
        return None

    return base


def logged_answers(
    problem: Any, keys: tuple[str, ...]
) -> Optional[dict[str, Any]]:
    """
    問題の設定の役割が今ある記録から学ぶ効果を見積もるなら, 役割の
    答えを返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    keys: tuple[str, ...]
        役割の中の答えの場所 (varied は常に読む)

    Returns
    ----------
    values: Optional[dict[str, Any]]
        場所から答え (答えていなければ None. varied も含む). 効果を見積もる
        で方策でなく, 今ある記録から集める役割でなければ None. 要らなく
        なった問いの古い答えは除外
    """
    # ML-Quest の答えの読み方 (ML-Quest の今ある記録から学ぶ役割と同じ
    # 見分け方)
    quest = load_library("ml_quest", "active_value")
    try:
        values = {
            key: quest.active_value(problem, f"{quest.PART}.{key}")
            for key in (
                "role", "autonomous", "collect", "varied", *keys
            )
        }
    except READ_ERRORS:
        values = {}
    if values.get("role") != "effect" or values.get("autonomous") is True \
            or values.get("collect") != "log":
        return None

    return values


def column_names(
    values: dict[str, Any], keys: dict[str, str]
) -> dict[str, Optional[str]]:
    """
    答えか説明の値から, 列の名前 (空でない文字列) を取り出す関数

    Parameters
    ----------
    values: dict[str, Any]
        答えか説明の値
    keys: dict[str, str]
        返す名前から values の場所

    Returns
    ----------
    columns: dict[str, Optional[str]]
        返す名前から列の名前 (無いか文字列でなければ None)
    """
    # 空の文字列と文字列でない値は無し
    columns: dict[str, Optional[str]] = {}
    for name, key in keys.items():
        value = values.get(key)
        columns[name] = value if isinstance(value, str) and value else None

    return columns


def uplift_columns(problem: Any) -> Optional[dict[str, Optional[str]]]:
    """
    問題の設定の役割が効果の見積もりなら, 処置の列と行の id の列を返す
    関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    columns: Optional[dict[str, Optional[str]]]
        treatment (処置の列) と id (行の id の列) の答え (答えていなければ
        None). 今ある記録から学ぶ効果の見積もりで, 記録で変えたものが値段で
        ない役割でなければ None
    """
    # 記録で変えたものが値段なら価格の最適化 (ML-Quest の効果の見積もり
    # の役割と同じ見分け方)
    values = logged_answers(problem, ("uplift.treatment", "uplift.id"))
    if values is None or values.get("varied") == "price":
        return None
    columns = column_names(
        values, {"treatment": "uplift.treatment", "id": "uplift.id"}
    )

    return columns


def price_columns(problem: Any) -> Optional[dict[str, Optional[str]]]:
    """
    問題の設定の役割が価格の最適化なら, 値段, 原価, 商品の id と
    行の id の列を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    columns: Optional[dict[str, Optional[str]]]
        price (値段の列), cost (原価の列), product (商品の id の列) と id
        (行の id の列) の答え (答えていなければ None). 今ある記録から学ぶ
        効果の見積もりで, 記録で変えたものが値段の役割でなければ None
    """
    # 記録で変えたものが値段 (ML-Quest の価格の最適化の役割と同じ
    # 見分け方)
    keys = {
        name: f"price.{name}" for name in ("price", "cost", "product", "id")
    }
    values = logged_answers(problem, tuple(keys.values()))
    if values is None or values.get("varied") != "price":
        return None
    columns = column_names(values, keys)

    return columns


def dataset_section(path: Path, key: str) -> dict[str, Any]:
    """
    書き出したデータセットの説明から, 1 つの項目を読む関数

    Parameters
    ----------
    path: Path
        書き出したデータセットのディレクトリ
    key: str
        説明の項目の名前 (uplift, price など)

    Returns
    ----------
    part: dict[str, Any]
        説明の項目 (無いか, 辞書でないか, 読めなければ空)

    Raises
    ----------
    HTTPException
        ML-EDA が無いか古い場合と, 表を読む部品 (parquet の
        pyarrow) が無い場合は 501
    """
    # ML-EDA の説明の読み方
    eda = load_library("ml_eda", "load_dataset")
    try:
        info = eda.load_dataset(path).info
    except ImportError as error:
        raise missing_reader(error) from error
    except READ_ERRORS:
        info = {}
    part = section(info, key)

    return part


def dataset_uplift(path: Path) -> dict[str, Optional[str]]:
    """
    介入の記録の表の説明から, 処置の列と行の id の列を読む関数

    Parameters
    ----------
    path: Path
        書き出したデータセットのディレクトリ (task: uplift)

    Returns
    ----------
    columns: dict[str, Optional[str]]
        treatment (処置の列) と id (行の id の列). 説明に無いか読めなければ
        None
    """
    # 説明の uplift の名前
    columns = column_names(
        dataset_section(path, "uplift"),
        {"treatment": "treatment", "id": "id"}
    )

    return columns


def described_names(
    written: dict[str, Any], answers: Optional[dict[str, Any]],
    keys: tuple[str, ...]
) -> dict[str, Optional[str]]:
    """
    列の名前を, データセットの説明を先に, 説明に項目が無ければ問題の設定の
    答えから決める関数

    Parameters
    ----------
    written: dict[str, Any]
        データセットの説明の項目 (price, demand など. 無ければ空)
    answers: Optional[dict[str, Any]]
        問題の設定の答え (その役割の問題の設定でなければ None)
    keys: tuple[str, ...]
        列の名前の場所 (説明と答えで同じ名前)

    Returns
    ----------
    columns: dict[str, Optional[str]]
        場所から列の名前 (無ければ None. 説明の値が null の項目は, その列
        が無いので答えで埋めない)
    """
    # 説明にある項目の説明の値 (null は列が無い目印) と, 説明に無い項目の
    # 問題の設定の答え
    columns = {
        key: (
            column_names(written, {key: key})[key] if key in written
            else column_names(answers or {}, {key: key})[key]
        )
        for key in keys
    }

    return columns


def price_names(
    written: dict[str, Any], answers: Optional[dict[str, Optional[str]]]
) -> dict[str, Optional[str]]:
    """
    値段, 原価, 商品の id と行の id の列の名前を, データセットの説明を先に,
    説明に項目が無ければ問題の設定の答えから決める関数

    Parameters
    ----------
    written: dict[str, Any]
        データセットの説明の price (無ければ空)
    answers: Optional[dict[str, Optional[str]]]
        問題の設定の答え (price_columns. 価格の最適化の問題の設定で
        なければ None)

    Returns
    ----------
    columns: dict[str, Optional[str]]
        price, cost, product, id の列の名前 (無ければ None. 説明の値が null
        の項目は, その列が無いので答えで埋めない)
    """
    columns = described_names(
        written, answers, ("price", "cost", "product", "id")
    )

    return columns


def demand_answers(problem: Any) -> Optional[dict[str, Any]]:
    """
    問題の設定の役割が需要の予測と発注なら, 列の答えと学ぶ分位点の
    水準を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    answers: Optional[dict[str, Any]]
        product, date, units, stock, id (列の答え. 答えていなければ None),
        levels (受け渡しの demand.levels. 受け渡しにできなければ None) と
        error (受け渡しにできない理由. できれば None). 予測で正解の
        種類が先の期間の需要の役割でなければ None. 要らなくなった問いの
        古い答えは除外
    """
    # 役割の見分け方は ML-Quest の需要の予測と発注の役割と同じ
    quest = load_library("ml_quest", "active_value")
    names = ("product", "date", "units", "stock", "id")
    try:
        role = quest.active_value(problem, f"{quest.PART}.role")
        kind = quest.active_value(problem, f"{quest.PART}.target.kind")
        answers: Optional[dict[str, Any]] = {
            name: quest.active_value(problem, f"{quest.PART}.demand.{name}")
            for name in names
        }
    except READ_ERRORS:
        role = kind = None
        answers = None
    if role != "predict" or kind != "demand" or answers is None:
        return None

    # 学ぶ水準は ML-Quest の受け渡しが決める (答えた水準に 0.5 と水準 τ を
    # 足したもの. 骨組みの config の demand.levels と同じ)
    answers.update(levels=None, error=None)
    try:
        levels = section(quest.handoff(problem), "demand").get("levels")
    except READ_ERRORS as error:
        answers["error"] = str(error)
        return answers
    if isinstance(levels, list) and levels and all(
        isinstance(level, (int, float)) and not isinstance(level, bool)
        for level in levels
    ):
        answers["levels"] = [float(level) for level in levels]

    return answers


def config_levels(config: dict[str, Any]) -> Optional[list[float]]:
    """
    学習の設定の demand.levels を読む関数

    Parameters
    ----------
    config: dict[str, Any]
        学習の設定 (project_config)

    Returns
    ----------
    levels: Optional[list[float]]
        水準の並び (無いか, 空か, 0 より大きく 1 より小さい数を小さい順に
        重ねずに並べ, 0.5 を含む並びでなければ None)
    """
    # 骨組みの学習のスクリプトが止める値は使わない (ML-Quest の需要の予測と
    # 発注の骨組みの config の確認と同じ条件)
    value = section(config, "demand").get("levels")
    if not isinstance(value, list) or not value or not all(
        isinstance(level, (int, float)) and not isinstance(level, bool)
        and 0 < level < 1 for level in value
    ) or any(
        first >= second
        for first, second in zip(value, value[1:], strict=False)
    ) or 0.5 not in value:
        return None
    levels = [float(level) for level in value]

    return levels


def demand_levels(
    problem: Any, answers: dict[str, Any]
) -> tuple[Optional[list[float]], Optional[str], list[str]]:
    """
    需要の予測と発注の学ぶ分位点の水準を, 記録のプロジェクトの学習の
    設定を先に, 無ければ問題の設定の受け渡しから決める関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem. 需要の予測と発注)
    answers: dict[str, Any]
        問題の設定の答えと受け渡しの水準 (demand_answers)

    Returns
    ----------
    levels: Optional[list[float]]
        学ぶ水準 (どちらも読めなければ None)
    origin: Optional[str]
        config (学習の設定) か problem (問題の設定) (水準が無ければ None)
    notes: list[str]
        決め方の通知 (水準の数の食い違い, 読めない学習の設定や問題の
        設定)
    """
    # 骨組みの学習のスクリプトが読むのは学習の設定の demand.levels なので,
    # 書いてあればそれを使い, 問題の設定と数が違えば知らせる
    notes: list[str] = []
    found, config = project_config(problem)
    written = None if config is None else config_levels(config)
    asked = answers.get("levels")
    if written is not None:
        if asked is not None and len(asked) != len(written):
            notes.append(
                f"学習の設定 ({PROJECT_CONFIG}) の分位点の水準の数は "
                f"{len(written)} 個で、問題の設定の {len(asked)} 個と"
                "違います。学習のスクリプトが読むのは学習の設定なので、"
                "そちらの数を使いました。問題の設定に合わせる場合は、学習の"
                "設定の demand.levels を直してください。"
            )
        return written, "config", notes
    if found:
        notes.append(
            f"学習の設定 ({PROJECT_CONFIG}) の分位点の水準 (demand.levels) を"
            "読めないので、問題の設定の水準を使いました。学習の設定を直して"
            "ください (学習のスクリプトは、0 より大きく 1 より小さい数を"
            "重複なく小さい順に並べ、0.5 を含む水準でなければ止まります)。"
        )
    if asked is None:
        reason = answers.get("error")
        notes.append(
            "問題の設定の分位点の水準を読めません。"
            + (f"{str(reason).rstrip('。.')}。" if reason else "")
        )
        return None, None, notes

    return asked, "problem", notes


def rank_size(problem: Any, dataset: Path) -> Optional[RankSize]:
    """
    ランキングの問題の設定なら, 反応の表から学習用のユーザーと品物の数を求める
    関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    dataset: Path
        反応の表のファイル (学習のスクリプトの config の data.dataset)

    Returns
    ----------
    rank: Optional[RankSize]
        学習用のユーザーと品物の数と決め方 (ランキングでなければ None.
        ランキングの役割かは is_rank で先に見て, 並べる以外では ML-Quest の
        rank_encoding を読まない)

    Raises
    ----------
    HTTPException
        ランキングで ML-Quest が古い場合と, 表を読む部品 (parquet の
        pyarrow) が無い場合は 501, 反応の表が無い場合は 404,
        数を求められない場合 (列が無い, 時刻を読めない, 学習用か検証用が
        空になるなど) は 422
    """
    # 読み方, 分割と番号の決まりは ML-Quest に任せる (学習のスクリプトと
    # 同じ数にするため). 割合はプロジェクトの config にあればそれ
    if not is_rank(problem):
        rank = None
        return rank
    quest = load_library("ml_quest", "rank_encoding")
    rates, notes = split_rates(problem)
    try:
        encoding = quest.rank_encoding(problem, dataset, **rates)
    except FileNotFoundError as error:
        table = error.filename
        message = (
            f"反応の表 {table} が見つかりません。"
            if table
            else f"反応の表が見つかりません: {error}"
        )
        raise HTTPException(404, message) from error
    except ImportError as error:
        raise missing_reader(error) from error
    except READ_ERRORS as error:
        raise HTTPException(
            422,
            "ランキングの問題で、学習用データのユーザー数とアイテム数 (入力 user "
            f"と item の大きさ) を求められません: {error}"
        ) from error
    if encoding is None:
        rank = None
        return rank

    # 数と決め方 (形の崩れた値は 422)
    try:
        rank = RankSize(
            users=encoding["users"], items=encoding["items"],
            rows=encoding["rows"], valid=rates.get("valid"),
            test=rates.get("test"),
            notes=[*notes, *(encoding.get("notes") or [])],
            problem=problem_name(problem)
        )
    except (*READ_ERRORS, ValidationError) as error:
        raise HTTPException(
            422,
            f"学習用データのユーザー数とアイテム数を読めません: {error}"
        ) from error
    if rank.users < 1 or rank.items < 1:
        raise HTTPException(
            422, "学習用の反応の記録に、ユーザーかアイテムが 1 つもありません。"
        )

    return rank


def rank_inputs(path: Path, rank: RankSize) -> DatasetInputs:
    """
    ランキングの 2 塔のモデルの入力 (ユーザーと品物の番号のワンホット) を作る
    関数

    Parameters
    ----------
    path: Path
        反応の表のファイル
    rank: RankSize
        学習用のユーザーと品物の数

    Returns
    ----------
    result: DatasetInputs
        入力 user ((件数, ユーザーの数)) と item ((件数, 品物の数)) の
        float32 (出す値の数は無し. 出力は全ての組の点数の表)
    """
    # 名前は学習のスクリプトと同梱の例 two_tower_retrieval の入力
    inputs = [
        DatasetInput(
            name=name, shape=[EXAMPLE_SIZE, size], dtype="float32",
            dataset_shape=[None, size]
        )
        for name, size in (("user", rank.users), ("item", rank.items))
    ]
    result = DatasetInputs(path=str(path), inputs=inputs, rank=rank)

    return result


@router.post("/dataset/inputs")
def read_dataset_inputs(body: DatasetBody) -> DatasetInputs:
    """
    データセットから, モデルの入力と出す値の数を読む関数

    問題の設定を渡し, それが表の生成なら, 入力の最後の次元と出す値の数を
    符号化した行の幅 (ML-Quest の table_encoding) にする (学習のスクリプト
    が学ぶ行の幅. 列の数とは違う). 並べるなら, 場所は反応の表のファイルで,
    入力 user と item の大きさを学習用のユーザーと品物の数 (ML-Quest の
    rank_encoding) にする. まとめるなら, 場所は群を作る表のファイルで,
    入力 x の幅を符号化した行の幅 (ML-EDA の describe_groups) にする.
    異常の検知のデータセットでは, 学習に使う列の数
    (ML-EDA の outputs) と, 問題の設定の度合いの決め方も返す. 効果を
    効果の見積もりのデータセットでは, 学習に使う列の数 (ML-EDA の入力 x の幅)
    と, 処置の列と行の id の列 (データセットの説明を先, 無ければ問題の設定の
    答え) も返す. 価格の最適化のデータセットでは, 特徴の列と値段の列の数
    (ML-EDA の入力 x の幅) と, 値段, 売れた数, 原価, 商品の id と行の id の列
    (データセットの説明を先, 説明に無ければ問題の設定の答え) も返す. 需要の
    記録のデータセットでは, 学習に使う列の数 (ML-EDA の入力 x の幅), 数えない列
    (データセットの説明を先, 説明に無ければ問題の設定の答え) と, 需要の予測と
    発注の問題の設定なら学ぶ分位点の水準 (記録のプロジェクトの学習の設定を先,
    無ければ問題の設定の受け渡し) も返し, 出す値の数を水準の数にする (水準が
    分からなければ無し). 元にする公開のモデルと層の記録があれば, テンプレートの部品に
    入れる値 (ML-Quest の example_params) も返す

    Parameters
    ----------
    body: DatasetBody
        データセットのディレクトリ (並べるなら反応の表, まとめるなら群を
        作る表のファイル) と, 問題の設定のファイル (任意)

    Returns
    ----------
    result: DatasetInputs
        入力 (形はバッチの次元を例の大きさにしたものと, データセットの
        形), タスク, 目的の列, クラス, 正解の種類, 出す値の数, 表の生成の
        符号化した行の幅, ランキングの学習用のユーザーと品物の数,
        クラスタリングの符号化した行の幅, 異常の検知の学習に使う列の数と
        度合いの決め方, 効果の見積もりの学習に使う列の数と数えない列, 価格の
        最適化の特徴の列と値段の列の数と列の名前, 需要の学習に使う列の数,
        数えない列と学ぶ分位点の水準

    Raises
    ----------
    HTTPException
        ML-EDA か ML-Quest が要るのに無い場合と, 表を読む部品
        (parquet の pyarrow) が無い場合は 501, ディレクトリ, 説明か
        問題の設定が無い場合は 404, 読めない場合 (知らないバージョン,
        知らない項目の組など) と, 表の生成の幅かランキングの数を
        求められない場合と, 表の生成で入力が表の行 (バッチと列の 2 次元の 1 つ)
        でない場合と, 異常の検知の問題の設定でデータセットが異常の検知の
        表でない場合と, 効果の見積もりの問題の設定でデータセットが介入の
        記録の表でない場合と, 価格の最適化の問題の設定でデータセットが
        値段を変えた記録の表でない場合と, 需要の予測と発注の問題の設定で
        データセットが需要の記録の表でない場合と, クラスタリングで群を作る列に
        答えていないか幅を求められない場合は 422. ランキングで反応の表が
        無い場合と, クラスタリングで群を作る表が無い場合は 404
    """
    # 並べるは反応の表のファイルから 2 塔の入力を, まとめるは群を作る表の
    # ファイルから符号化器の入力を作る
    path = absolute_path(body.path)
    problem = None
    if body.problem and body.problem.strip():
        problem = read_problem(absolute_path(body.problem))
        rank = rank_size(problem, path)
        if rank is not None:
            result = rank_inputs(path, rank)
            return result
        if is_group(problem):
            result = group_inputs(path, group_width(problem, path))
            return result

    # 説明のバージョンと読み方は ML-EDA に任せる
    if not path.is_dir():
        raise HTTPException(
            404, f"フォルダ {path} が見つかりません。絶対パスを確認してください。"
        )
    eda = load_library("ml_eda", "model_inputs")
    try:
        info = eda.model_inputs(path)
    except FileNotFoundError as error:
        raise HTTPException(
            404,
            f"データセット {path} が見つかりません "
            f"(dataset.yaml がありません): {error}"
        ) from error
    except ImportError as error:
        raise missing_reader(error) from error
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"データセットを読めません: {error}"
        ) from error

    # 入力の名前, 形の例, 型と, 出す値の数 (形の崩れた値は 422)
    if not isinstance(info, dict) or not isinstance(info.get("inputs"), list):
        raise HTTPException(422, "データセットの入力を読めません。")
    inputs = [
        DatasetInput(
            name=str(item["name"]), shape=example_shape(item.get("shape")),
            dtype=str(item.get("dtype") or "float32"),
            dataset_shape=list(item["shape"]),
            vocabulary=positive_int(item.get("vocabulary")),
            tokenizer=pretrained_ref(item.get("tokenizer")),
            feature_extractor=pretrained_ref(
                item.get("feature_extractor")
            ),
            image_processor=pretrained_ref(item.get("image_processor"))
        )
        for item in info["inputs"] if isinstance(item, dict)
        and "name" in item
    ]
    if not inputs:
        raise HTTPException(422, "データセットに入力がありません。")
    outputs = info.get("outputs")
    classes = info.get("classes")
    task = optional_text(info, "task")
    target = optional_text(info, "target")

    # 異常の検知の入力と出力の幅 (ML-EDA の outputs) と, 問題の設定が
    # 異常の検知の場合の表の種類の確認
    score = None if problem is None else anomaly_score(problem)
    anomaly = None
    if score is not None and task != "anomaly":
        raise HTTPException(
            422,
            "異常の検知の問題ですが、このデータセットは、データの分析の"
            "段階で異常の検知として書き出した表ではありません。異常の検知"
            "の表として書き出したデータセットを選んでください。"
        )
    if task == "anomaly":
        anomaly = AnomalyWidth(
            columns=outputs if isinstance(outputs, int)
            and not isinstance(outputs, bool) and outputs > 0 else None,
            target=target, score=score or None,
            problem=None if score is None else problem_name(problem)
        )

    # 効果の見積もりの入力 x の幅 (ML-EDA の入力 x の最後の次元), 数えない
    # 列の名前 (データセットの説明を先, 無ければ問題の設定の答え) と, 問題
    # の設定が効果の見積もりの場合の表の種類の確認
    roles = None if problem is None else uplift_columns(problem)
    uplift = None
    if roles is not None and task != "uplift":
        raise HTTPException(
            422,
            "効果を見積もる問題ですが、このデータセットは、データの分析の"
            "段階で介入の記録の表として書き出したものではありません。介入"
            "の記録の表として書き出したデータセットを選んでください。"
        )
    if task == "uplift":
        last = inputs[0].dataset_shape[-1:] if len(inputs) == 1 else []
        written = dataset_uplift(path)
        uplift = UpliftWidth(
            columns=last[0] if last and isinstance(last[0], int)
            and last[0] > 0 else None,
            outcome=target,
            treatment=written["treatment"]
            or (roles or {}).get("treatment"),
            id=written["id"] or (roles or {}).get("id"),
            problem=None if roles is None else problem_name(problem)
        )

    # 価格の最適化の入力 x の幅 (ML-EDA の入力 x の最後の次元), 列の
    # 名前 (データセットの説明を先, 説明に無ければ問題の設定の答え) と, 問題
    # の設定が価格の最適化の場合の表の種類の確認
    answers = None if problem is None else price_columns(problem)
    price = None
    if answers is not None and task != "price":
        raise HTTPException(
            422,
            "価格の最適化の問題ですが、このデータセットは、データの"
            "分析の段階で値段を変えた記録の表として書き出したものではあり"
            "ません。値段を変えた記録の表として書き出したデータセットを"
            "選んでください。"
        )
    if task == "price":
        last = inputs[0].dataset_shape[-1:] if len(inputs) == 1 else []
        names = price_names(dataset_section(path, "price"), answers)
        price = PriceWidth(
            columns=last[0] if last and isinstance(last[0], int)
            and last[0] > 0 else None,
            units=target, **names,
            problem=None if answers is None else problem_name(problem)
        )

    # 需要の予測と発注の入力 x の幅 (ML-EDA の入力 x の最後の次元),
    # 数えない列の名前 (データセットの説明を先, 説明に無ければ問題の設定の
    # 答え), 出す値の数にする学ぶ分位点の水準の数 (ML-EDA の outputs は
    # 水準 1 つあたりの 1) と, 問題の設定が需要の予測と発注の場合の表の
    # 種類の確認
    needs = None if problem is None else demand_answers(problem)
    demand = None
    if needs is not None and task != "demand":
        raise HTTPException(
            422,
            "需要の予測と発注の問題ですが、このデータセットは、データ"
            "の分析の段階で需要の記録の表として書き出したものではありま"
            "せん。需要の記録の表として書き出したデータセットを選んで"
            "ください。"
        )
    if task == "demand":
        last = inputs[0].dataset_shape[-1:] if len(inputs) == 1 else []
        levels, origin, notes = (
            (None, None, []) if needs is None
            else demand_levels(problem, needs)
        )
        demand = DemandWidth(
            columns=last[0] if last and isinstance(last[0], int)
            and last[0] > 0 else None,
            **described_names(
                dataset_section(path, "demand"), needs,
                ("units", "product", "date", "stock", "id")
            ),
            levels=levels, levels_from=origin, notes=notes,
            problem=None if needs is None else problem_name(problem)
        )
        outputs = None if levels is None else len(levels)

    # 表の生成は, 入力 (バッチと列の 2 次元) の列の次元と出す値の数を
    # 符号化した行の幅に
    table = None if problem is None else table_width(problem, path)
    if table is not None:
        if len(inputs) != 1 or len(inputs[0].shape) != 2:
            raise HTTPException(
                422,
                "表の生成の問題ですが、データセットの入力が表の行 "
                "(バッチと列の 2 次元の入力 1 つ) ではありません。入力が"
                "表の行だけのデータセットを選んでください。"
            )
        inputs = [inputs[0].model_copy(update={
            "shape": [EXAMPLE_SIZE, table.width],
            "dataset_shape": [None, table.width]
        })]
        outputs = table.width
    try:
        result = DatasetInputs(
            path=str(path), inputs=inputs, task=task, target=target,
            classes=list(classes) if isinstance(classes, list) else None,
            target_kind=optional_text(info, "target_kind"),
            target_tokenizer=pretrained_ref(info.get("target_tokenizer")),
            outputs=outputs if isinstance(outputs, int)
            and not isinstance(outputs, bool) and outputs > 0 else None,
            array=array_fit(info), table=table, anomaly=anomaly,
            uplift=uplift,
            price=price, demand=demand,
            based=None if problem is None else based_method(problem),
            base=None if problem is None else base_layer(problem, path),
            offsets={} if problem is None else contract_offsets(problem)
        )
    except ValidationError as error:
        raise HTTPException(
            422, f"データセットの入力を読めません: {error}"
        ) from error

    return result


def contract_offsets(problem: Any) -> dict[str, int]:
    """
    問題の設定の骨組みが, データセットの入力の最後の次元に足す数を求める
    関数

    数は ML-Quest の model_contract の入力の offset (効果の見積もりの
    s_learner は処置の列を入力の終わりに足すので 1) で, このアプリには
    コピーしない (テンプレートの名前で決めず, 骨組みの約束に合わせるため)

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    offsets: dict[str, int]
        入力の名前から足す数 (足さない入力と, 約束の無い骨組みは無し)

    Raises
    ----------
    HTTPException
        ML-Quest が無いか古い場合は 501
    """
    # 約束の入力のうち, 足す数のあるものだけ. 約束を読めない問題の設定は
    # 足さない (読めない理由は保存の前の約束の確認が出すため)
    quest = load_library("ml_quest", "model_contract")
    try:
        contract = quest.model_contract(problem)
    except READ_ERRORS:
        return {}
    listed = contract.get("inputs") if isinstance(contract, dict) else None
    offsets = {}
    for item in listed if isinstance(listed, list) else []:
        offset = item.get("offset") if isinstance(item, dict) else None
        if (isinstance(offset, int) and not isinstance(offset, bool)
                and offset > 0):
            offsets[str(item.get("name"))] = offset

    return offsets


def array_fit(info: Any) -> Optional[ArrayFit]:
    """
    数値の配列のデータセットの形から, 合うテンプレートと引数の値を求める関数

    テンプレートは ML-Quest の array_model_example が, 引数の値は ML-ModelControl の
    array_values が決める (規則はこのアプリに写さない). チャンネルの軸の
    読み方はデータの分析の段階で替えられるので, 問題の設定の受け渡しの
    model.example でなく, 書き出したデータセットの形から決める

    Parameters
    ----------
    info: Any
        ML-EDA の model_inputs の結果

    Returns
    ----------
    fit: Optional[ArrayFit]
        入力と正解の形と, 合うテンプレート, 引数の値, テンプレートが無いか値を求められない
        ときの案内. 正解が数値の配列のデータセットでないか, ML-Quest が
        無いか古いときは None (テンプレートを勧めるだけなので, 止めない)
    """
    # 正解が数値の配列のデータセットだけ
    fit = None
    if not isinstance(info, dict) or info.get("target_kind") != "array":
        return fit
    try:
        quest = load_library("ml_quest", "array_model_example")
        found = quest.array_model_example(info)
    except (HTTPException, *READ_ERRORS):
        return fit
    if found is None:
        return fit

    # テンプレートがあれば引数の値を (形が合わなければ理由を案内に), 無ければ理由を
    # 案内に
    example = found["example"]
    values = None
    note = None
    if example is None:
        note = no_example_note(found["input_shape"], found["target_shape"])
    else:
        try:
            values = array_values(
                example, found["input_shape"], found["target_shape"]
            )
        except ValueError as error:
            note = str(error)
    fit = ArrayFit(
        input_shape=found["input_shape"], target_shape=found["target_shape"],
        example=example, values=values, note=note
    )

    return fit


def no_example_note(
    input_shape: list[int], target_shape: list[int]
) -> str:
    """
    数値の配列の形に合うテンプレートが無いときの案内の文を作る関数

    無い理由の文は ML-Quest の array_example_gap が持つ (データの分析の段階の
    気付きと同じ理由にするため)

    Parameters
    ----------
    input_shape: list[int]
        1 件の入力の形 (チャンネル, 空間...)
    target_shape: list[int]
        1 件の正解の形

    Returns
    ----------
    note: str
        理由と, 自分で組めば使えることを伝える文

    Raises
    ----------
    HTTPException
        ML-Quest が古く array_example_gap が無い場合は 501
    """
    # 理由は「…ので」で終わる (合うテンプレートが無ければ必ず返る)
    gap = load_library("ml_quest.data", "array_example_gap")
    reason = gap.array_example_gap(input_shape, target_shape)
    lead = f"{reason}、" if reason else ""
    note = (
        f"{lead}形に合うテンプレートがありません。正解と同じ形の配列を出すモデルを自分で"
        "組み立てれば、学習と推論に使えます。"
    )

    return note


def array_target_fit(
    assembly: Optional[AssemblyParts], dataset: Any
) -> Optional[ArrayFit]:
    """
    数値の配列の問題の, 書き出したデータセットの形に合うテンプレートを求める関数

    Parameters
    ----------
    assembly: Optional[AssemblyParts]
        受け渡しの部品の組
    dataset: Any
        書き出したデータセットの場所 (ML-Quest の handoff の
        data.project_dataset)

    Returns
    ----------
    fit: Optional[ArrayFit]
        形に合うテンプレート (出力の部品が数値の配列でないか, データセットを書き出して
        いないか読めないときは None. 受け渡しの model.example は書き出す前の
        データから決めたもので, 書き出し直しで変わることがあるため, 書き出した
        後はこの値を使う)
    """
    # 出力の部品が数値の配列で, 書き出したデータセットがあるときだけ
    fit = None
    if assembly is None or assembly.output_part != "array" or not (
        isinstance(dataset, str) and dataset
    ):
        return fit
    try:
        eda = load_library("ml_eda", "model_inputs")
        info = eda.model_inputs(absolute_path(dataset))
    except (HTTPException, ImportError, *READ_ERRORS):
        return fit
    fit = array_fit(info)

    return fit


def optional_text(record: dict[str, Any], key: str) -> Optional[str]:
    """
    辞書の値を, 文字列か None にする関数

    Parameters
    ----------
    record: dict[str, Any]
        辞書
    key: str
        キー

    Returns
    ----------
    text: Optional[str]
        値の文字列 (無い場合は None. 数の列の名前なども文字列に)
    """
    value = record.get(key)
    text = None if value is None else str(value)

    return text


def section(record: Any, key: str) -> dict[str, Any]:
    """
    受け渡しの値の段階ごとの辞書を取り出す関数

    Parameters
    ----------
    record: Any
        ML-Quest の handoff の結果
    key: str
        段階の名前

    Returns
    ----------
    part: dict[str, Any]
        段階の値 (無いか辞書でない場合は空)
    """
    value = record.get(key) if isinstance(record, dict) else None
    part: dict[str, Any] = value if isinstance(value, dict) else {}

    return part


@functools.lru_cache(maxsize=1)
def example_names() -> frozenset[str]:
    """
    同梱の例の名前の一覧を返す関数 (同梱の例は起動の間に変わらないので
    1 度だけ読む)

    Parameters
    ----------
    None

    Returns
    ----------
    names: frozenset[str]
        ML-ModelControl の同梱の例の名前
    """
    names = frozenset(item["name"] for item in list_examples())

    return names


def known_example(value: Any) -> Optional[str]:
    """
    受け渡しのテンプレートの名前を, 同梱の例にあるものだけにする関数

    Parameters
    ----------
    value: Any
        ML-Quest の handoff の model.example

    Returns
    ----------
    example: Optional[str]
        同梱の例の名前 (無いか, 今の ML-ModelControl に無い名前なら None.
        開けないテンプレートを出さないため)
    """
    # 名前でない値は一覧を見ずに除く
    if not isinstance(value, str):
        example = None
        return example
    example = value if value in example_names() else None

    return example


def dataset_kind(dataset: Path) -> Optional[str]:
    """
    データセットの説明から, 元のデータの種類を読む関数

    Parameters
    ----------
    dataset: Path
        書き出したデータセットのディレクトリ

    Returns
    ----------
    kind: Optional[str]
        ML-EDA が書いた種類 (audio, image など. 無いか読めなければ None)
    """
    kind = None
    try:
        loaded = yaml.safe_load(
            (dataset / DATASET_FILE).read_text(encoding="utf-8")
        )
    except READ_ERRORS:
        return kind
    kind = optional_text(loaded, "kind") if isinstance(loaded, dict) else None

    return kind


def input_kind(dataset: Path) -> Optional[str]:
    """
    データセットの入力が画像, 文, 点群, 音声, 表のどれかを返す関数

    文は, 自前の語彙で番号にしたもの (text) と, 学習済みのモデルの tokenizer で
    番号にしたもの (pretrained_text) を分ける. 学習済みのモデルは自前の語彙の
    番号を読めず, 一から学習のテンプレートは 2 つの入力を読まないため. 音声も, 学習済みの
    モデルの特徴の抽出をかけたもの (audio) と, 波形のままのもの (waveform) を
    分ける. 読むテンプレートが違うため

    Parameters
    ----------
    dataset: Path
        書き出したデータセットのディレクトリ

    Returns
    ----------
    kind: Optional[str]
        image (4 次元の入力 1 つ), text (語彙の大きさを持つ 2 次元の入力
        1 つ), pretrained_text (tokenizer を持つ input_ids と
        attention_mask の 2 つ), pointcloud ((バッチ, 点の数, 3) の
        float32 の入力 1 つ), audio (学習済みのモデルの feature_extractor を
        持つ入力 1 つ), waveform (元のデータが音声の, 他の 3 次元の入力
        1 つ) か table (他の 2 次元の入力 1 つ). 学習済みのモデルの
        image_processor を持つ入力 1 つは, 4 次元なら image. 読めない,
        入力が 1 つでない (pretrained_text を除く), 他の形の場合は None
    """
    # 説明だけを読む ML-EDA の入力の求め方 (無い, 読めない場合はテンプレート無し)
    kind = None
    if not dataset.is_dir():
        return kind
    try:
        eda = load_library("ml_eda", "model_inputs")
        info = eda.model_inputs(dataset)
    except (HTTPException, ImportError, *READ_ERRORS):
        return kind
    inputs = info.get("inputs") if isinstance(info, dict) else None
    if not isinstance(inputs, list):
        return kind
    names = [
        item.get("name") if isinstance(item, dict) else None
        for item in inputs
    ]
    if names == ["input_ids", "attention_mask"] and pretrained_ref(
        inputs[0].get("tokenizer")
    ) is not None:
        # 学習済みのモデルの tokenizer で番号にした文 (ML-EDA の model_inputs)
        kind = "pretrained_text"
        return kind
    if len(inputs) != 1:
        return kind
    item = inputs[0]
    if not isinstance(item, dict):
        return kind
    shape = item.get("shape")
    size = len(shape) if isinstance(shape, list) else 0
    if item.get("vocabulary") is not None:
        # 単語の番号の列 (語彙の大きさを持つ 2 次元の入力) は文
        kind = "text" if size == 2 else None
        return kind
    if pretrained_ref(item.get("image_processor")) is not None:
        # 学習済みのモデルの画像の前処理器で書き出した画像 (ML-EDA の
        # model_inputs の image_processor). 平らにしたパッチなど 4 次元で
        # ない値は, 画像のテンプレートが読めないので見分けない
        kind = "image" if size == 4 else None
        return kind
    if pretrained_ref(item.get("feature_extractor")) is not None:
        # 学習済みのモデルの特徴の抽出で書き出した音声 (ML-EDA の model_inputs
        # の feature_extractor)
        kind = "audio"
        return kind
    last = shape[-1] if isinstance(shape, list) and shape else None
    if size == 3 and last == 3 and item.get("dtype") == "float32":
        # 点ごとの座標の並び (バッチ, 点の数, 3) は点群
        kind = "pointcloud"
        return kind
    if size == 3:
        # (バッチ, チャンネル, 標本の数) の波形. 形だけでは数値の配列と見分け
        # られないので, 元のデータの種類も見る
        kind = WAVEFORM_KIND if dataset_kind(dataset) == "audio" else None
        return kind
    kind = "image" if size == 4 else "table" if size == 2 else None

    return kind


def quest_kind(problem: Any, kind: Optional[str]) -> Optional[str]:
    """
    データセットの入力の種類を, ML-Quest に渡す入力の種類にする関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    kind: Optional[str]
        入力の種類 (input_kind)

    Returns
    ----------
    given: Optional[str]
        文は, 番号の付け方が作り方に合うときだけ text (学習済みの重みは
        tokenizer の番号, 一から学習は自前の語彙の番号). 波形のままの音声は,
        波形を読むテンプレートになるとき (元にする公開のモデルと層の記録を使う
        とき) だけ audio. 他はそのまま. 合わなければ None
    """
    given = kind
    if kind in TEXT_KINDS:
        based = based_method(problem) is not None
        given = "text" if (kind == "pretrained_text") == based else None
    elif kind == WAVEFORM_KIND:
        # 記録が無ければ, 音声のテンプレートは特徴の抽出をかけた入力を読む
        quest = load_library("ml_quest", "active_value")
        values = getattr(quest, "example_params", None)
        used = values is not None and bool(values(problem, "audio"))
        given = "audio" if used else None

    return given


def assembly_parts(stages: Any) -> Optional[AssemblyParts]:
    """
    受け渡しの部品の組を読む関数

    Parameters
    ----------
    stages: Any
        ML-Quest の handoff の結果

    Returns
    ----------
    parts: Optional[AssemblyParts]
        部品の組 (型 assembly でない問題と, assembly を返さない古い
        ML-Quest と, 出力の部品の識別子が無い値は None)
    """
    # 文字列でない値は無いものとして読む (後ろの比べが知らない値で止まら
    # ないため)
    value = stages.get("assembly") if isinstance(stages, dict) else None
    parts = None
    if not isinstance(value, dict) or not isinstance(
        value.get("output_part"), str
    ):
        return parts
    parts = AssemblyParts(
        output_part=value["output_part"],
        **{key: value[key] if isinstance(value.get(key), str) else None
           for key in ("method_part", "shape", "width")}
    )

    return parts


def dataset_recipe(dataset: Any) -> Optional[dict[str, Any]]:
    """
    記録のデータセットの, ML-EDA が当てはめたレシピを読む関数

    Parameters
    ----------
    dataset: Any
        データセットのディレクトリ (ML-Quest の handoff の
        data.project_dataset か, 保存先の記録のデータセット)

    Returns
    ----------
    recipe: Optional[dict[str, Any]]
        レシピ (場所が無い, 相対の場所, 読めない, 辞書でない場合は None.
        ML-Quest は None を既定の文の戻し方とみなす)
    """
    # 読めない理由は問わない (テンプレートと約束の確認は既定の戻し方で続けるため)
    recipe = None
    if not isinstance(dataset, str) or not dataset:
        return recipe
    try:
        path = absolute_path(dataset) / RECIPE_FILE
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (HTTPException, *READ_ERRORS):
        return recipe
    recipe = loaded if isinstance(loaded, dict) else None

    return recipe


def recommended_example(problem: Any, stages: Any) -> Optional[str]:
    """
    問題の設定と受け渡しの値から, 問題の役割に合うテンプレートの名前を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定 (ML-Quest の load_problem の結果)
    stages: Any
        ML-Quest の handoff の結果

    Returns
    ----------
    example: Optional[str]
        同梱の例の名前 (無ければ None). ML-Quest の model.example を先に
        使い, 無ければ, 選べる作り方 (一から学習か学習済みの重みを元に学ぶ) を
        答えた列の予測だけ, 記録のデータセットの入力の種類 (このアプリが
        読んで求める) を渡した ML-Quest の column_model_example で選ぶ
        (当たるかは column_model_applies で先に判定し, 当たらなければ
        データセットを読まない). どちらも, 記録のデータセットのレシピ (文の
        戻し方, 画像の前処理器) に合う例に recipe_model_example で決め直す.
        文と波形のままの音声は, テンプレートが読めるものだけを渡す (quest_kind)

    Raises
    ----------
    HTTPException
        ML-Quest が無いか, column_model_applies か recipe_model_example の
        無い古いバージョンの場合は 501
    """
    # ML-Quest が決めたテンプレート. 文の戻し方で替える例は, 記録のデータセットの
    # レシピを渡して ML-Quest の recipe_model_example で決め直す (選ぶ規則
    # は ML-Quest にあり, このアプリには写さない)
    model = section(stages, "model")
    given = model.get("example")
    if isinstance(given, str):
        recipe = dataset_recipe(section(stages, "data").get("project_dataset"))
        given = load_library(
            "ml_quest", "recipe_model_example"
        ).recipe_model_example(given, recipe)
    example = known_example(given)
    if example is not None:
        return example

    # テンプレートが当たる列の予測か (選べる作り方を答えたか. 古い問題に残った
    # 選べない作り方は当たらない) の判定は ML-Quest. 当たらない問題では
    # データセットを読まない
    quest = load_library("ml_quest", "column_model_applies")
    choose = quest.column_model_example
    if not quest.column_model_applies(problem):
        return example
    dataset = section(stages, "data").get("project_dataset")
    if not isinstance(dataset, str) or not dataset:
        return example
    try:
        kind = input_kind(absolute_path(dataset))
    except HTTPException:
        return example
    kind = quest_kind(problem, kind)
    # 学習済みのモデルの画像の前処理器をかけたデータセットでは, 同じモデルを
    # 読むテンプレートに替える (規則は同じく ML-Quest の recipe_model_example)
    example = known_example(
        quest.recipe_model_example(
            choose(problem, kind), dataset_recipe(dataset)
        )
    )

    return example


# 読んだ問題の設定と, 次の段階に渡す値 (handoff). キーはファイルの解決後の場所, ino, 大きさ,
# 更新時刻 (ns), 状態の変わった時刻 (ns) (データセットの sha256 の記憶と同じ形). ファイルが
# 変われば別のキーになる. 返すときはコピーを返す (書き換えが他の要求に
# 残らないため)
PROBLEM_CACHE: dict[tuple[str, int, int, int, int], list[Any]] = {}


def problem_cache_key(path: Path) -> Optional[tuple[str, int, int, int, int]]:
    """
    問題の設定のファイルの今の状態から, 記憶のキーを作る関数

    Parameters
    ----------
    path: Path
        問題の設定のファイル

    Returns
    ----------
    key: Optional[tuple[str, int, int, int, int]]
        解決後の場所, ino, 大きさ, 更新時刻 (ns), 状態の変わった時刻 (ns).
        状態を読めない場合は None
    """
    try:
        info = os.stat(path)
        key = (
            os.path.realpath(path), info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns
        )
    except (OSError, ValueError):
        return None

    return key


def read_cached_problem(
    quest: Any, path: Path, with_stages: bool = False
) -> tuple[Any, Any]:
    """
    問題の設定 (と, 必要なら次の段階に渡す値) を, ファイルが変わるまで
    キャッシュして読む関数

    問題の設定の読み込みは YAML の解析で重く, 一覧は全ての問題を読むので,
    同じファイルを読み直さないため. 読む前と読んだ後のキーが同じときだけ
    キャッシュする (読む間の書き換えをキャッシュしない)

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール
    path: Path
        問題の設定のファイル
    with_stages: bool
        handoff も求めるか

    Returns
    ----------
    found: tuple[Any, Any]
        問題の設定と, handoff の結果 (求めなかった場合は None). キャッシュした物の
        写しなので, 書き換えてもよい

    Raises
    ----------
    READ_ERRORS
        ML-Quest が読めない場合 (失敗はキャッシュしない)
    """
    key = problem_cache_key(path)
    hit = PROBLEM_CACHE.get(key) if key is not None else None
    if hit is None:
        hit = [quest.load_problem(path), {}]
        if key is not None and problem_cache_key(path) == key:
            if len(PROBLEM_CACHE) >= PROBLEM_CACHE_LIMIT:
                PROBLEM_CACHE.clear()
            PROBLEM_CACHE[key] = hit
    # 段に分けた問題は, リクエストで選んだ段だけを持つ問題の設定にし,
    # handoff は段ごとにキャッシュする
    part = CURRENT_PART.get()
    problem = scoped(quest, hit[0], part) if part_names(hit[0]) else hit[0]
    handoffs = hit[1]
    if with_stages and part not in handoffs:
        handoffs[part] = quest.handoff(problem)

    # キャッシュした物は書き換えさせない (呼び出し側の書き換えが他の要求に
    # 残らないようコピーを返す)
    return copy.deepcopy(problem), copy.deepcopy(handoffs.get(part))


def missing_record(problem_path: Path) -> str:
    """
    問題の設定にモデルの定義の保存先の記録が無い理由を返す関数

    Parameters
    ----------
    problem_path: Path
        問題の設定のファイル (from_problem が None を返したもの)

    Returns
    ----------
    reason: str
        プロジェクトを書き出していないか, 書き出したプロジェクトに定義の
        保存場所の記録が無いか (異常の検知の距離に基づく度合いは, 定義が
        要らないこと)
    """
    # プロジェクトの場所の記録の有無で分ける (読み直しの間に読めなくなった
    # 場合は, 記録の無い文に)
    quest = load_library("ml_quest", "handoff")
    try:
        stages = read_cached_problem(quest, problem_path, with_stages=True)[1]
    except READ_ERRORS:
        stages = {}
    project_path = section(stages, "project").get("path")

    # 定義の要らない異常の検知の距離に基づく度合い (学習しない)
    if section(stages, "anomaly").get("score") == "distance":
        reason = (
            "異常スコアを距離で求める (学習しない) ため、モデルの定義は"
            "必要ありません。"
        )
        return reason
    if project_path:
        reason = (
            f"学習のプロジェクト {project_path} は書き出してありますが、"
            "モデルの定義の保存先 (model.project_model_spec) が記録されて"
            "いません。学習のプロジェクトのフォルダを選ぶと、config の "
            "model.spec に保存します (無ければ学習スクリプトのテンプレートの"
            f"既定の {DEFAULT_SPEC})。"
        )
        return reason
    reason = (
        "学習のプロジェクトを書き出していません。問題の設定の段階で"
        "書き出してください (書き出した後なら ML-Quest が古いので、"
        f"{SETUP_HINT} でインストールし直してください)。"
    )

    return reason


def from_problem(problem_path: Path) -> Optional[ProjectTarget]:
    """
    問題の設定のプロジェクトの記録から, モデルの定義の保存先を求める関数

    Parameters
    ----------
    problem_path: Path
        問題の設定のファイル

    Returns
    ----------
    target: Optional[ProjectTarget]
        保存先 (記録が無い場合は None)

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501, 問題の設定を読めない場合と, 記録の
        保存先がプロジェクトの外か, プロジェクトの場所の記録が無い場合は
        422
    """
    # 読み方とバージョンの確認は ML-Quest に任せる
    quest = load_library("ml_quest", "handoff")
    try:
        problem, stages = read_cached_problem(
            quest, problem_path, with_stages=True
        )
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"問題を読めません: {error}"
        ) from error

    # 記録 (骨組みを書き出したときの保存先, プロジェクト, データセット)
    model = section(stages, "model")
    data = section(stages, "data")
    project = section(stages, "project")
    spec_path = model.get("project_model_spec")
    if not spec_path:
        target = None
        return target
    path = absolute_path(str(spec_path))
    project_path = project.get("path")
    if not project_path:
        raise HTTPException(
            422,
            "問題の設定に、学習のプロジェクトの場所 (project.path) が記録"
            "されていません。"
        )
    root = absolute_path(str(project_path))
    if not (root / PROJECT_CONFIG).is_file():
        raise HTTPException(
            422,
            f"問題の設定に記録されている学習のプロジェクト {root} に "
            f"{PROJECT_CONFIG} がありません。学習のプロジェクトを移動したか"
            "削除した場合は、"
            "問題の設定の段階で"
            "書き出し直してください。"
        )
    if not path.is_relative_to(root):
        raise HTTPException(
            422,
            f"問題の保存先 {path} が学習のプロジェクト {root} の外に"
            "あります。"
        )
    dataset = data.get("project_dataset")
    name = problem.get("name") if isinstance(problem, dict) else None
    target = ProjectTarget(
        path=str(path), source="problem", exists=path.exists(),
        project=str(root),
        dataset=str(dataset) if dataset else None,
        problem=name if isinstance(name, str) else None,
        problem_path=str(problem_path),
        assembly=assembly_parts(stages),
        composed=bool(config_networks(root))
    )
    # 数値の配列は, 書き出したデータセットの形に合うテンプレート (無ければ理由の案内).
    # 他は問題の設定の役割に合うテンプレート
    fit = array_target_fit(target.assembly, dataset)
    if fit is None:
        target.example = recommended_example(problem, stages)
    else:
        target.example = known_example(fit.example)
        target.example_note = fit.note

    return target


def named_target(target: ProjectTarget, name: str) -> ProjectTarget:
    """
    既定の保存先を, プロジェクトの models/ の下の名前の保存先に替える関数

    モデルの候補を並べるため. config の model.spec は書き換えない (ML-
    Dashboard が候補ごとに書き換えて学習するため)

    Parameters
    ----------
    target: ProjectTarget
        既定の保存先 (プロジェクトの場所を持つ)
    name: str
        models/ の下の名前 (拡張子無し)

    Returns
    ----------
    named: ProjectTarget
        models/<名前>.yaml の保存先

    Raises
    ----------
    HTTPException
        名前が規則に合わない場合, プロジェクトの場所が無い場合と, models/
        かそのファイルがリンクの場合は 422
    """
    # 保存場所の名前と同じ規則 (/ を受け取らないので models/ の直下だけ)
    if not NAME_PATTERN.fullmatch(name):
        raise HTTPException(
            422,
            f"名前 {name!r} は使えません。英数字、_、- で 64 文字までに"
            "してください (先頭に - は使えません。拡張子は付けません)。"
        )
    if target.project is None:
        raise HTTPException(
            422, "保存先となる学習のプロジェクトの場所が分かりません。"
        )

    # 同じ名前の .yaml か .yml が既にあれば, そのファイル (大文字と小文字
    # だけ違うものは実際の名前) に書く. 候補に同じ名前を 2 つ並べないため
    folder = Path(target.project) / MODELS_DIR
    choices = [folder / f"{name}{suffix}" for suffix in SPEC_SUFFIXES]
    path = next(
        (item for item in choices if item.exists() or item.is_symlink()),
        choices[0]
    )
    path = actual_entry(folder, path)

    # リンクの先には書かない (models/ の外に出ないため)
    for item in (folder, path):
        if item.is_symlink():
            raise HTTPException(
                422,
                f"保存先 {item} はシンボリックリンクです。名前で選んだ"
                "保存先がリンクの場合は書き込みません。"
            )
    named = target.model_copy(update={
        "path": str(path), "source": "name", "exists": path.exists(),
        "default": same_file(path, Path(target.path)),
        "network": network_at(target.networks, path)
    })

    return named


def actual_entry(folder: Path, path: Path) -> Path:
    """
    既にあるファイルを, ディレクトリの中の実際の名前の場所にする関数

    大文字と小文字を区別しないファイルシステムで, 確認の文と保存先に
    実際のファイル名を出すため

    Parameters
    ----------
    folder: Path
        models/ のディレクトリ
    path: Path
        名前から作った場所

    Returns
    ----------
    actual: Path
        同じファイルの実際の名前の場所 (無いか読めない場合はそのまま)
    """
    # 同じ名前があればそのまま, 無ければ大小を無視して同じファイルを探す
    actual = path
    if not path.exists():
        return actual
    try:
        children = list(folder.iterdir())
        if any(child.name == path.name for child in children):
            return actual
        for child in children:
            if child.name.casefold() == path.name.casefold() and (
                os.path.samefile(child, path)
            ):
                actual = child
                break
    except OSError:
        actual = path

    return actual


def same_file(first: Path, second: Path) -> bool:
    """
    2 つの場所が同じファイルを指すかを返す関数

    Parameters
    ----------
    first: Path
        1 つ目の場所
    second: Path
        2 つ目の場所

    Returns
    ----------
    same: bool
        同じ場所か, 両方あって同じファイルなら真
    """
    # 両方あればファイルで比べる
    same = first == second
    if same:
        return same
    if first.exists() and second.exists():
        try:
            same = os.path.samefile(first, second)
        except OSError:
            same = False
        return same

    # 無いファイルは場所の文字で比べ, 大文字と小文字だけ違う場合は保存場所が
    # 区別しないかで決める (片方だけあるなら区別する保存場所)
    if str(first).casefold() == str(second).casefold() and not (
        first.exists() or second.exists()
    ):
        same = ignores_case(first)

    return same


def ignores_case(path: Path) -> bool:
    """
    場所の保存場所が大文字と小文字を区別しないかを返す関数

    まだ無いファイルが, 既にある別の名前のファイルと同じになるかを
    見分けるため. 一番近いある上のディレクトリの名前を, 大文字と小文字を
    入れ替えて探す

    Parameters
    ----------
    path: Path
        場所 (無くてよい)

    Returns
    ----------
    ignores: bool
        区別しないなら真. 確かめられる名前が無い場合も真 (同じファイルを
        既定の定義の上書きと知らせずに書かないため)
    """
    # 大文字と小文字を入れ替えて名前の変わる, ある上のディレクトリで試す
    for parent in (path, *path.parents):
        swapped = parent.name.swapcase()
        if swapped == parent.name or not parent.exists():
            continue
        other = parent.with_name(swapped)
        try:
            ignores = other.exists() and os.path.samefile(parent, other)
        except OSError:
            ignores = False
        return ignores
    ignores = True

    return ignores


def resolve_target(
    text: str, name: Optional[str] = None, network: Optional[str] = None
) -> ProjectTarget:
    """
    プロジェクトのディレクトリか問題の設定のファイルから, モデルの定義の
    保存先を決める関数

    Parameters
    ----------
    text: str
        プロジェクトのディレクトリか問題の設定のファイル
    name: Optional[str]
        models/ の下の名前 (無いか空なら既定の保存先)
    network: Optional[str]
        2 つ以上のモデルを学ぶ課題で選ぶモデルの名前 (無いか空なら既定)

    Returns
    ----------
    target: ProjectTarget
        保存先と, どこから決めたか

    Raises
    ----------
    HTTPException
        場所が無い場合は 404, 保存先を決められない場合は 422, ML-Quest
        が要るのに無い場合は 501
    """
    # 問題の設定のファイルなら記録が要る
    path = absolute_path(text)
    if path.is_file():
        found = from_problem(path)
        if found is None:
            raise HTTPException(
                422, f"{path.name} を選べません: {missing_record(path)}"
            )
        found = with_network(found, network)
        target = check_target(with_name(found, name))
        return target
    if not path.is_dir():
        raise HTTPException(
            404, f"ファイルかフォルダ {path} が見つかりません。"
        )

    # プロジェクトのディレクトリは中の問題の設定の記録, 無ければ骨組みの既定
    found = None
    if (path / PROBLEM_FILE).is_file():
        found = from_problem(path / PROBLEM_FILE)
    if found is None:
        if not (path / PROJECT_CONFIG).is_file():
            raise HTTPException(
                422,
                f"{path} は学習のプロジェクト ({PROJECT_CONFIG} がある"
                "フォルダ) ではありません。学習のプロジェクトのフォルダ"
                "か問題のファイルを選んでください。"
            )
        # config の model.spec (無ければ骨組みの既定). リンクをたどった先も
        # プロジェクトの中に限る
        spec_path = (path / config_spec(path)).resolve()
        if not spec_path.is_relative_to(path):
            raise HTTPException(
                422, f"保存先 {spec_path} が学習のプロジェクト {path} の外に"
                "あります。"
            )
        found = ProjectTarget(
            path=str(spec_path), source="project", exists=spec_path.exists(),
            project=str(path), dataset=config_dataset(path),
            composed=bool(config_networks(path))
        )
    found = with_network(found, network)
    target = check_target(with_name(found, name))

    return target


def network_at(networks: list[ProjectNetwork], path: Path) -> Optional[str]:
    """
    その場所の定義を読むモデルの名前を返す関数

    Parameters
    ----------
    networks: list[ProjectNetwork]
        定義のファイルを持つモデル (project_networks)
    path: Path
        定義の場所

    Returns
    ----------
    name: Optional[str]
        モデルの名前 (どのモデルも読まない場所なら None)
    """
    name = next((item.name for item in networks
                 if same_file(Path(item.path), path)), None)

    return name


def with_network(
    target: ProjectTarget, network: Optional[str]
) -> ProjectTarget:
    """
    保存先に, 学習のスクリプトが定義を読むモデルの一覧を添え, 名前があればその
    モデルの定義の場所に替える関数

    Parameters
    ----------
    target: ProjectTarget
        既定の保存先
    network: Optional[str]
        config の networks にある名前 (無いか空なら既定)

    Returns
    ----------
    chosen: ProjectTarget
        使う保存先

    Raises
    ----------
    HTTPException
        その名前のモデルが無い場合は 422
    """
    # 名前が無ければ, 保存先はそのまま
    networks = project_networks(Path(target.project)) if target.project else []
    text = (network or "").strip()
    if not text:
        chosen = target.model_copy(update={
            "network": network_at(networks, Path(target.path)),
            "networks": networks
        })
        return chosen
    found = next((item for item in networks if item.name == text), None)
    if found is None:
        raise HTTPException(
            422,
            f"モデル {text} が、学習の設定 ({PROJECT_CONFIG}) の networks に"
            "ありません。学習のプロジェクトを書き出し直した場合は、問題を"
            "選び直してください。"
        )
    chosen = target.model_copy(update={
        "path": found.path, "source": "network",
        "exists": Path(found.path).exists(), "network": found.name,
        "networks": networks
    })

    return chosen


def with_name(target: ProjectTarget, name: Optional[str]) -> ProjectTarget:
    """
    名前があれば models/ の下の保存先に, 無ければ既定のままにする関数

    Parameters
    ----------
    target: ProjectTarget
        既定の保存先
    name: Optional[str]
        models/ の下の名前 (無いか空なら既定)

    Returns
    ----------
    chosen: ProjectTarget
        使う保存先
    """
    # 空白だけの名前は既定
    text = (name or "").strip()
    chosen = named_target(target, text) if text else target

    return chosen


def read_config(project: Path) -> Any:
    """
    プロジェクトの骨組みの config を読む関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    config: Any
        config の中身 (読めなければ None)
    """
    try:
        config = yaml.safe_load(
            (project / PROJECT_CONFIG).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        config = None

    return config


def config_networks(project: Path) -> dict[str, dict[str, Any]]:
    """
    骨組みの config の networks を返す関数

    networks は, 式で組み立てる課題の config だけにある. モデルごとに, 定義
    の場所 (spec) と, 式がモデルに渡すもの (inputs), 式がモデルから受け取る
    もの (outputs) を持つ

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    networks: dict[str, dict[str, Any]]
        モデルの名前から networks の 1 行 (式で組み立てる課題でなければ空)
    """
    rows = section(read_config(project), "networks")
    networks = {str(name): row for name, row in rows.items()
                if isinstance(row, dict)}

    return networks


def project_networks(project: Path) -> list[ProjectNetwork]:
    """
    式で組み立てる課題の, 定義のファイルを持つモデルを並べる関数

    2 つ以上のモデルを一緒に学ぶ課題で, 直すモデルを選べるようにするため. 相手
    と同じ定義を使うモデル (copies) は, 直すファイルを持たないので並べない.
    プロジェクトの外の場所も, 書き込まないので並べない

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    networks: list[ProjectNetwork]
        config に書いた順のモデル (ほかの課題は空)
    """
    rows = config_networks(project)
    models = section(section(read_config(project), "compose"), "models")
    root = project.resolve()
    networks = []
    for name, row in rows.items():
        spec = row.get("spec")
        if not isinstance(spec, str) or not spec.strip():
            continue
        path = (root / spec).resolve()
        if not path.is_relative_to(root):
            continue
        mark, note = network_note(name, rows, models)
        networks.append(ProjectNetwork(
            name=name, path=str(path), mark=mark, note=note
        ))

    return networks


def network_note(
    name: str, rows: dict[str, dict[str, Any]], models: dict[str, Any]
) -> tuple[Optional[str], Optional[str]]:
    """
    式で組み立てる課題のモデルの, 名前に添える語と, 定義を直すときに守ることの
    文を作る関数

    Parameters
    ----------
    name: str
        モデルの名前
    rows: dict[str, dict[str, Any]]
        config の networks
    models: dict[str, Any]
        config の compose.models (frozen は固定, follows は追う相手)

    Returns
    ----------
    mark: Optional[str]
        短い語 (普通に学習するモデルなら None)
    note: Optional[str]
        文 (守ることが無ければ None)
    """
    # 学習の間に重みがどう変わるか
    model = section(models, name)
    leader, weights = model.get("follows"), rows[name].get("weights")
    mark, texts = None, []
    if leader:
        mark = f"{leader} を追う"
        texts.append(
            f"このモデルの重みは、学習の間 {leader} の重みを追います。層の数と"
            f"幅は {leader} と同じにしてください。違うと、学習を始める前に"
            "止まります。"
        )
    elif model.get("frozen"):
        mark = "固定"
        texts.append("このモデルの重みは、学習で変わりません。")
    if weights:
        texts.append(
            f"始めの重みを {weights} から読みます。層の数と幅は、そのファイルに"
            "合わせてください。違うと、学習を始める前に止まります。"
        )

    # このモデルを追うモデル. 自分の定義を持つものは, 形をそろえる必要がある
    same = [other for other, row in rows.items() if row.get("copies") == name]
    apart = [other for other in rows if other not in same
             and section(models, other).get("follows") == name]
    if same:
        texts.append(f"{'、'.join(same)} も、この定義を使います。")
    if apart:
        texts.append(
            f"層の数か幅を変えたら、このモデルを追う {'、'.join(apart)} も同じに"
            "してください。"
        )

    return mark, "".join(texts) or None


def config_dataset(project: Path) -> Optional[str]:
    """
    骨組みの config の data.dataset を, プロジェクトのディレクトリからの
    絶対パスにして返す関数

    問題の設定の記録の無いプロジェクトでも, 学習のスクリプトが読む
    データセットの場所を, 入力と出力を作る欄の候補に出すため

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    dataset: Optional[str]
        データセットの場所 (config を読めないか, 書いていなければ None)
    """
    # 候補に出すだけなので, 読めない config は黙って候補無し
    value = section(read_config(project), "data").get("dataset")
    if not isinstance(value, str) or not value.strip():
        dataset = None
        return dataset
    dataset = str((project / value).resolve())

    return dataset


def config_spec(project: Path) -> Path:
    """
    骨組みの config の model.spec を返す関数

    学習のスクリプトが読むモデルの定義の場所に保存するため. 書いていない場合は
    networks の初めのモデルの定義, それも無いか読めない場合は骨組みの既定

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    spec: Path
        プロジェクトからのモデルの定義の場所
    """
    # 式で組み立てる課題の config には model.spec が無い
    value = section(read_config(project), "model").get("spec")
    if isinstance(value, str) and value.strip():
        spec = Path(value)
        return spec
    networks = project_networks(project)
    spec = Path(networks[0].path) if networks else DEFAULT_SPEC

    return spec


def check_target(target: ProjectTarget) -> ProjectTarget:
    """
    保存先が書けるファイルの場所かを確かめる関数

    Parameters
    ----------
    target: ProjectTarget
        保存先

    Returns
    ----------
    target: ProjectTarget
        確かめた保存先 (そのまま)

    Raises
    ----------
    HTTPException
        拡張子が小文字の YAML でない場合, 学習の設定のディレクトリ (configs/) の中,
        プロジェクトの直下の problem.yaml, data/ か outputs/ の中の場合,
        途中の名前がディレクトリでない場合と, ディレクトリなどファイルで
        ないものがある場合は 422
    """
    # YAML のファイルだけに書く
    path = Path(target.path)
    if path.suffix.lower() not in SPEC_SUFFIXES:
        raise HTTPException(
            422, f"保存先 {path} は YAML のファイル (.yaml) ではありません。"
        )

    # プロジェクトの中の他の段階のファイルは書き換えない
    if target.project is not None and path.is_relative_to(target.project):
        check_reserved(path, path.relative_to(target.project).parts)

    # 拡張子は小文字だけ (ML-Dashboard のモデルの定義の候補は小文字の拡張子
    # だけを並べるため)
    if path.suffix not in SPEC_SUFFIXES:
        raise HTTPException(
            422,
            f"保存先 {path} の拡張子が小文字ではありません。小文字の "
            ".yaml か .yml にしてください (学習・評価の段階で、モデルの定義の"
            "候補に出ないため。既にあるファイルは名前を変えてください)。"
        )

    # 途中の名前がファイルなどなら, 保存でディレクトリを作れない (壊れた
    # リンクも同じ)
    for parent in path.parents:
        if parent.is_dir():
            continue
        if parent.exists() or parent.is_symlink():
            raise HTTPException(
                422,
                f"保存先 {path} の途中にある {parent} がフォルダではあり"
                "ません。"
            )
    if path.exists() and not path.is_file():
        raise HTTPException(
            422, f"保存先 {path} はファイルではありません。"
        )

    return target


def check_reserved(path: Path, parts: tuple[str, ...]) -> None:
    """
    保存先が, プロジェクトの中の他の段階のファイルの場所でないかを確かめる
    関数

    学習の設定 (configs/ の下), 問題の設定のコピー (直下の problem.yaml),
    データと実験 (data/ と outputs/ の下) をモデルの定義で上書きしない
    ため. 大文字と小文字を区別しないファイルシステムでも同じ場所を断る
    ため, 名前は大小を無視して比べる

    Parameters
    ----------
    path: Path
        保存先
    parts: tuple[str, ...]
        プロジェクトのディレクトリからの保存先の名前の並び

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        他の段階のファイルの場所なら 422
    """
    # 直下の名前で見分ける
    head = parts[0].casefold() if parts else ""
    if head == CONFIG_DIR:
        raise HTTPException(
            422,
            f"保存先 {path} は学習の設定のフォルダ ({CONFIG_DIR}/) "
            "の中です。モデルの定義は models/ などに置いてください。"
        )
    if len(parts) == 1 and head == PROBLEM_FILE:
        raise HTTPException(
            422,
            f"保存先 {path} は、学習のプロジェクトにコピーした問題の設定 "
            f"({PROBLEM_FILE}) "
            "です。モデルの定義は models/ などに置いてください。"
        )
    if len(parts) > 1 and head in RESERVED_DIRS:
        raise HTTPException(
            422,
            f"保存先 {path} は{RESERVED_DIRS[head]} ({head}/) の中です。"
            "モデルの定義は models/ などに置いてください。"
        )


def make_parents(path: Path, project: Optional[str]) -> None:
    """
    保存先までの無いディレクトリを, プロジェクトの中だけ作る関数

    消したプロジェクトの場所を作り直したり, プロジェクトの外にディレクトリ
    を作ったりしないため

    Parameters
    ----------
    path: Path
        保存先
    project: Optional[str]
        プロジェクトのディレクトリ

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        プロジェクトが無い場合と, 保存先がプロジェクトの外の場合は 422
    OSError
        ディレクトリを作れない場合
    """
    # プロジェクトそのものは作らない
    root = Path(project) if project is not None else None
    if root is None or not root.is_dir():
        raise HTTPException(
            422, f"保存先の学習のプロジェクトのフォルダ {root} が"
            "ありません。問題の設定の段階で書き出したフォルダを選んでください。"
        )
    if not path.parent.is_relative_to(root):
        raise HTTPException(
            422, f"保存先 {path} が学習のプロジェクト {root} の外にあります。"
        )

    # プロジェクトの直下から順に, 無いものだけ作る
    missing = [
        parent for parent in path.parents
        if parent.is_relative_to(root) and parent != root
        and not parent.is_dir()
    ]
    for parent in reversed(missing):
        parent.mkdir(exist_ok=True)

    # 作った後のリンクの先もプロジェクトの中に限る
    if not path.parent.resolve().is_relative_to(root):
        raise HTTPException(
            422, f"保存先 {path} が学習のプロジェクト {root} の外にあります。"
        )


def modified_at(path: Path) -> Optional[str]:
    """
    ファイルの更新時刻を ISO 8601 の文字にする関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    stamp: Optional[str]
        手元のタイムゾーンの更新時刻 (読めなければ None)
    """
    # 一覧の並べ替えと表示の時刻 (ML-Fathom の一覧と同じ)
    try:
        moment = dt.datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        stamp = None
        return stamp
    stamp = moment.astimezone().isoformat(timespec="seconds")

    return stamp


# 一覧で, 選んだ段の無い段に分けた問題に付ける理由
CHAINED_IN_LIST = "段に分けた問題です。ML-Studio でこの問題を選ぶと開けます。"


def problem_entry(path: Path) -> ProblemEntry:
    """
    ML-Pathfinder の保存場所の問題の設定を, 一覧の 1 件にする関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    entry: ProblemEntry
        場所, 名前, 時刻, 使えるか (使えない理由), プロジェクトとデータ
        セットの場所, 保存先
    """
    # 読めないものも理由を付けて並べる (名前はディレクトリの名前)
    entry = ProblemEntry(
        path=str(path), name=path.parent.name,
        updated_at=modified_at(path), usable=False
    )
    quest = load_library("ml_quest", "handoff")
    try:
        problem = read_cached_problem(quest, path)[0]
    except READ_ERRORS as error:
        entry.reason = f"問題を読めません: {error}"
        return entry
    except HTTPException:
        # 段に分けた問題で, 選んだ段が無いもの (段を選んでいない, 別の問題の
        # 段を選んでいる). 1 件のために一覧の全てを止めない. 「段」の欄には
        # 今の問題の段しか並ばないので, 問題を選び替える案内にする
        entry.reason = CHAINED_IN_LIST
        return entry
    name = problem.get("name") if isinstance(problem, dict) else None
    created = problem.get("created_at") if isinstance(problem, dict) else None
    if not isinstance(name, str) or not created:
        entry.reason = f"{path.name} は問題のファイルではありません。"
        return entry
    entry.name = name
    entry.created_at = str(created)

    # 保存先は「プロジェクトに保存」で確かめるときと同じ決め方
    try:
        found = from_problem(path)
        if found is None:
            entry.reason = missing_record(path)
            return entry
        target = check_target(found)
    except HTTPException as error:
        entry.reason = str(error.detail)
        return entry
    entry.usable = True
    entry.project = target.project
    entry.dataset = target.dataset
    entry.target = target.path
    entry.example = target.example
    entry.composed = target.composed

    return entry


def updated_of(entry: ProblemEntry) -> str:
    """
    一覧の 1 件の更新時刻を, 並べ替えの鍵にする関数

    Parameters
    ----------
    entry: ProblemEntry
        一覧の 1 件

    Returns
    ----------
    key: str
        更新時刻の文字 (無ければ空)
    """
    # 時刻の無いものは後ろ
    key = entry.updated_at or ""

    return key


@router.get("/problems")
def list_problems(request: Request) -> ProblemList:
    """
    ML-Pathfinder の保存場所にある問題の設定の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト (request.app は問題の設定の保存場所を持つ)

    Returns
    ----------
    result: ProblemList
        保存場所の problems, 問題の設定 (更新の新しい順), 保存場所を読めない
        場合の理由

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501
    """
    # problems/<識別子>/problem.yaml (保存場所が無ければ空. ML-Fathom と同じ).
    # 保存先の problem_path と比べるための, 実際のパスの保存場所
    load_library("ml_quest", "handoff")
    root: Path = request.app.state.problems_dir
    files: list[Path] = []
    error = None
    try:
        root = root.resolve()
        if root.is_dir():
            # 消した問題のために預かった定義の片付け (問題の設定の段階だけで
            # 消した問題は, このアプリに知らされないため)
            request.app.state.carried.sweep(root)
            files = [
                child / PROBLEM_FILE for child in sorted(root.iterdir())
                if (child / PROBLEM_FILE).is_file()
            ]
    except OSError as reason:
        error = f"{root} を読めません: {reason}"
    problems = [problem_entry(file) for file in files]
    problems.sort(key=updated_of, reverse=True)
    result = ProblemList(root=str(root), problems=problems, error=error)

    return result


# 進みで, 保存した定義の形がデータセットと合わないかを求めた結果を使い
# 回す入れ物. 定義と問題の設定のファイル (場所, ino, 大きさ, 更新の時刻,
# 状態の変わった時刻) とデータセット (場所, sha256) が同じ間は, 前の結果を
# 返す (ML-Studio が何度も読み直す GET で, 形の推定を毎回しないため).
# 確かめられなかった結果と, 読む間に変わったファイルの結果はキャッシュしない
class ShapeCache:
    # キャッシュする結果の上限 (超えたら全て捨てる)
    LIMIT = 64

    def __init__(self) -> None:
        # 鍵から結果と, 複数のリクエストで共有するためのロック
        self.results: dict[tuple[Any, ...], bool] = {}
        self.lock = threading.Lock()

    @staticmethod
    def file_key(path: Path) -> tuple[Any, ...]:
        """
        ファイルの使い回しの鍵を作る関数

        Parameters
        ----------
        path: Path
            ファイル

        Returns
        ----------
        key: tuple[Any, ...]
            場所, ino, 大きさ, 更新の時刻, 状態の変わった時刻

        Raises
        ----------
        OSError
            調べられない場合
        """
        # 時刻の刻みが粗くても, 同じ大きさの書き換えを見逃さないため ctime も
        info = path.stat()
        key = (str(path), info.st_ino, info.st_size, info.st_mtime_ns,
               info.st_ctime_ns)

        return key

    def mismatched(
        self, problem: Any, problem_path: Path, spec: Path, dataset: Path,
        sha256: Optional[str], shape: Optional[dict[str, Any]] = None
    ) -> bool:
        """
        保存した定義の入力か出力の形が, データセットと合わないかを返す関数

        Parameters
        ----------
        problem: Any
            問題の設定
        problem_path: Path
            問題の設定のファイル
        spec: Path
            保存した定義のファイル
        dataset: Path
            記録のデータセット (絶対のパス)
        sha256: Optional[str]
            データセットの sha256
        shape: Optional[dict[str, Any]] = None
            保存のときに出力の形を推定して目印に残した結果 (今の定義と
            土台に合えば推定しない. 部品の一覧を読み込まずに済むため)

        Returns
        ----------
        mismatched: bool
            合わない所があれば True (確かめられない場合は False)
        """
        # 列の予測でない問題は定義を読まずに確認無し. 調べられないファイル
        # も確認無し (済みかどうかは他の決まりで)
        try:
            if not is_column(problem):
                return False
            # 段ごとに答えが違うので, 選んだ段も鍵に入れる
            key = (self.file_key(spec), self.file_key(problem_path),
                   str(dataset), sha256, CURRENT_PART.get())
        except (HTTPException, OSError):
            return False
        with self.lock:
            cached = self.results.get(key)
        if cached is not None:
            return cached

        # 定義は実験のコピーと同じ読み方 (大きさの上限, YAML の別名と深い
        # 入れ子の拒否, バージョンの移行). 循環する読み込みを避けて関数の中で
        from ml_createarchitecture.experiments import (
            MAX_SPEC_BYTES,
            parse_copy,
            read_plain,
        )

        # 確かめられないもの (ライブラリが無い, 読めない定義など) は合う
        # ものとして扱い, キャッシュしない (確認を助けるもののため)
        try:
            content = read_plain(spec, MAX_SPEC_BYTES)
            if content is None:
                return False
            if shape is not None and (
                hashlib.sha256(content).hexdigest() != shape["spec_sha256"]
            ):
                shape = None
            found, notes = column_findings(
                problem, str(problem_path), str(dataset), parse_copy(content),
                shape
            )
        except (HTTPException, *READ_ERRORS) as error:
            LOGGER.warning("定義の形を確かめられません", exc_info=error)
            return False
        mismatched = bool(found)
        if notes and not found:
            return mismatched

        # 読む間に変わったファイルの結果はキャッシュしない
        try:
            after = (self.file_key(spec), self.file_key(problem_path),
                     str(dataset), sha256, CURRENT_PART.get())
        except OSError:
            return mismatched
        if after == key:
            with self.lock:
                if len(self.results) >= self.LIMIT:
                    self.results.clear()
                self.results[key] = mismatched

        return mismatched


# 進みが求める, 保存した定義の形の確認の結果の使い回し
PROGRESS_SHAPES = ShapeCache()


def inputs_values(info: DatasetInputs) -> dict[str, Any]:
    """
    データセットから読んだ入力と出力のうち, モデルの定義に関わる値を
    取り出す関数

    行の数, 分割, 問題の名前, 作り方 (学習済みの重みを使うか) は入れない.
    データセットを書き出し直しても, これらが変わるだけなら定義を作り直す
    必要は無いため

    Parameters
    ----------
    info: DatasetInputs
        データセットから読んだ入力と出力 (read_dataset_inputs)

    Returns
    ----------
    values: dict[str, Any]
        入力ごとの名前, 型, 形, 語彙の大きさと, タスク, 出力の値の数,
        クラスの数, 正解の種類, 入力に足す数, 骨組みごとの幅
    """
    # 骨組みごとの幅 (無い骨組みは None)
    widths = {
        "table": None if info.table is None else info.table.width,
        "rank": None if info.rank is None else [
            info.rank.users, info.rank.items
        ],
        "group": None if info.group is None else info.group.width,
        "anomaly": None if info.anomaly is None else info.anomaly.columns,
        "uplift": None if info.uplift is None else info.uplift.columns,
        "price": None if info.price is None else info.price.columns,
        "demand": None if info.demand is None else [
            info.demand.columns, info.demand.levels
        ],
    }
    values = {
        "inputs": [
            item.model_dump(
                include={"name", "shape", "dtype", "dataset_shape",
                         "vocabulary"}
            )
            for item in info.inputs
        ],
        "task": info.task,
        "outputs": info.outputs,
        "classes": None if info.classes is None else len(info.classes),
        "target_kind": info.target_kind,
        "offsets": info.offsets,
        "widths": widths,
    }

    return values


def inputs_sha256(
    dataset: Path, problem_path: Optional[Path]
) -> Optional[str]:
    """
    データセットの, モデルの入力と出力に関わる値の sha256 を求める関数

    Parameters
    ----------
    dataset: Path
        データセット (絶対のパス)
    problem_path: Optional[Path]
        問題の設定のファイル

    Returns
    ----------
    sha256: Optional[str]
        値の sha256 (データセットを読めない場合は None)
    """
    # 読めないデータセットは比べない (確認を助けるもののため, 例外は出さない)
    try:
        info = read_dataset_inputs(DatasetBody(
            path=str(dataset),
            problem=None if problem_path is None else str(problem_path)
        ))
    except Exception as error:
        LOGGER.info("入力と出力の値を読めません", exc_info=error)
        return None
    text = json.dumps(
        inputs_values(info), ensure_ascii=False, sort_keys=True,
        default=str
    )
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return sha256


# 進みで, 今のデータセットの入力と出力に関わる値の sha256 を使い回す
# 入れ物. データセット (場所, sha256) と問題の設定のファイル (場所, ino,
# 大きさ, 更新の時刻, 状態の変わった時刻) が同じ間は, 前の値を返す.
# 求められなかった値と, 読む間に変わったファイルの値はキャッシュしない
class InputsCache:
    # キャッシュする値の上限 (超えたら全て捨てる)
    LIMIT = 64

    def __init__(self) -> None:
        # 鍵から値と, 複数のリクエストで共有するためのロック
        self.results: dict[tuple[Any, ...], str] = {}
        self.lock = threading.Lock()

    def sha256(
        self, dataset: Path, sha256: str, problem_path: Path
    ) -> Optional[str]:
        """
        今のデータセットの, 入力と出力に関わる値の sha256 を返す関数

        Parameters
        ----------
        dataset: Path
            記録のデータセット (絶対のパス)
        sha256: str
            データセットの sha256
        problem_path: Path
            問題の設定のファイル

        Returns
        ----------
        inputs: Optional[str]
            値の sha256 (求められなければ None)
        """
        try:
            # 段ごとに入力と出力が違うので, 選んだ段も鍵に入れる
            key = (str(dataset), sha256, ShapeCache.file_key(problem_path),
                   CURRENT_PART.get())
        except OSError:
            return None
        with self.lock:
            cached = self.results.get(key)
        if cached is not None:
            return cached
        inputs = inputs_sha256(dataset, problem_path)
        if inputs is None:
            return None

        # 読む間に変わった問題の設定の値はキャッシュしない
        try:
            after = (str(dataset), sha256, ShapeCache.file_key(problem_path),
                     CURRENT_PART.get())
        except OSError:
            return inputs
        if after == key:
            with self.lock:
                if len(self.results) >= self.LIMIT:
                    self.results.clear()
                self.results[key] = inputs

        return inputs


# 進みが求める, 入力と出力に関わる値の sha256 の使い回し
PROGRESS_INPUTS = InputsCache()


def stored_place(request: Request, problem_id: str) -> Path:
    """
    問題の保存場所の直下の識別子から, 問題の設定のファイルを探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        識別子 (ML-Pathfinder と同じ 12 桁の 16 進)

    Returns
    ----------
    path: Path
        problem.yaml の場所

    Raises
    ----------
    HTTPException
        無いか形の違う識別子, 保存場所の外を指すものと普通のファイルでない
        problem.yaml は 404, 調べられない場所は固定の文の 422
    """
    # 形の違う識別子と, ファイルでないか保存場所の外を指すものは無い物と同じ
    missing = HTTPException(404, f"問題 {problem_id} が見つかりません。")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    root: Path = request.app.state.problems_dir
    try:
        place = root / problem_id
        path = place / PROBLEM_FILE
        if place.resolve().parent != root.resolve() or path.is_symlink() or (
            not path.is_file()
        ):
            raise missing
    except OSError as error:
        LOGGER.warning("問題の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "問題の場所を調べられません (権限を確認してください)。"
        ) from error
    except (ValueError, RuntimeError) as error:
        raise missing from error

    return path


def progress_problem(
    request: Request, problem_id: str
) -> tuple[Any, Path]:
    """
    問題の保存場所の直下の識別子から, 問題の設定とその場所を読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        識別子 (ML-Pathfinder と同じ 12 桁の 16 進)

    Returns
    ----------
    found: tuple[Any, Path]
        問題の設定と, problem.yaml の場所

    Raises
    ----------
    HTTPException
        場所の決まりは stored_place と同じ. 壊れたファイルは固定の文の 422
    """
    path = stored_place(request, problem_id)

    # 例外の文は画面に出さず, ログに残す
    try:
        problem = read_problem(path)
    except HTTPException as error:
        if error.status_code != 422:
            raise
        LOGGER.warning("問題を読めません: %s", error.detail)
        raise HTTPException(
            422, "問題の設定を読めません (ファイルが壊れているか、バージョンが"
            "合いません)。"
        ) from error

    return problem, path


def record_place(value: Any) -> Optional[Path]:
    """
    問題の記録の場所を, 絶対のパスにする関数

    Parameters
    ----------
    value: Any
        記録の値 (~ から書ける)

    Returns
    ----------
    path: Optional[Path]
        リンクをたどった絶対のパス (無いか相対のパスなら None)
    """
    # 起動した場所に依る相対のパスは読まない
    if not value:
        return None
    raw = Path(str(value).strip()).expanduser()
    if not raw.is_absolute():
        return None
    path = raw.resolve()

    return path


def same_dataset(first: str, second: Any, root: Path) -> bool:
    """
    2 つの記録のデータセットの場所が同じかを返す関数

    Parameters
    ----------
    first: str
        データセットの目印にある場所
    second: Any
        今の記録のデータセットの場所
    root: Path
        相対の場所の元の学習のプロジェクト

    Returns
    ----------
    same: bool
        正規化した場所が同じなら True
    """
    # dataset_sha256 と同じ読み方 (相対はプロジェクトから)
    places = []
    for value in (first, str(second)):
        raw = Path(value).expanduser()
        full = raw if raw.is_absolute() else root / raw
        places.append(os.path.normpath(full))
    same = places[0] == places[1]

    return same


def progress_state(
    state: str,
    summary: str,
    back: Optional[str] = None,
    action: Optional[Mapping[str, Optional[str]]] = None,
) -> dict[str, Any]:
    """
    進みの応答の形を作る関数

    Parameters
    ----------
    state: str
        状態
    summary: str
        短い文
    back: Optional[str]
        戻る段階の鍵
    action: Optional[Mapping[str, Optional[str]]]
        次の操作 (label, detail, path). 無ければ None. コピーを返す

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next
    """
    progress = {
        "state": state,
        "back": back,
        "summary": summary,
        "next": None if action is None else dict(action),
    }

    return progress


# 次の操作. label は押すボタンの文と同じにする (ML-Studio の上部の
# バーから同じ文のボタンを探せるため). 保存の枠は検索の引数 dialog=project で
# 開く (段階は他にパスを持たない). 部品を並べるところからの操作は段階の頭 (path
# は None). detail は label が無くても読めるように, 何を作るかとボタンの名前を
# 書く
NEXT_BUILD = MappingProxyType({
    "label": "入力と出力を作る",
    "detail": "入力と出力を作ったら、「この場所に保存」で学習のプロジェクトに"
    "保存します。",
    "path": "/?dialog=project",
})
NEXT_COMPOSE = MappingProxyType({
    "label": "この場所に保存",
    "detail": "「調整する」を開き、部品を並べてモデルを組み立てます。組み立てたら、"
    "「データセットと学習のプロジェクト」の「この場所に保存」を押します。",
    "path": None,
})
NEXT_RECOMPOSE = MappingProxyType({
    "label": "この場所に保存",
    "detail": "問題の設定でモデルの形に関わる答えが変わりました。「調整する」を"
    "開いて部品を組み直したら、「データセットと学習のプロジェクト」の"
    "「この場所に保存」を押します。",
    "path": None,
})
NEXT_RESHAPE = MappingProxyType({
    "label": "入力と出力を作る",
    "detail": "保存した定義の形がデータセットと合いません。入力と出力を作り"
    "直したら、「この場所に保存」で保存し直します。",
    "path": "/?dialog=project",
})
NEXT_REBUILD = MappingProxyType({
    "label": "入力と出力を作る",
    "detail": "データセットが変わりました。入力と出力を作り直したら、「この"
    "場所に保存」で保存し直します。",
    "path": "/?dialog=project",
})


def model_answers(problem_path: Path) -> Optional[str]:
    """
    データセットの要らない問題で, 目印に残すモデルの定義の形に効く答えの
    バージョンを求める関数

    Parameters
    ----------
    problem_path: Path
        問題の設定のファイル

    Returns
    ----------
    answers: Optional[str]
        ML-Quest の model_answer_version (データセットの要る問題と,
        問題を読めないか求められない場合は None. 目印を残せなくても保存は
        落とさないため)
    """
    # 読めない問題と古い ML-Quest は目印に残さない (新しさが分からない).
    # 定義を書いた後に呼ぶので, どの例外でも保存は落とさない
    try:
        problem = read_problem(problem_path)
        quest = load_library("ml_quest", "model_answer_version")
        if quest.stage_needs(problem)["data"]["needed"] is not False:
            return None
        answers: Optional[str] = quest.model_answer_version(problem)
    except Exception as error:
        LOGGER.warning("答えのバージョンを求められません", exc_info=error)
        return None

    return answers


def answers_progress(
    problem: Any, mark: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    データセットの要らない問題で, 保存した定義の進みを目印の答えの
    バージョンから決める関数

    Parameters
    ----------
    problem: Any
        問題の設定
    mark: Optional[dict[str, Any]]
        定義の隣の目印 (read_mark の値. 無ければ None)

    Returns
    ----------
    progress: dict[str, Any]
        目印のバージョンが今と違えば stale, 同じなら done. 目印が無いか
        バージョンを持たない目印は, 新しさが分からない done

    Raises
    ----------
    HTTPException
        ML-Quest が model_answer_version の無い古いバージョンの場合は 501
    """
    # 比べる値が無い定義は済みにし, 新しさが分からないと書く
    saved = None if mark is None else mark["answers"]
    if saved is None:
        progress = progress_state(
            "done", "モデルの定義は保存済みです (問題の設定に合うかは"
            "分かりません)。"
        )
        return progress

    # 形に効く答えを選ぶのは ML-Quest (環境など)
    quest = load_library("ml_quest", "model_answer_version")
    if quest.model_answer_version(problem) != saved:
        progress = progress_state(
            "stale", "モデルの定義を保存した後に、問題の設定で環境など"
            "モデルの形に関わる答えが変わりました (部品を組み直して保存"
            "してください)。", "problem", NEXT_RECOMPOSE
        )
        return progress
    progress = progress_state("done", "モデルの定義は保存済みです。")

    return progress


def missing_questions(quest: Any, problem: Any) -> list[dict[str, Any]]:
    """
    問題の設定で, 直すところ (確認の error) が残る問いを並べる関数

    問いの題と節の名前は ML-Quest の questions と section_titles から取る
    (このリポジトリにコピーを持たないため. 節の名前は課題の種類で変わる).
    ml.use が真でない問題は, その問いも並べる

    Parameters
    ----------
    quest: Any
        ML-Quest のモジュール
    problem: Any
        バージョンを移した問題の設定

    Returns
    ----------
    missing: list[dict[str, Any]]
        問いの並びの順の id, section, section_title, title, answered,
        message. 問いに結べない直すところは section, title, answered を
        None にする
    """
    # 問いの識別子ごとの最初の直すところ (同じ問いの 2 つ目からは数えない)
    errors: dict[str, str] = {}
    for item in quest.check(problem):
        if item["level"] == "error":
            errors.setdefault(str(item["id"]), str(item["message"]))
    # ml.use が真でない (答えていないか, 使わないと決めた) 問題は, その問いも
    # 並べる
    if quest.get_value(problem, "ml.use") is not True:
        errors.setdefault("ml.use", "")
    missing: list[dict[str, Any]] = []
    titles = quest.section_titles(problem)
    for question in quest.questions(problem):
        if question["id"] not in errors:
            continue
        section = question["section"]
        missing.append({
            "id": question["id"], "section": section,
            "section_title": titles.get(section),
            "title": question["title"],
            "answered": bool(question.get("answered")),
            "message": errors.pop(question["id"]),
        })
    # 問いに結べない直すところ (手元のデータの確認など) は後ろに
    missing += [
        {"id": key, "section": None, "section_title": None, "title": None,
         "answered": None, "message": message}
        for key, message in errors.items()
    ]

    return missing


def missing_summary(missing: list[dict[str, Any]]) -> str:
    """
    問題の設定で直すところが残るときの, 進みの短い文を作る関数

    Parameters
    ----------
    missing: list[dict[str, Any]]
        missing_questions の結果

    Returns
    ----------
    summary: str
        最初の問いの節と題と, 直すところの数を書いた文. 答えていない問い
        だけなら「答えてください」, 答えた問いのエラーと問いに結べない
        直すところだけなら「直してください」, 両方なら「答えるか直して
        ください」で結ぶ
    """
    # 問いに結べる最初の直すところを名前で書く (ML-Studio のバーにも出るため)
    named = [item for item in missing if item["title"] is not None]
    head = "問題の設定が完了していません。"
    if not named:
        summary = (head + "問題の設定の段階の確認で「直す」と出ているところを"
                   "直してください。")
        return summary
    first = named[0]
    place = (f"「{first['section']}. {first['section_title']}」の"
             f"「{first['title']}」")
    # 答えていない問いか, 答えた値のエラー (範囲の外など) か
    unanswered = [item["answered"] is False for item in missing]
    if all(unanswered):
        verb = "に答えてください。"
    elif not any(unanswered):
        verb = "を直してください。"
    else:
        verb = "に、答えるか直してください。"
    # 件数は問いに結べない直すところも数える (そのときは「問い」と呼ばない)
    noun = "件の問い" if len(named) == len(missing) else "件"
    if len(missing) > 1:
        summary = head + f"{place}など {len(missing)} {noun}{verb}"
    else:
        summary = head + f"{place}{verb}"

    return summary


def progress_of(
    problem: Any, problem_path: Optional[Path] = None
) -> dict[str, Any]:
    """
    問題の設定と記録の場所の様子から, モデルの作成・選定の段階の進みを
    決める関数

    Parameters
    ----------
    problem: Any
        問題の設定
    problem_path: Optional[Path] = None
        問題の設定のファイル (渡すと, 保存した定義の形をデータセットと
        比べる)

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next

    Raises
    ----------
    HTTPException
        バージョンを読めない問題の設定と, 受け渡しの値を作れない問題の設定は
        422
    """
    # 要らない問題を先に採る (前提が足りなくても進める物が無いため)
    quest = load_library("ml_quest", "stage_needs")
    try:
        needs = quest.stage_needs(problem)
    except ValueError as error:
        LOGGER.warning("段階の要否を決められません", exc_info=error)
        raise HTTPException(
            422, "問題の設定のバージョンを読めません。"
        ) from error
    if needs["model"]["needed"] is False:
        # ML-Quest が理由の文を返せば, その文を出す
        progress = progress_state("skip", needs["model"].get(
            "reason", "この問題ではモデルの定義は必要ありません。"
        ))
        return progress
    data_needed = needs["data"]["needed"] is not False

    # 書きかけの問題 (ml.use が真でないか, check に error が残る) の判定
    quest = load_library("ml_quest", "section_titles")
    upgraded = quest.upgrade_problem(problem)
    unfinished = quest.get_value(upgraded, "ml.use") is not True or any(
        item["level"] == "error" for item in quest.check(upgraded)
    )
    if unfinished:
        missing = missing_questions(quest, upgraded)
        progress = progress_state(
            "blocked", missing_summary(missing), "problem"
        )
        progress["missing"] = missing
        return progress

    # 受け渡しの値を作れない問題 (時刻の分け方で反応が空など) は 422.
    # TypeError と KeyError などは握らない (500)
    try:
        stages = quest.handoff(problem)
    except ValueError as error:
        LOGGER.warning("受け渡しの値を作れません", exc_info=error)
        raise HTTPException(
            422, "問題の設定から受け渡しの値を作れません。"
        ) from error

    # 形のエラーは握らない (500)
    model = stages["model"]
    data = stages["data"]

    # 前提 (学習のプロジェクトと, 要るならデータセット)
    root = record_place(stages["project"].get("path"))
    if root is None:
        progress = progress_state(
            "blocked", "学習のプロジェクトを書き出していません (問題の設定の"
            "段階で書き出してください)。", "problem"
        )
        return progress
    if not (root / PROJECT_CONFIG).is_file():
        progress = progress_state(
            "blocked", f"記録されている学習のプロジェクトに {PROJECT_CONFIG}"
            " がありません (問題の設定の段階で書き出し直してください)。",
            "problem"
        )
        return progress
    sha256 = None
    value = data.get("project_dataset")
    if data_needed:
        reason: Optional[str] = "missing"
        if value:
            sha256, reason = PROGRESS_SHA256.sha256(str(value), root)
        if reason == "unreadable":
            raise OSError("データセットを読めません")
        if sha256 is None:
            progress = progress_state(
                "blocked", "データセットを書き出していません (データの分析の"
                "段階で書き出してください)。", "data"
            )
            return progress

    # 記録の場所の定義 (記録が無ければまだ)
    recorded = model.get("project_model_spec")
    spec = record_place(recorded)
    if recorded and (spec is None or not spec.is_relative_to(root)):
        progress = progress_state(
            "blocked", "記録されているモデルの定義の保存先が、絶対パスで"
            "ないか、学習のプロジェクトの外にあります (問題の設定の段階で"
            "書き出し直してください)。", "problem"
        )
        return progress
    if spec is None or not spec.is_file():
        progress = progress_state(
            "none", "モデルの定義をまだ保存していません。", None,
            NEXT_BUILD if data_needed else NEXT_COMPOSE
        )
        return progress

    # 目印にあるデータセットと今のデータセット (目印が無いか別の場所は
    # 新しさ不明). 形がデータセットと合わない定義は済みにしない (学習が
    # 必ず失敗するため)
    done = progress_state("done", "モデルの定義は保存済みです。")
    mark = read_mark(spec)
    if not data_needed:
        progress = answers_progress(problem, mark)
        return progress
    known = (
        mark is not None and mark["path"] is not None
        and same_dataset(mark["path"], value, root)
    )
    changed = mark is not None and known and mark["sha256"] != sha256

    # データセットが変わっても, 入力と出力に関わる値が保存したときと同じ
    # なら古くない (書き出し直すたびに, 作り直す必要の無い定義を古いと
    # 出さないため). 値を比べられない場合は古い
    dataset_path = root / Path(str(value)).expanduser()
    same_inputs = (
        changed and mark is not None and mark["inputs"] is not None
        and problem_path is not None and sha256 is not None
        and PROGRESS_INPUTS.sha256(dataset_path, sha256, problem_path)
        == mark["inputs"]
    )
    if changed and not same_inputs:
        progress = progress_state(
            "stale", "モデルの定義を保存した後にデータセットが変わりました"
            " (入力と出力を作り直して保存してください)。", "data",
            NEXT_REBUILD
        )
        return progress

    # 形がデータセットと合わない定義は済みでなく none (学習が必ず失敗
    # するため)
    if problem_path is not None and PROGRESS_SHAPES.mismatched(
        problem, problem_path, spec, dataset_path, sha256,
        None if mark is None else mark["output"]
    ):
        progress = progress_state(
            "none", "保存したモデルの定義の入力か出力の形が、データセットと"
            "合いません (入力と出力を作り直して保存してください)。", None,
            NEXT_RESHAPE
        )
        return progress
    if not known:
        progress = progress_state(
            "done", "モデルの定義は保存済みです (データセットに合うかは"
            "分かりません)。"
        )
        return progress
    if changed:
        progress = progress_state(
            "done", "モデルの定義は保存済みです (データセットを書き出し"
            "直しましたが、入力と出力は変わっていません)。"
        )
        return progress

    return done


@router.get("/progress")
def get_progress(
    request: Request, problem: str, part: Optional[str] = None
) -> dict[str, Any]:
    """
    ML-Studio の段階の並びに出す, モデルの作成・選定の段階の進みを問題の単位で
    返す関数

    記録の場所の定義だけを数え (models/ の下の別の名前の定義は数えない),
    読むだけでファイルは動かさない. 動いている処理は無いので running は
    返さない

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)
    part: Optional[str] = None
        段に分けた問題で見る段の名前

    Returns
    ----------
    progress: dict[str, Any]
        state (skip, blocked, stale, done, none), summary (短い文), back
        (blocked と stale では戻る段階の鍵 problem か data. 他は None),
        next (none と stale では次の操作の label, detail, path. 他は None)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 壊れた問題のファイルと読めない
        場所は 422
    """
    # 読めない場所は 422 (例外の文は出さない). 形のエラーは 500
    # 段に分けた問題では, ML-Studio が引数で渡した段で決める
    if part is not None:
        CURRENT_PART.set(part)
    found, path = progress_problem(request, problem)
    try:
        progress = progress_of(found, path)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("記録の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "記録された場所を調べられません (権限があること、リンク"
            "が循環していないことを確認してください)。"
        ) from error

    return progress


@router.post("/project/target")
def project_target(body: TargetBody) -> ProjectTarget:
    """
    プロジェクトのモデルの定義の保存先を返す関数

    Parameters
    ----------
    body: TargetBody
        プロジェクトのディレクトリか問題の設定のファイルと, models/ の下の
        名前か選んだモデル

    Returns
    ----------
    target: ProjectTarget
        保存先, プロジェクトとデータセットの場所, 既にあるか, モデルの一覧
    """
    target = resolve_target(body.path, body.name, body.network)

    return target


def contract_widths(kind: str, info: DatasetInputs) -> dict[str, int]:
    """
    データセットから入力と出力を作るときの数を, 骨組みの約束の入力の形の
    最後の大きさの鍵の数にする関数

    Parameters
    ----------
    kind: str
        骨組みの型 (ML-Quest の model_contract の skeleton)
    info: DatasetInputs
        データセットから読んだ入力と出力 (read_dataset_inputs)

    Returns
    ----------
    widths: dict[str, int]
        最後の大きさの鍵 (features, users, items) から数 (分からない鍵と,
        数を求めない骨組みは無し)
    """
    # 骨組みの型ごとに, 同じ意味の数だけを使う形 (別の役割の数との
    # 比べを避けるため)
    widths = {}
    parts = {"anomaly": info.anomaly, "uplift": info.uplift,
             "price": info.price, "demand": info.demand}
    part = parts.get(kind)
    if kind == "table" and info.table is not None:
        widths["features"] = info.table.width
    elif kind == "rank" and info.rank is not None:
        widths["users"] = info.rank.users
        widths["items"] = info.rank.items
    elif kind == "group" and info.group is not None:
        widths["features"] = info.group.width
    elif part is not None and part.columns is not None:
        widths["features"] = part.columns

    return widths


def dataset_widths(
    target: ProjectTarget, kind: str
) -> tuple[dict[str, int], Optional[str]]:
    """
    保存先の記録のデータセットから, 骨組みの約束の最後の大きさの数を
    求める関数

    「データセットから入力と出力を作る」と同じ読み方 (同じ数で作った定義を
    約束に合うとみなすため)

    Parameters
    ----------
    target: ProjectTarget
        保存先 (記録のデータセットと問題の設定のファイル)
    kind: str
        骨組みの型

    Returns
    ----------
    widths: dict[str, int]
        最後の大きさの鍵から数 (読めなければ空)
    note: Optional[str]
        数を求められない理由 (求められれば None)
    """
    # 記録が無いか読めないデータセットは, 名前と出力だけの確認 (数は
    # 確認の助けなので, 読めない理由を問わず保存を止めない)
    note: Optional[str]
    if target.dataset is None:
        note = ("問題の設定にデータセットの場所が記録されていないため、"
                "データセットで決まる形の最後の次元の大きさは確認していません。")
        return {}, note
    try:
        info = read_dataset_inputs(DatasetBody(
            path=target.dataset, problem=target.problem_path
        ))
    except Exception as error:
        note = (f"記録されているデータセット {target.dataset} を読めない"
                "ため、データセットで決まる形の最後の次元の大きさは確認して"
                f"いません: {dataset_reason(error)}")
        return {}, note
    widths = contract_widths(kind, info)
    note = None

    return widths, note


def contract_findings(
    target: ProjectTarget, spec: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """
    定義が, 保存先の問題の設定の骨組みの学習のスクリプトが読む入力と出力の
    約束に合うかを確かめる関数

    約束は ML-Quest の model_contract と check_model_contract が持ち, この
    アプリにはコピーしない. 型 assembly の文の約束は戻し方で変わるので,
    記録のデータセットのレシピから ML-Quest の recipe_decoding で読んだ
    戻し方を渡す. 定義の出力は形を持たないので, 出力の形の大きさ
    だけは, ML-ModelControl の形の推定の結果と約束の数をこのアプリで比べる

    Parameters
    ----------
    target: ProjectTarget
        保存先 (問題の設定から決めたものだけを確かめる)
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は直す場所)
    notes: list[str]
        確認の通知 (最後の大きさを確かめていない理由など)
    widths: dict[str, int]
        比べた大きさの数 (データセットの数と学ぶ水準の数 levels)

    Raises
    ----------
    HTTPException
        ML-Quest が無いか古い場合は 501, 問題の設定が無い場合は 404, 読め
        ない場合と確かめられない場合は 422
    """
    # 問題の設定の無い保存先と, 約束の無い骨組みは確認無し
    if target.problem_path is None:
        return [], [], {}
    quest = load_library("ml_quest", "recipe_decoding")
    problem = read_problem(Path(target.problem_path))
    decoding = quest.recipe_decoding(dataset_recipe(target.dataset))
    try:
        contract = quest.model_contract(problem, decoding)
    except READ_ERRORS as error:
        raise HTTPException(
            422,
            f"学習スクリプトのテンプレートの入力と出力の約束を読めません: {error}"
        ) from error
    if contract is None:
        return [], [], {}

    # 最後の大きさは, データセットから入力と出力を作るときと同じ数. 学ぶ
    # 水準の数はデータセットに依らず, 学習の設定か問題の設定から
    kind = str(contract.get("skeleton"))
    widths, note = dataset_widths(target, kind)
    levels = learned_levels(problem) if kind == "demand" else None
    if levels is not None:
        widths["levels"] = levels
    try:
        found = quest.check_model_contract(problem, spec, widths, decoding)
    except READ_ERRORS as error:
        raise HTTPException(
            422,
            f"学習スクリプトのテンプレートの入力と出力の約束と比べられません: {error}"
        ) from error
    # 1 件あたりの出力の形がベクトルでない出力 (並びなど) は, 大きさを
    # 比べる軸を約束が持たないので, ここでは比べない (正解が文の語彙の数は
    # form_findings が比べる)
    listed = contract.get("outputs") if isinstance(contract, dict) else None
    flat = {**contract, "outputs": [
        item for item in (listed if isinstance(listed, list) else [])
        if not isinstance(item, dict)
        or item.get("shape") in (None, "vector")
    ]}
    notes = [] if note is None else [note]
    if note is None:
        notes += unchecked_widths(flat, widths)

    # 出力の形の大きさは, 定義の形の推定の結果と約束の比べ
    sized, unsized = output_size_findings(flat, spec, widths)
    found = [*found, *sized]
    notes += unsized

    return found, notes, widths


def port_shape(
    port: Any, names: dict[str, Any], given: Optional[list[Optional[int]]]
) -> Optional[list[Optional[int]]]:
    """
    式がモデルに渡すものの形を, バッチの次元を足して返す関数

    Parameters
    ----------
    port: Any
        config の networks の inputs の 1 つ (shape は 1 件の形, data は形を
        まねるデータの名前)
    names: dict[str, Any]
        config の data.names (式で使う名前から, データセットの中の名前)
    given: Optional[list[Optional[int]]]
        データセットの 1 件の中身 x の形 (分からなければ None)

    Returns
    ----------
    shape: Optional[list[Optional[int]]]
        形 (先頭はバッチの None. データを読むまで決まらなければ None)
    """
    # 形の書いていないものは, データの 1 件の中身を渡すときだけ形が分かる
    sizes = port.get("shape") if isinstance(port, dict) else None
    if isinstance(sizes, list):
        shape: Optional[list[Optional[int]]] = [None, *sizes]
        return shape
    source = port.get("data") if isinstance(port, dict) else None
    shape = given if source is not None and names.get(source) == "x" else None

    return shape


def formula_findings(
    target: ProjectTarget, spec: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    式で組み立てる課題で, 定義の入力と出力が, 式がモデルに渡すものとモデル
    から受け取るものに合うかを確かめる関数

    学習のスクリプトは, 式に書いた順にモデルへ渡す. このため, 名前は比べず
    に, 数と, 並び順の同じもの同士の形を比べる

    Parameters
    ----------
    target: ProjectTarget
        保存先
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は直す場所)
    notes: list[str]
        形を確かめなかった理由
    """
    # 保存先の定義を読むモデル (学習に使わない名前の保存先は確認無し)
    if target.project is None or target.network is None:
        return [], []
    config = read_config(Path(target.project))
    row = config_networks(Path(target.project)).get(target.network)
    if row is None:
        return [], []

    # 渡すものと受け取るものの数 (入力の数が違えば, 形は比べない)
    found = []
    for key, label, verb in (("inputs", "入力", "に渡すもの"),
                             ("outputs", "出力", "から受け取るもの")):
        wanted, listed = section(row, key), section(spec, key)
        if len(wanted) != len(listed):
            found.append({
                "level": "error", "id": key,
                "message": (f"式がこのモデル{verb}は {len(wanted)} つ "
                            f"({'、'.join(map(str, wanted))}) です。定義の"
                            f"{label}を {len(wanted)} つにしてください (今は "
                            f"{len(listed)} つ)。")
            })
    ports, inputs = section(row, "inputs"), section(spec, "inputs")
    if len(ports) != len(inputs):
        return found, []

    # データの 1 件の中身を渡すモデルだけ, データセットを読む (読めなくても
    # 保存は継続. 確認を助けるもののため)
    given, notes = None, []
    if target.dataset is not None and any(
        isinstance(port, dict) and "shape" not in port
        for port in ports.values()
    ):
        try:
            items = read_dataset_inputs(DatasetBody(
                path=target.dataset, problem=target.problem_path
            )).inputs
            given = next((item.dataset_shape for item in items
                          if item.name == "x"), None)
        except Exception as error:
            notes = [f"記録されているデータセット {target.dataset} を読めない"
                     f"ため、入力の形は確認していません: "
                     f"{dataset_reason(error)}"]

    # 並び順の同じもの同士の形 (先頭のバッチと, 決まらない次元は比べない)
    names = section(section(config, "data"), "names")
    for (name, port), (own, entry) in zip(
        ports.items(), inputs.items(), strict=True
    ):
        dims = port_shape(port, names, given)
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if dims is None or not isinstance(shape, list):
            continue
        if len(shape) != len(dims) or any(
            at > 0 and dim is not None and dim != shape[at]
            for at, dim in enumerate(dims)
        ):
            found.append({
                "level": "error", "id": f"inputs.{own}",
                "message": (f"入力 {own} の形を、式が渡す {name} の形 "
                            f"{shape_text(dims)} にしてください (今は "
                            f"{shape_text(shape)})。")
            })

    return found, notes


def learned_levels(problem: Any) -> Optional[int]:
    """
    需要の予測と発注の学ぶ分位点の水準の数を, データセットに依らず
    求める関数

    「データセットから入力と出力を作る」と同じ決め方 (記録のプロジェクトの
    学習の設定の demand.levels を先, 無ければ問題の設定の受け渡し)

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    count: Optional[int]
        水準の数 (需要の予測と発注でないか, どちらも読めなければ None.
        その場合は約束の size で見る)
    """
    # 役割の答えと, 学習の設定を先にした水準
    answers = demand_answers(problem)
    if answers is None:
        return None
    levels = demand_levels(problem, answers)[0]
    count = None if levels is None else len(levels)

    return count


def unchecked_widths(contract: Any, widths: dict[str, int]) -> list[str]:
    """
    データセットを読めたのに数を求められず, 確かめなかった入力の形の最後の
    大きさの通知を作る関数

    Parameters
    ----------
    contract: Any
        骨組みの約束 (ML-Quest の model_contract)
    widths: dict[str, int]
        求めた最後の大きさの鍵から数

    Returns
    ----------
    notes: list[str]
        確かめなかった入力と出力ごとの通知 (全て確かめたなら空)
    """
    # 約束の数も渡した数も無い, 鍵を持つ入力と出力 (崩れた約束は通知
    # 無し)
    notes = []
    for key, word in (("inputs", "入力"), ("outputs", "出力")):
        items = contract.get(key) if isinstance(contract, dict) else None
        notes += [
            f"{item.get('label') or item['width']} をデータセットから求め"
            f"られないため、{word} {item.get('name') or item.get('text')} "
            "の形の最後の次元の大きさは確認していません。"
            for item in (items if isinstance(items, list) else [])
            if isinstance(item, dict) and item.get("width")
            and item.get("size") is None and item["width"] not in widths
        ]

    return notes


def output_pairs(
    contract: Any, outputs: dict[str, Any]
) -> list[tuple[dict[str, Any], str]]:
    """
    大きさの決まる約束の出力の項目に, 定義の出力の名前を当てる関数

    Parameters
    ----------
    contract: Any
        骨組みの約束 (ML-Quest の model_contract)
    outputs: dict[str, Any]
        定義の出力 (名前から出どころ)

    Returns
    ----------
    pairs: list[tuple[dict[str, Any], str]]
        項目と定義の出力の名前の組 (定義に無い名前と, 数が合わず当てられ
        ない名前を問わない項目は除く. 名前と数のエラーは約束の比べが出す)
    """
    # 名前を決めた項目は同じ名前, 名前を問わない項目は他の出力に順に当て
    # (数が合う場合だけ)
    listed = contract.get("outputs") if isinstance(contract, dict) else None
    items = [item for item in (listed if isinstance(listed, list) else [])
             if isinstance(item, dict)]
    names = [item.get("name") for item in items if item.get("name")]
    pairs = [(item, str(item["name"])) for item in items
             if item.get("name") and item["name"] in outputs]
    free = [item for item in items if not item.get("name")]
    rest = [str(name) for name in outputs if name not in names]
    if free and len(free) == len(rest):
        pairs += list(zip(free, rest, strict=True))
    pairs = [(item, name) for item, name in pairs
             if item.get("width") or item.get("size") is not None]

    return pairs


def inferred_shapes(spec: dict[str, Any]) -> dict[str, Any]:
    """
    定義の形を推定する関数

    Parameters
    ----------
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    result: dict[str, Any]
        ML-ModelControl の infer の結果 (推定で起きたエラーは, issues の
        1 件のエラーにした空の結果)
    """
    # 推定は定義を書き換えるのでコピーで (推定で起きたエラーは, 確認の助け
    # なので保存を止めない)
    try:
        result: dict[str, Any] = infer(copy.deepcopy(spec))
    except Exception as error:
        result = {
            "issues": [{"severity": "error", "node": None,
                        "message": f"{type(error).__name__}: {error}"}],
            "nodes": {}, "outputs": {}, "estimated_only": False,
            "params": None
        }

    return result


def computed_error(result: dict[str, Any], ref: Any, name: str) -> bool:
    """
    出力か, 定義のノードの計算がエラーになったかを返す関数

    推定の上限で求めなかった場合と, 定義の形のエラーは含まない (学習で
    必ず止まるとは言えないため)

    Parameters
    ----------
    result: dict[str, Any]
        形の推定の結果 (inferred_shapes)
    ref: Any
        出力の出どころ (定義の outputs の値)
    name: str
        出力の名前

    Returns
    ----------
    failed: bool
        出力の値かノードの結果にエラーがあれば True
    """
    # 出力そのものと, ノードの結果のエラー (出どころより前のノードで止まると
    # 出どころには結果が無いので, どのノードでも)
    value = result["outputs"].get(name)
    nodes = result["nodes"].values()
    failed = bool(
        (isinstance(value, dict) and value.get("error"))
        or any(isinstance(node, dict) and node.get("error") for node in nodes)
    )

    return failed


def unsized_reason(result: dict[str, Any], ref: Any, name: str) -> str:
    """
    出力の形を推定できなかった理由を, 出力の出どころのノードの結果と推定
    の上限から選ぶ関数

    Parameters
    ----------
    result: dict[str, Any]
        形の推定の結果 (inferred_shapes)
    ref: Any
        出力の出どころ (定義の outputs の値. ノードの名前と出力の名前)
    name: str
        出力の名前

    Returns
    ----------
    reason: str
        理由の文
    """
    # 出力そのもののエラー, 出どころのノードのエラー, 推定の上限, 定義の
    # エラーの順
    value = result["outputs"].get(name)
    node = result["nodes"].get(str(ref).partition(":")[0])
    issues = result["issues"]
    limits = [str(issue.get("message")) for issue in issues
              if issue.get("code") == "input_too_large"]
    errors = [str(issue.get("message")) for issue in issues
              if issue.get("severity") == "error"]
    if isinstance(value, dict) and value.get("error"):
        reason = str(value["error"])
    elif isinstance(node, dict) and node.get("error"):
        reason = str(node["error"])
    elif result.get("estimated_only"):
        reason = (f"パラメータ数 ({result.get('params')}) が形の推定の上限"
                  "を超えるので、形を推定しません。")
    elif limits:
        reason = limits[0]
    elif errors:
        reason = errors[0]
    else:
        reason = "形を推定できません。"

    return reason


def shape_reason(value: Any) -> Optional[str]:
    """
    推定した出力の値が, バッチの次元を持つテンソルでない理由を返す関数

    Parameters
    ----------
    value: Any
        出力の形の推定の結果 (infer の outputs の値)

    Returns
    ----------
    reason: Optional[str]
        理由の文 (バッチの次元を持つテンソルなら None)
    """
    # テンソルでない値と, 次元の無いテンソル
    kind = value.get("kind") if isinstance(value, dict) else None
    shape = value.get("shape") if isinstance(value, dict) else None
    reason = None
    if kind != "tensor" or not isinstance(shape, list):
        reason = f"出力がテンソルではありません (種類 {kind})。"
    elif not shape:
        reason = "出力がバッチの次元が無いテンソルです (形 [])。"

    return reason


def batch_free_size(shape: list[int]) -> int:
    """
    バッチの次元を除いた大きさ (残りの次元の大きさの積) を求める関数

    出力を (件数,) か (件数, 数) に reshape して読む骨組み
    (RESHAPED_SKELETONS) では, 最後の大きさでなく積で比べる ((件数,) は 1)

    Parameters
    ----------
    shape: list[int]
        出力の形 (最初がバッチの次元)

    Returns
    ----------
    size: int
        バッチの次元を除いた大きさ
    """
    # 残りの次元の積
    size = 1
    for value in shape[1:]:
        size *= value

    return size


def output_size(item: dict[str, Any], widths: dict[str, int]) -> Any:
    """
    約束の出力の項目の大きさの数を求める関数

    ML-Quest の check_model_contract と同じ決め方 (最後の大きさの鍵の数が
    あれば, その数に足す数 offset を足し, 無ければ決まった数 size)

    Parameters
    ----------
    item: dict[str, Any]
        約束の出力の項目
    widths: dict[str, int]
        データセットから求めた最後の大きさの鍵から数

    Returns
    ----------
    size: Any
        大きさの数 (鍵の数も決まった数も無ければ None)
    """
    # 足す数の無い項目は 0
    width = str(item.get("width"))
    offset = item.get("offset")
    if width in widths:
        added = (offset if isinstance(offset, int)
                 and not isinstance(offset, bool) else 0)
        return widths[width] + added

    return item.get("size")


def output_size_findings(
    contract: Any, spec: dict[str, Any], widths: dict[str, int]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    定義の出力の形の大きさを, 形の推定で求めて約束の数と比べる関数

    定義の出力は形を持たないので, 定義の入力の形から ML-ModelControl の
    形の推定で求める (入力の形のエラーは入力の比べが出すので, 入力の形は
    定義のまま)

    Parameters
    ----------
    contract: Any
        骨組みの約束 (ML-Quest の model_contract)
    spec: dict[str, Any]
        保存する定義
    widths: dict[str, int]
        データセットから求めた最後の大きさの鍵から数

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は outputs.<名前>)
    notes: list[str]
        形を推定できず確かめなかった出力ごとの通知
    """
    # 渡した数を約束の数より先に (入力の比べと同じ). 数の無い出力は確認
    # 無し (通知は unchecked_widths)
    listed = spec.get("outputs")
    outputs = listed if isinstance(listed, dict) else {}
    pairs: list[tuple[dict[str, Any], str, int]] = []
    for item, name in output_pairs(contract, outputs):
        size = output_size(item, widths)
        if isinstance(size, int):
            pairs.append((item, name, size))
    if not pairs:
        return [], []

    # 推定した形の大きさと約束の数の比べ (reshape して読む骨組みはバッチの
    # 次元を除いた積)
    reshaped = contract.get("skeleton") in RESHAPED_SKELETONS
    result = inferred_shapes(spec)
    found = []
    notes = []
    for item, name, size in pairs:
        value = result["outputs"].get(name)
        if value is None or (isinstance(value, dict) and "error" in value):
            why = unsized_reason(result, outputs[name], name)
            notes.append(f"出力 {name} の形を推定できないので、大きさは確認"
                         f"していません: {why}")
            continue
        why_not = shape_reason(value)
        if why_not is not None:
            notes.append(f"出力 {name} の大きさは確認していません: "
                         f"{why_not}")
            continue
        found += size_findings(item, name, size, value["shape"], reshaped)

    return found, notes


def size_findings(
    item: dict[str, Any], name: str, size: int, shape: list[int],
    reshaped: bool
) -> list[dict[str, Any]]:
    """
    出力の形の大きさを, 約束の数と比べる関数

    Parameters
    ----------
    item: dict[str, Any]
        約束の出力の項目
    name: str
        定義の出力の名前
    size: int
        骨組みが読む数
    shape: list[int]
        推定した出力の形 (最初がバッチの次元)
    reshaped: bool
        骨組みが出力を reshape して読むか (真ならバッチの次元を除いた積,
        偽なら (件数, 数) の 2 次元で比べる)

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (合えば空. 2 次元は最後の大きさ, 他は形を添えた文)
    """
    # reshape して読む骨組みは積, 他は (件数, 数) の形
    label = item.get("label")
    expected = f"{label} {size}" if label else f" {size}"
    actual: Optional[int]
    if reshaped:
        actual = batch_free_size(shape)
        message = (
            f"出力 {name} のバッチの次元を除いた大きさ (残りの次元の積) "
            f"を{expected} にしてください (今は形 {shape} で {actual})。"
        )
    else:
        actual = shape[-1] if len(shape) == 2 else None
        message = (
            f"出力 {name} を (件数, {expected.strip()}) の 2 次元の形に"
            "してください (学習スクリプトのテンプレートは出力をそのまま使います。"
            f"今は形 {shape})。"
        )
    if actual == size:
        return []
    if len(shape) == 2:
        message = (f"出力 {name} の最後の次元の大きさを{expected} にしてください "
                   f"(今は {shape[-1]})。")
    found = [{"level": "error", "id": f"outputs.{name}", "message": message}]

    return found


def shape_text(dims: list[Optional[int]]) -> str:
    """
    データセットの入力の形を, 画面の文にする関数

    Parameters
    ----------
    dims: list[Optional[int]]
        形 (決まらない次元は None)

    Returns
    ----------
    text: str
        決まらない次元を, 先頭なら「バッチ」, 他は「不定」と書いた形
    """
    # 画面の上部のバーの通知と同じ書き方
    words = [
        str(dim) if dim is not None else "バッチ" if at == 0 else "不定"
        for at, dim in enumerate(dims)
    ]
    text = f"[{', '.join(words)}]"

    return text


def input_findings(
    info: DatasetInputs, spec: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    定義の入力の形を, データセットの入力の形と比べる関数

    先頭の次元 (バッチ) と, データセットで決まらない次元は比べない

    Parameters
    ----------
    info: DatasetInputs
        データセットから読んだ入力 (read_dataset_inputs)
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は inputs.<名前>)
    notes: list[str]
        形を書いていないので確かめなかった入力の通知
    """
    # データセットの入力ごとの比べと, データセットに無い定義の入力. 形を
    # 書いていない入力は通知だけ (ML-ModelControl では形を省けるため)
    listed = spec.get("inputs")
    inputs = listed if isinstance(listed, dict) else {}
    found = []
    notes = []
    for item in info.inputs:
        dims: list[Optional[int]] = (
            [*item.dataset_shape]
            if len(item.dataset_shape) == len(item.shape)
            else [*item.shape]
        )
        if item.name not in inputs:
            found.append({
                "level": "error", "id": f"inputs.{item.name}",
                "message": (f"データセットの入力 {item.name} "
                            f"{shape_text(dims)} が定義にありません。")
            })
            continue
        entry = inputs[item.name]
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if not isinstance(shape, list):
            notes.append(f"入力 {item.name} は形を書いていないので、形は"
                         "確認していません。")
            continue
        same = len(shape) == len(dims) and all(
            at == 0 or dim is None or dim == shape[at]
            for at, dim in enumerate(dims)
        )
        if not same:
            found.append({
                "level": "error", "id": f"inputs.{item.name}",
                "message": (f"入力 {item.name} の形をデータセットの形 "
                            f"{shape_text(dims)} にしてください (今は "
                            f"{shape_text(shape)})。")
            })
    names = {item.name for item in info.inputs}
    found += [
        {"level": "error", "id": f"inputs.{name}",
         "message": f"入力 {name} はデータセットにありません。"}
        for name in inputs if name not in names
    ]

    return found, notes


# 推定の結果に効く外部のライブラリ (ML-ModelControl の任意の依存で, 部品を
# 持つもの). 入っているかどうかと版を推定の土台に入れる
UNIT_LIBRARIES = (
    "torch", "torchvision", "timm", "torchaudio", "torch-geometric",
    "transformers", "diffusers", "einops", "kornia", "monai",
    "segmentation-models-pytorch",
)


@functools.cache
def library_basis() -> str:
    """
    推定の土台のうち, 起動し直すまで変わらない部分の sha256 を求める関数

    ML-ModelControl のソースと, 部品のライブラリの版から求める.
    読み込んだコードは起動し直すまで変わらないので, 1 度だけ求める

    Returns
    ----------
    digest: str
        16 進の sha256
    """
    # ML-ModelControl のソースは場所の順に中身を足す
    import ml_modelcontrol

    digest = hashlib.sha256()
    package = Path(str(ml_modelcontrol.__file__)).parent
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())

    # 部品のライブラリの版 (入っていなければ None)
    from importlib import metadata

    versions: dict[str, Optional[str]] = {}
    for name in UNIT_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    digest.update(json.dumps(versions, sort_keys=True).encode())

    return digest.hexdigest()


def spec_units(value: Any) -> set[str]:
    """
    定義の中で使う部品の名前を, 入れ子 (部分モデルなど) も含めて集める
    関数

    Parameters
    ----------
    value: Any
        定義か, その一部

    Returns
    ----------
    units: set[str]
        unit に書いた名前
    """
    units: set[str] = set()
    if isinstance(value, dict):
        unit = value.get("unit")
        if isinstance(unit, str):
            units.add(unit)
        for item in value.values():
            units |= spec_units(item)
    elif isinstance(value, list):
        for item in value:
            units |= spec_units(item)

    return units


def inference_basis(spec: dict[str, Any]) -> str:
    """
    定義のほかに形の推定の結果を左右するもの (推定の土台) の sha256 を
    求める関数

    ML-ModelControl のソース, 部品のライブラリの版, 定義が使う自作の部品を
    登録したモジュールのファイルから求める. 目印に残した推定の結果は,
    これが今と同じときだけ使う (どれかが変われば推定し直すため)

    Parameters
    ----------
    spec: dict[str, Any]
        定義

    Returns
    ----------
    basis: str
        16 進の sha256
    """
    # 定義が使う部品を登録した自作のモジュール (読めないファイルは None)
    from ml_modelcontrol.custom import LOADED_MODULES

    used = spec_units(spec)
    modules: dict[str, Optional[str]] = {}
    for module_name, names in sorted(LOADED_MODULES.items()):
        if not used.intersection(names):
            continue
        module = sys.modules.get(module_name)
        place = getattr(module, "__file__", None)
        try:
            modules[module_name] = (
                None if place is None
                else hashlib.sha256(Path(place).read_bytes()).hexdigest()
            )
        except OSError:
            modules[module_name] = None
    text = json.dumps(
        {"library": library_basis(), "modules": modules}, sort_keys=True
    )
    basis = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return basis


def output_shape(spec: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    出力が 1 つの定義で, 出力の形を推定した結果を求める関数

    保存のときに目印に残し, 進みは推定せずにそれを使う (部品の一覧を
    読み込む推定は重いため). 結果は定義と推定の土台 (inference_basis) で
    決まるので, 土台も一緒に残す

    Parameters
    ----------
    spec: dict[str, Any]
        定義

    Returns
    ----------
    shape: Optional[dict[str, Any]]
        name (出力の名前), value (推定した出力の kind と shape. 推定でき
        なければ None), error (出力かノードの計算がエラーになるか), reason
        (推定できなかった理由の文. 推定できれば None), basis (推定の土台).
        出力が 1 つでない定義は None
    """
    # 出力が 1 つの定義だけ (比べるのも 1 つの定義だけのため)
    listed = spec.get("outputs")
    outputs = listed if isinstance(listed, dict) else {}
    if len(outputs) != 1:
        return None
    name = next(iter(outputs))

    # 推定できない出力は, 計算のエラーかと理由だけを残す
    result = inferred_shapes(spec)
    value = result["outputs"].get(name)
    shape: dict[str, Any]
    if value is None or (isinstance(value, dict) and "error" in value):
        shape = {
            "name": str(name), "value": None,
            "error": computed_error(result, outputs[name], name),
            "reason": unsized_reason(result, outputs[name], name),
            "basis": inference_basis(spec),
        }
        return shape
    shape = {
        "name": str(name),
        "value": {
            "kind": value.get("kind") if isinstance(value, dict) else None,
            "shape": value.get("shape") if isinstance(value, dict) else None,
        },
        "error": False, "reason": None, "basis": inference_basis(spec),
    }

    return shape


def dataset_output_findings(
    info: DatasetInputs, spec: dict[str, Any],
    estimate: Optional[dict[str, Any]] = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    定義の出力の形を, データセットの出す値の数と比べる関数

    分類, 回帰, 時系列の予測で, 出力が 1 つの定義だけを比べる. 学習
    スクリプトのテンプレートは出力を (件数, 数) の形で読むので, 2 次元で最後の次元の
    大きさが数と合うことを求める. 回帰と時系列の予測のテンプレートは最後の次元を
    squeeze して読むので, (件数,) の形も合うとみなす

    Parameters
    ----------
    info: DatasetInputs
        データセットから読んだ入力と出す値の数 (read_dataset_inputs)
    spec: dict[str, Any]
        保存する定義
    estimate: Optional[dict[str, Any]] = None
        保存のときに出力の形を推定して目印に残した結果 (output_shape).
        無いか, 出力の名前か推定の土台が今と違えば推定する

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は outputs.<名前>)
    notes: list[str]
        形を推定できず確かめなかった出力の通知
    """
    # 正解がファイルの組 (領域など) と, 数の決まらないデータセットは確認
    # 無し
    listed = spec.get("outputs")
    outputs = listed if isinstance(listed, dict) else {}
    size = info.outputs
    if (info.task not in COLUMN_TASKS or info.target_kind is not None
            or size is None or len(outputs) != 1):
        return [], []
    name = next(iter(outputs))

    # 形の推定で求めた出力の形と数の比べ. 出力かノードの計算がエラーなら,
    # 学習も同じエラーで止まるので合わない所にする
    if estimate is None or estimate["name"] != str(name) or (
        estimate["basis"] != inference_basis(spec)
    ):
        estimate = output_shape(spec)
    if estimate is None:
        return [], []
    value = estimate["value"]
    if value is None:
        why = estimate["reason"]
        if estimate["error"]:
            return [{"level": "error", "id": f"outputs.{name}",
                     "message": f"出力 {name} を求める計算がエラーになり"
                     f"ます: {why}"}], []
        return [], [f"出力 {name} の形を推定できないので、大きさは確認"
                    f"していません: {why}"]
    why_not = shape_reason(value)
    if why_not is not None:
        return [], [f"出力 {name} の大きさは確認していません: {why_not}"]
    shape = value["shape"]
    label = COLUMN_TASKS[str(info.task)]
    expected = f"{label} ({size})" if label else f" {size}"
    single = label == "" and size == 1
    if (len(shape) == 2 and shape[-1] == size) or (single and len(shape) == 1):
        return [], []
    if len(shape) == 2:
        message = (f"出力 {name} の最後の次元を{expected} にしてください "
                   f"(今は {shape[-1]})。")
    elif single:
        message = (f"出力 {name} を (件数, 1) か (件数,) の形にしてください "
                   f"(今は {shape_text(shape)})。")
    else:
        message = (f"出力 {name} を (件数, {expected.strip()}) の形に"
                   "してください "
                   f"(今は {shape_text(shape)})。")
    found = [{"level": "error", "id": f"outputs.{name}", "message": message}]

    return found, []


def is_column(problem: Any) -> bool:
    """
    問題の設定の骨組みが, 入力の形をデータセットで決める列の予測かを返す
    関数

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)

    Returns
    ----------
    column: bool
        ML-Quest の skeleton_type が column なら True (骨組みの型を返さない
        古い ML-Quest と, 型を決められない問題は False)

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501
    """
    # 骨組みの型を返さない ML-Quest では確認無し
    quest = load_library("ml_quest", "load_problem")
    skeleton_type = getattr(quest, "skeleton_type", None)
    if skeleton_type is None:
        return False
    try:
        column = bool(skeleton_type(problem) == "column")
    except READ_ERRORS as error:
        LOGGER.warning("骨組みの型を決められません", exc_info=error)
        column = False

    return column


def column_findings(
    problem: Any, problem_path: str, dataset: Optional[str],
    spec: dict[str, Any], shape: Optional[dict[str, Any]] = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    入力の形をデータセットで決める骨組み (列の予測) で, 定義の入力と出力の
    形が記録のデータセットと合うかを確かめる関数

    この骨組みは約束を持たず, データセットの入力をそのままモデルに渡す.
    このため, 形が違えば学習は必ず失敗する

    Parameters
    ----------
    problem: Any
        問題の設定 (read_problem)
    problem_path: str
        問題の設定のファイル
    dataset: Optional[str]
        記録のデータセットの場所 (無ければ None)
    spec: dict[str, Any]
        保存する定義
    shape: Optional[dict[str, Any]] = None
        保存のときに出力の形を推定して目印に残した結果 (output_shape.
        無ければ推定する)

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は直す場所)
    notes: list[str]
        確認の通知 (データセットを読めない理由など)

    Raises
    ----------
    HTTPException
        ML-Quest が無い場合は 501
    """
    # 列の予測の骨組みだけ (他の骨組みは約束で確かめるか, 定義が要らない)
    if not is_column(problem):
        return [], []
    if dataset is None:
        return [], ["問題の設定にデータセットの場所が記録されていないため、"
                    "入力と出力の形は確認していません。"]

    # データセットを読めなくても保存は継続 (確認を助けるもののため)
    try:
        info = read_dataset_inputs(DatasetBody(
            path=dataset, problem=problem_path
        ))
    except Exception as error:
        return [], [f"記録されているデータセット {dataset} を読めないため、"
                    f"入力と出力の形は確認していません: "
                    f"{dataset_reason(error)}"]
    found, unshaped = input_findings(info, spec)
    sized, notes = dataset_output_findings(info, spec, shape)

    # 出力の無い定義は, 学習のスクリプトが読む予測が無く必ず止まる
    listed = spec.get("outputs")
    if not listed:
        sized = [*sized, {
            "level": "error", "id": "outputs",
            "message": "定義に出力がありません。部品を置いて出力につないで"
            "ください (学習のスクリプトはモデルの出力を予測として読みます)。"
        }]

    return [*found, *sized], [*unshaped, *notes]


# コミットのハッシュ (ML-EDA が前処理のリビジョンを固定する形と同じ 40 桁)
COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def local_model(model: str) -> bool:
    """
    学習済みのモデルの名前が, 手元のディレクトリを指すかを返す関数

    Parameters
    ----------
    model: str
        モデルの名前 (Hugging Face の名前か手元のディレクトリ)

    Returns
    ----------
    local: bool
        今あるディレクトリか, 絶対パス, ./ や ../ や ~ で始まるパスなら真
    """
    # パスの形と, 今あるディレクトリ (推論の段階の見分け方と同じ. Hugging
    # Face の名前 org/name は, 同じ名前のディレクトリが無ければ当たらない)
    local = (
        model.startswith(("./", "../", "~")) or Path(model).is_absolute()
        or os.path.isdir(model)
    )

    return local


def same_model(first: str, second: str) -> bool:
    """
    2 つの学習済みのモデルの名前が同じモデルを指すかを返す関数

    Parameters
    ----------
    first: str
        1 つ目の名前
    second: str
        2 つ目の名前

    Returns
    ----------
    same: bool
        同じ名前か, 手元のディレクトリで同じ場所を指すなら真
    """
    # 手元のディレクトリは ~ を展開して比べる (書き方の違いで止めないため)
    same = first == second
    if not same and local_model(first) and local_model(second):
        same = Path(first).expanduser() == Path(second).expanduser()

    return same


def pretrained_params(unit: Any) -> Optional[Any]:
    """
    部品が学習済みの重みを名前とリビジョンで読むなら, revision の既定を返す
    関数

    Parameters
    ----------
    unit: Any
        定義のノードの部品の名前

    Returns
    ----------
    fallback: Optional[Any]
        revision の引数の既定 (model_name と revision の引数を持たない部品
        と, 登録されていない部品は None)
    """
    fallback = None
    params = param_defaults(unit)
    if "model_name" in params and "revision" in params:
        fallback = params["revision"] or "main"

    return fallback


def param_defaults(unit: Any) -> dict[str, Any]:
    """
    部品の引数の名前と既定の値を返す関数

    Parameters
    ----------
    unit: Any
        定義のノードの部品の名前

    Returns
    ----------
    defaults: dict[str, Any]
        引数の名前から既定の値への表 (登録されていない部品は, 定義の確認で
        別にエラーになるので空)
    """
    defaults: dict[str, Any] = {}
    if not isinstance(unit, str):
        return defaults
    try:
        params = get_unit(unit).params
    except KeyError:
        return defaults
    defaults = {param.name: param.default for param in params}

    return defaults


class DatasetOutline(NamedTuple):
    # 記録のデータセットの説明から読む, 保存の前の比べに使う値 (ML-EDA の
    # model_inputs と, 音声の周波数だけはレシピ)
    sources: dict[str, PretrainedRef]
    target: Optional[PretrainedRef] = None
    target_kind: Optional[str] = None
    outputs: Optional[int] = None
    target_shape: Optional[tuple[int, ...]] = None
    input_shape: Optional[tuple[int, ...]] = None
    rates: Mapping[str, Optional[int]] = MappingProxyType({})
    applied: Mapping[str, str] = MappingProxyType({})


# データセットの説明を読めなかったときの空の値 (何とも比べない)
NO_OUTLINE = DatasetOutline(sources={})


def dataset_outline(dataset: Optional[str]) -> DatasetOutline:
    """
    記録のデータセットの説明から, 学習済みのモデルの前処理と, 正解の種類と
    出す値の数を読む関数

    Parameters
    ----------
    dataset: Optional[str]
        記録のデータセットの場所 (無ければ None)

    Returns
    ----------
    outline: DatasetOutline
        sources (入力の名前から前処理 (tokenizer, feature_extractor,
        image_processor のどれか)),
        target (正解の文を番号にした tokenizer), target_kind (正解の種類),
        outputs (出す値の数. 正解が文なら語彙の数, 時間の区間ならクラスの
        数, 数値の配列ならチャンネルの数), target_shape (正解が数値の配列
        なら 1 件の形), input_shape (入力が 1 つなら 1 件の形), rates
        (特徴を取り出していない入力の名前から, 書き出すときにそろえた
        音声の周波数), applied (入力の名前から, 部品の中でも行うことのある
        前処理の項目 (feature_extractor か image_processor)). 読めない場合
        と, ファイル 1 つのデータセット (ランキングとクラスタリング) は
        NO_OUTLINE
    """
    # 説明だけを読む ML-EDA の入力の求め方 (幅を求めるほどの手間は不要.
    # 読めなければ前処理があるかも分からないので比べない)
    if dataset is None:
        return NO_OUTLINE
    try:
        path = absolute_path(dataset)
        if not path.is_dir():
            return NO_OUTLINE
        eda = load_library("ml_eda", "model_inputs")
        info = eda.model_inputs(path)
    except (HTTPException, ImportError, *READ_ERRORS):
        return NO_OUTLINE
    if not isinstance(info, dict):
        return NO_OUTLINE
    sources: dict[str, PretrainedRef] = {}
    applied: dict[str, str] = {}
    inputs = info.get("inputs")
    for item in inputs if isinstance(inputs, list) else []:
        if not isinstance(item, dict) or not isinstance(
            item.get("name"), str
        ):
            continue
        source = (
            pretrained_ref(item.get("tokenizer"))
            or pretrained_ref(item.get("feature_extractor"))
            or pretrained_ref(item.get("image_processor"))
        )
        if source is not None:
            sources[item["name"]] = source
        for step in REPLACED_STEPS:
            if item.get(step):
                applied[item["name"]] = step
    outline = DatasetOutline(
        sources=sources, target=pretrained_ref(info.get("target_tokenizer")),
        target_kind=optional_text(info, "target_kind"),
        outputs=positive_int(info.get("outputs")),
        target_shape=positive_ints(info.get("target_shape")),
        input_shape=only_input_shape(inputs),
        rates=wave_rates(inputs, sources, dataset_recipe(dataset)),
        applied=applied
    )

    return outline


def wave_rates(
    inputs: Any, sources: Mapping[str, PretrainedRef],
    recipe: Optional[dict[str, Any]]
) -> dict[str, Optional[int]]:
    """
    特徴を取り出していない入力の, 書き出した音声の周波数を返す関数

    入力が音声かは見分けない (周波数を受け取る部品が読む入力だけを比べる)

    Parameters
    ----------
    inputs: Any
        ML-EDA の model_inputs の inputs
    sources: Mapping[str, PretrainedRef]
        入力の名前から, かけた学習済みのモデルの前処理
    recipe: Optional[dict[str, Any]]
        当てはめたレシピ (dataset_recipe)

    Returns
    ----------
    rates: dict[str, Optional[int]]
        入力の名前から, レシピのリサンプリングの手順の周波数 (手順が無くて
        分からなければ None. 入力が 1 つでないか, 特徴を取り出した入力なら
        空の表)
    """
    rates: dict[str, Optional[int]] = {}
    if not isinstance(inputs, list) or len(inputs) != 1:
        return rates
    name = inputs[0].get("name") if isinstance(inputs[0], dict) else None
    if not isinstance(name, str) or name in sources:
        return rates

    # 2 つ以上あれば, 最後にそろえた周波数で書き出してある
    steps = (recipe or {}).get("item_steps")
    found = [
        positive_int(step.get("rate"))
        for step in (steps if isinstance(steps, list) else [])
        if isinstance(step, dict) and step.get("op") == RESAMPLE_STEP
    ]
    rates[name] = found[-1] if found else None

    return rates


def only_input_shape(inputs: Any) -> Optional[tuple[int, ...]]:
    """
    入力が 1 つのデータセットの, 1 件の入力の形を返す関数

    Parameters
    ----------
    inputs: Any
        ML-EDA の model_inputs の inputs

    Returns
    ----------
    shape: Optional[tuple[int, ...]]
        件数の次元を除いた形 (入力が 1 つでないか, 決まらない次元があれば
        None)
    """
    # 入力が 2 つ以上なら, 定義のどの入力の形かを決められない
    shape = None
    if isinstance(inputs, list) and len(inputs) == 1 and isinstance(
        inputs[0], dict
    ):
        dims = inputs[0].get("shape")
        if isinstance(dims, (list, tuple)):
            shape = positive_ints(dims[1:])

    return shape


class SourceWords(NamedTuple):
    # 比べる前処理を, 画面の文で呼ぶ言葉 (入力の前処理と正解の文の
    # tokenizer で文を分けるため. 英字の前後の空白を含めて持つ)
    subject: str
    step: str
    lead: str
    written: str


def input_words(name: str) -> SourceWords:
    """
    入力にかけた前処理を呼ぶ言葉を作る関数

    Parameters
    ----------
    name: str
        データセットの入力の名前

    Returns
    ----------
    words: SourceWords
        subject (「入力 X の前処理」), step と lead (文の中と読点の後の
        「前処理」), written (名前を埋める「入力 X は {model} の前処理で
        書き出してあります」)
    """
    words = SourceWords(
        subject=f"入力 {name} の前処理", step="前処理", lead="前処理",
        written=f"入力 {name} は {{model}} の前処理で書き出してあります"
    )

    return words


# 正解の文を番号にした tokenizer を呼ぶ言葉
TARGET_WORDS = SourceWords(
    subject="正解の文の tokenizer ", step=" tokenizer ", lead="tokenizer ",
    written="正解の文は {model} の tokenizer で番号にしてあります"
)


def compare_pretrained(
    name: str, params: dict[str, Any], fallback: Any,
    source: PretrainedRef, words: SourceWords
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    学習済みの重みのノード 1 つの名前とリビジョンを, データセットの前処理
    1 つと比べる関数

    Parameters
    ----------
    name: str
        ノードの名前
    params: dict[str, Any]
        ノードの引数
    fallback: Any
        部品の revision の既定
    source: PretrainedRef
        データセットの前処理 (入力の前処理か正解の文の tokenizer)
    words: SourceWords
        前処理を呼ぶ言葉

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (名前が違うか, どちらもハッシュのリビジョンが違う)
    warnings: list[str]
        リビジョンのどちらかがハッシュでないので確かめられなかった警告
    """
    model = params.get("model_name")
    if not isinstance(model, str) or not same_model(model, source.model):
        written = words.written.format(model=source.model)
        found = [{
            "level": "error", "id": f"nodes.{name}.model_name",
            "message": f"{written}が、model_name は "
            f"{model if isinstance(model, str) else '空'} です。"
            f"model_name を {source.model} にしてください。"
        }]
        return found, []
    revision = params.get("revision", fallback)
    revision = revision if isinstance(revision, str) else None
    pinned = source.revision
    node_hash = revision is not None and bool(COMMIT_HASH.fullmatch(revision))
    data_hash = pinned is not None and bool(COMMIT_HASH.fullmatch(pinned))
    if local_model(source.model):
        return [], [
            f"{name} は手元のフォルダ {source.model} から読むので、"
            "データセットの前処理と同じリビジョンかを確かめていません。"
            "データセットを書き出した後にフォルダの中身を替えていないかを"
            "確かめてください。"
        ]
    if node_hash and data_hash:
        if revision == pinned:
            return [], []
        written = words.written.format(
            model=f"{source.model} のリビジョン {pinned}"
        )
        return [{
            "level": "error", "id": f"nodes.{name}.revision",
            "message": f"{written}が、revision は {revision} です。"
            f"revision を {pinned} にしてください。"
        }], []
    if data_hash:
        return [], [
            f"{name} の revision は {revision or '空'} で、{words.subject}"
            f"はリビジョン {pinned} です。{name} の revision がコミットの"
            f"ハッシュでないので、重みが{words.step}と同じリビジョンかを"
            "確かめていません。配布元でモデルが更新されると中身が変わります。"
            f"「入力と出力を作る」を押すと、revision を{words.step}と同じ"
            "リビジョンにそろえます。"
        ]
    state = (
        f"リビジョンが {pinned} な" if pinned else "リビジョンの記録が無い"
    )
    return [], [
        f"{words.subject}は{state}ので、{name} の重みと同じリビジョンかを"
        "確かめていません。配布元でモデルが更新されると中身が変わります。"
        f"データの分析の段階で、{words.lead}の revision をコミットのハッシュ"
        "にして、データセットを作り直してください。"
    ]


def pretrained_node(
    nodes: dict[str, Any], name: str
) -> Optional[tuple[dict[str, Any], Any]]:
    """
    ノードが学習済みの重みを名前とリビジョンで読むなら, 引数と revision の
    既定を返す関数

    Parameters
    ----------
    nodes: dict[str, Any]
        定義のノード
    name: str
        ノードの名前

    Returns
    ----------
    found: Optional[tuple[dict[str, Any], Any]]
        引数と revision の既定 (無いノード, model_name と revision の引数を
        持たない部品と, 重みを読まないノード (pretrained が偽) は None)
    """
    node = nodes.get(name)
    if not isinstance(node, dict):
        return None
    fallback = pretrained_params(node.get("unit"))
    params = node.get("params")
    params = params if isinstance(params, dict) else {}
    # 重みを読まないノード (pretrained が偽) は前処理と合わなくてよい
    if fallback is None or params.get("pretrained") is False:
        return None

    return params, fallback


def node_refs(node: Any) -> list[str]:
    """
    ノードの入力につないだものの名前を, 書いた順に返す関数

    Parameters
    ----------
    node: Any
        定義のノード

    Returns
    ----------
    refs: list[str]
        つないだノードか定義の入力の名前 (出力のポートの名前は除く)
    """
    inputs = node.get("inputs") if isinstance(node, dict) else None
    values = [inputs] if isinstance(inputs, str) else (
        list(inputs.values()) if isinstance(inputs, dict) else []
    )
    refs = [
        parse_ref(item)[0] for value in values
        for item in (value if isinstance(value, list) else [value])
        if isinstance(item, str)
    ]

    return refs


def spec_graphs(
    spec: dict[str, Any]
) -> dict[Optional[str], dict[str, Any]]:
    """
    定義の本体と部分モデルを, 名前から引ける表にする関数

    Parameters
    ----------
    spec: dict[str, Any]
        定義

    Returns
    ----------
    graphs: dict[Optional[str], dict[str, Any]]
        部分モデルの名前 (本体は None) から, nodes が辞書の定義への表
    """
    subgraphs = spec.get("subgraphs")
    listed = {None: spec, **(subgraphs if isinstance(subgraphs, dict) else {})}
    graphs = {
        name: graph for name, graph in listed.items()
        if isinstance(graph, dict) and isinstance(graph.get("nodes"), dict)
    }

    return graphs


def outer_refs(
    graphs: Mapping[Optional[str], dict[str, Any]], name: str, port: str
) -> list[tuple[Optional[str], str]]:
    """
    部分モデルの入力 1 つに, 部分モデルを使うノードがつないだものを返す関数

    Parameters
    ----------
    graphs: Mapping[Optional[str], dict[str, Any]]
        本体と部分モデル (spec_graphs)
    name: str
        部分モデルの名前
    port: str
        部分モデルの入力の名前

    Returns
    ----------
    refs: list[tuple[Optional[str], str]]
        使うノードのある所 (本体は None) と, つないだものの名前
    """
    # 入力の名前を書かない省略形は, 入力が 1 つの部分モデルだけで使える
    refs: list[tuple[Optional[str], str]] = []
    ports = graphs[name].get("inputs")
    alone = isinstance(ports, dict) and list(ports) == [port]
    for place, graph in graphs.items():
        for node in graph["nodes"].values():
            if not isinstance(node, dict) or (
                node.get("unit") != f"{SUBGRAPH_PREFIX}{name}"
            ):
                continue
            wired = node.get("inputs")
            if isinstance(wired, dict):
                wired = {port: wired.get(port)}
            elif not alone:
                continue
            refs += [(place, ref) for ref in node_refs({"inputs": wired})]

    return refs


def carried_inputs(
    graphs: Mapping[Optional[str], dict[str, Any]], place: Optional[str],
    name: str
) -> list[str]:
    """
    ノードが値をそのまま読む, 本体の入力の名前を返す関数

    直接つながる入力と, 入力の値を変えない部品 (CARRYING_UNITS) だけを通って
    つながる入力. 文の番号とマスクを 1 つに重ねて渡すモデルでも, かけた前処理
    が分かる. ノードを書いた順に頼らず, つないだ先からさかのぼる. 部分モデル
    の入力からは, 部分モデルを使うノードにつないだものへさかのぼる

    Parameters
    ----------
    graphs: Mapping[Optional[str], dict[str, Any]]
        本体と部分モデル (spec_graphs)
    place: Optional[str]
        ノードのある部分モデルの名前 (本体は None)
    name: str
        ノードの名前

    Returns
    ----------
    found: list[str]
        本体の入力の名前 (つないだ順. ノードに無い名前はどれも入力とみなす)
    """
    # 輪になったつながりでも止まるように, 見た名前は 2 度たどらない
    found: list[str] = []
    seen: set[tuple[Optional[str], str]] = set()
    waiting = [
        (place, ref) for ref in node_refs(graphs[place]["nodes"][name])[::-1]
    ]
    while waiting:
        here, ref = waiting.pop()
        if (here, ref) in seen:
            continue
        seen.add((here, ref))
        node = graphs[here]["nodes"].get(ref)
        if node is None and here is None:
            found.append(ref)
        elif node is None:
            waiting += outer_refs(graphs, str(here), ref)[::-1]
        elif isinstance(node, dict) and node.get("unit") in CARRYING_UNITS:
            waiting += [(here, item) for item in node_refs(node)[::-1]]

    return found


class NodePlace(NamedTuple):
    # 所見の id の頭と, 文の中でノードを呼ぶ言葉
    path: str
    label: str


def node_place(place: Optional[str], name: str) -> NodePlace:
    """
    ノードの場所の, id の頭と画面の文での呼び方を作る関数

    Parameters
    ----------
    place: Optional[str]
        ノードのある部分モデルの名前 (本体は None)
    name: str
        ノードの名前

    Returns
    ----------
    found: NodePlace
        path (nodes.<名前> か subgraphs.<部分モデル>.nodes.<名前>) と label
        (名前か, 「部分モデル <部分モデル> の <名前>」)
    """
    if place is None:
        found = NodePlace(f"nodes.{name}", name)
    else:
        found = NodePlace(
            f"subgraphs.{place}.nodes.{name}", f"部分モデル {place} の {name}"
        )

    return found


def rate_findings(
    where: NodePlace, node: dict[str, Any], wired: list[str],
    rates: Mapping[str, Optional[int]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    音声の周波数を引数 sampling_rate で受け取る部品 1 つを, 書き出した波形の
    周波数と比べる関数

    部品は渡された波形の周波数を知れないので, 違っても止まらずに予測だけが
    悪くなるため. 言うことは ML-Quest の rate_problem とそろえる

    Parameters
    ----------
    where: NodePlace
        ノードの場所
    node: dict[str, Any]
        ノード
    wired: list[str]
        ノードが値をそのまま読む入力 (carried_inputs)
    rates: Mapping[str, Optional[int]]
        波形のままの入力の名前から, 書き出した周波数 (DatasetOutline)

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message)
    warnings: list[str]
        書き出した周波数が分からないので, 比べられなかった警告
    """
    found: list[dict[str, Any]] = []
    warnings: list[str] = []
    defaults = param_defaults(node.get("unit"))
    params = node.get("params")
    params = params if isinstance(params, dict) else {}
    wanted = params.get("sampling_rate", defaults.get("sampling_rate"))
    # 重みを読まないノード (pretrained が偽) は前処理と合わなくてよい
    if "sampling_rate" not in defaults or positive_int(wanted) is None or (
        params.get("pretrained") is False
    ):
        return found, warnings

    # 書き出し直すときの, リサンプリングの手順の直し方
    label = where.label
    again = f"「リサンプリング」の「標本化の周波数」を {wanted} にして"
    for source in wired:
        rate = rates.get(source, wanted)
        if rate is None:
            warnings.append(
                f"{label} は {wanted} Hz の音声を受け取りますが "
                "(sampling_rate)、データセットのレシピに周波数をそろえる手順"
                "「リサンプリング」が無いので、合っているかを確かめられま"
                "せん。違う周波数の音声は、高さと速さの違う音として読みます。"
                f"データの分析の段階で、{again}書き出し直すことを勧めます。"
            )
        elif rate != wanted:
            found.append({
                "level": "error", "id": f"{where.path}.sampling_rate",
                "message": f"入力 {source} は {rate} Hz の音声で書き出して"
                f"ありますが、{label} は {wanted} Hz の音声を受け取ります "
                "(sampling_rate)。違う周波数の音声は、高さと速さの違う音と"
                f"して読みます。データの分析の段階で、{again}、データセット"
                f"を書き出し直してください。モデルが {rate} Hz の音声で学習"
                f"したものなら、{label} の sampling_rate を {rate} にして"
                "ください。"
            })

    return found, warnings


def inner_findings(
    where: NodePlace, node: dict[str, Any], wired: list[str],
    outline: DatasetOutline
) -> list[dict[str, Any]]:
    """
    学習済みのモデルの前処理を中で行う部品 1 つに, 同じ前処理をかけて書き出した
    入力をつないだ所を返す関数

    前処理が 2 度かかり, 部品が値の範囲の確認で学習を止めるか, 止まらなければ
    違う特徴を返すため. 重みを読まないノード (pretrained が偽) でも同じ.
    言葉は ML-Quest の recipe_fault とそろえる

    Parameters
    ----------
    where: NodePlace
        ノードの場所
    node: dict[str, Any]
        ノード
    wired: list[str]
        ノードが値をそのまま読む入力 (carried_inputs)
    outline: DatasetOutline
        記録のデータセットの説明 (dataset_outline)

    Returns
    ----------
    found: list[dict[str, Any]]
        前処理が 2 度かかる所 (level, id, message)
    """
    unit = node.get("unit")
    step = INNER_STEPS.get(unit) if isinstance(unit, str) else None
    if step is None:
        return []
    names = library_names("ml_eda", "STEP_NAMES")
    done, instead = (names.get(op, op) for op in REPLACED_STEPS[step])
    found = [
        {
            "level": "error", "id": f"{where.path}.inputs",
            "message": f"入力 {source} は「{done}」をかけて書き出してあり"
            f"ますが、{where.label} ({unit}) は同じ前処理を中で行います。"
            "前処理が 2 度かかります。学習が途中で止まるか、違う特徴を読むことがあり"
            f"ます。データの分析の段階で、「{done}」を「{instead}」に替え、"
            "データセットを書き出し直してください。"
        }
        for source in wired if outline.applied.get(source) == step
    ]

    return found


# 部品の組の約束で, 無くてもよい件ごとの有効な出力の長さの出力の名前
LENGTHS_OUTPUT = "lengths"


def first_output(outputs: dict[str, Any]) -> Optional[str]:
    """
    定義の出力のうち, 学習のスクリプトが予測として読む最初の出力の名前を
    返す関数

    Parameters
    ----------
    outputs: dict[str, Any]
        定義の出力 (名前から出どころ)

    Returns
    ----------
    name: Optional[str]
        lengths でない最初の出力の名前 (無ければ None)
    """
    name = next((key for key in outputs if key != LENGTHS_OUTPUT), None)

    return name


def text_node(spec: dict[str, Any]) -> Optional[str]:
    """
    定義の最初の出力を出すノード (文を出すノード) の名前を返す関数

    正解の文の tokenizer と比べるノード. 学習のスクリプト (ML-Quest の
    文の出力の部品) と同じく, lengths (件ごとの有効な出力の長さ) でない
    最初の出力に直接つながるノードにする

    Parameters
    ----------
    spec: dict[str, Any]
        定義

    Returns
    ----------
    name: Optional[str]
        ノードの名前 (出力が無いか, 出力が入力を直接指せば None)
    """
    outputs = spec.get("outputs")
    nodes = spec.get("nodes")
    if not isinstance(outputs, dict) or not outputs or not isinstance(
        nodes, dict
    ):
        return None
    output = first_output(outputs)
    ref = None if output is None else outputs[output]
    if not isinstance(ref, str):
        return None
    name = parse_ref(ref)[0]

    return name if name in nodes else None


def pretrained_findings(
    outline: DatasetOutline, spec: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    学習済みの重みのノードの名前とリビジョンと, 部品が受け取る音声の周波数と,
    部品が中で行う前処理を, データセットの前処理と比べる関数

    入力にかけた前処理 (tokenizer, feature_extractor, image_processor) と
    波形の周波数は, 入力の値をそのまま読むノード (carried_inputs) と, 正解の
    文を番号にした tokenizer は定義の最初の出力を出すノード (文を出すノード)
    と比べる. 学習済みのモデルの前処理と重みが別のモデルか別のリビジョンだと,
    エラーにならずに予測だけが悪くなるため. 周波数と, 前処理が 2 度かかる所
    は, 部分モデルの中のノードも比べる

    Parameters
    ----------
    outline: DatasetOutline
        記録のデータセットの説明 (dataset_outline)
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (名前か音声の周波数が違うか, どちらもハッシュのリビジョンが
        違うか, 前処理が 2 度かかる. level, id, message)
    warnings: list[str]
        リビジョンのどちらかがハッシュでないか, 書き出した周波数が分からない
        ので, 確かめられなかった警告
    """
    found: list[dict[str, Any]] = []
    warnings: list[str] = []
    graphs = spec_graphs(spec)
    if None not in graphs:
        return found, warnings

    # 波形の周波数と, 部品の中で行う前処理は, 入力を読むノードと比べる
    twice: set[str] = set()
    for place, graph in graphs.items():
        for name, node in graph["nodes"].items():
            if not isinstance(node, dict):
                continue
            where = node_place(place, name)
            wired = carried_inputs(graphs, place, name)
            inner = inner_findings(where, node, wired, outline)
            more, extra = rate_findings(where, node, wired, outline.rates)
            found += [*inner, *more]
            warnings += extra
            if inner and place is None:
                twice.add(name)

    # 入力の前処理は, 入力の値をそのまま読むノードと比べる (つながる入力の
    # うち最初のものだけ). 前処理が 2 度かかるノードは, 名前をそろえても直ら
    # ないので比べない
    nodes = graphs[None]["nodes"]
    compared: dict[str, list[tuple[str, PretrainedRef]]] = {}
    for name in nodes:
        read = pretrained_node(nodes, name)
        if read is None or name in twice:
            continue
        wired = [
            ref for ref in carried_inputs(graphs, None, name)
            if ref in outline.sources
        ]
        for source_name in wired[:1]:
            source = outline.sources[source_name]
            more, extra = compare_pretrained(
                name, *read, source, input_words(source_name)
            )
            found += more
            warnings += extra
            compared.setdefault(name, []).append((source_name, source))

    # 正解の文の tokenizer は, 文を出すノードと比べる. 入力の前処理と比べ
    # 済みのノードは, 同じ名前とリビジョンなら比べ直さず (同じ文を 2 度
    # 出さないため), 別のモデルか別のハッシュなら 1 件の案内にする (どちら
    # に合わせても片方と食い違うため)
    name = text_node(spec)
    read = None if name is None else pretrained_node(nodes, name)
    target = outline.target
    if name is None or read is None or target is None:
        return found, warnings
    clash = next(
        ((source_name, source)
         for source_name, source in compared.get(name, [])
         if not same_model(source.model, target.model)
         or (source.revision != target.revision
             and all(isinstance(item, str) and COMMIT_HASH.fullmatch(item)
                     for item in (source.revision, target.revision)))),
        None
    )
    if clash is not None:
        source_name, source = clash
        found.append({
            "level": "error", "id": f"nodes.{name}.model_name",
            "message": f"入力 {source_name} の前処理 ({source.model}"
            f"{' ' + source.revision if source.revision else ''}) と正解の"
            f"文の tokenizer ({target.model}"
            f"{' ' + target.revision if target.revision else ''}) が別の"
            "モデルかリビジョンなので、"
            f"{name} をどちらにも合わせられません。データの分析の段階で、"
            "2 つを同じモデルの同じリビジョンにしてデータセットを書き出し"
            "直してください。"
        })
        return found, warnings
    if any(source == target for _, source in compared.get(name, [])):
        return found, warnings
    more, extra = compare_pretrained(name, *read, target, TARGET_WORDS)
    found += more
    warnings += [item for item in extra if item not in warnings]

    return found, warnings


def pretrained_message(found: list[dict[str, Any]]) -> str:
    """
    データセットの前処理と合わない所の, 種類ごとの件数と, 学習するとどうなる
    かの文を作る関数

    Parameters
    ----------
    found: list[dict[str, Any]]
        合わない所 (pretrained_findings)

    Returns
    ----------
    text: str
        文 (1 件も無ければ空)
    """
    # 前処理が 2 度かかる所だけは, 学習が止まることがあるので分けて書く
    ends = [str(item["id"]).rsplit(".", 1)[-1] for item in found]
    twice = ends.count("inputs")
    rates = ends.count("sampling_rate")
    names = len(ends) - twice - rates
    what = "、または".join([
        *(["学習済みのモデルの名前かリビジョン"] if names else []),
        *(["音声の周波数"] if rates else []),
    ])
    text = ""
    if what:
        text += (
            f"{what}が、データセットの前処理と違う所が {names + rates} 件"
            "あります。このまま学習すると、エラーにはならずに予測だけが悪く"
            "なります。"
        )
    if twice:
        text += (
            f"学習済みのモデルの前処理が 2 度かかる所が {twice} 件あります。"
            "このまま学習すると、途中で止まるか、違う特徴を読むことがあります。"
        )

    return text


# 1 件あたりの出力の形 (ML-Quest の ITEM_SHAPES) から, 件数の次元を含めた
# 出力の次元の数と, 画面で呼ぶ名前
ITEM_RANKS: Mapping[str, tuple[int, ...]] = MappingProxyType({
    "vector": (2,), "sequence": (3,), "grid": (4, 5), "set": (3,),
})
ITEM_NAMES: Mapping[str, str] = MappingProxyType({
    "vector": "ベクトル", "sequence": "並び", "grid": "格子", "set": "集まり",
})

# 出力の 1 つの次元の大きさを比べる正解の種類 (ML-EDA の model_inputs の
# target_kind) と, 比べる次元の位置と大きさの呼び方. どれもデータセットの
# outputs と比べる. 文は最後の次元を正解の文を番号にした tokenizer の語彙
# の数と, 時間の区間は最後の次元を区間のラベルの数と比べる (ML-Quest の
# 部品は (件数, 並びの長さか刻み, この数) で読む). 音声は 2 番目の次元を
# 正解の音声のチャンネル数と比べる (ML-Quest の雑音の除去の部品は, 入力と
# 同じ (件数, チャンネル, 標本の数) で読む). 数値の配列は 2 番目の次元を
# 正解の配列のチャンネル数と比べる (ML-Quest の部品は正解と同じ (件数,
# チャンネル, 空間...) で読む). チャンネル数の呼び方は, テンプレートの引数の名前
# (ML-ModelControl の ARG_NAMES) から受け取る
WIDTH_AXES: Mapping[str, tuple[int, str]] = MappingProxyType({
    "text": (-1, "語彙の数"), "segments": (-1, "クラスの数"),
    "audio": (1, ARG_NAMES["channels"]),
    "array": (1, ARG_NAMES["channels_out"]),
})


def form_findings(
    outline: DatasetOutline, assembly: Optional[AssemblyParts],
    spec: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    定義の最初の出力の形を, 受け渡しの 1 件あたりの出力の形と, 正解が文,
    時間の区間, 音声のどれかのデータセットの出す値の数と比べる関数

    定義の出力は形を持たないので, ML-ModelControl の形の推定で求める.
    次元の数は 1 件あたりの出力の形 (assembly の shape) で決まる. 正解が文
    か時間の区間なら, 最後の次元は 1 つの位置に出す値の数で, データセット
    の outputs と同じにする. 文は正解の文を番号にした tokenizer の語彙の
    数で, 時間の区間は区間のラベルの数 (ML-Quest の文の出力の部品は
    (件数, 並びの長さ, 語彙の数), 時間の区間の出力の部品は (件数, 刻み,
    クラスの数) で読むため). 正解が音声なら, 出力は入力と同じ形にそろえる
    ので, 2 番目の次元をデータセットの outputs (チャンネル数) と, 最後の
    次元を最初の入力の最後の次元 (標本の数) と同じにする (ML-Quest の
    雑音の除去の部品は, 正解の波形と同じ (件数, チャンネル, 標本の数) で
    読むため). 正解が数値の配列なら, 出力を正解の配列の形 (チャンネルと
    空間の大きさ) にそろえる (ML-Quest の部品が正解と同じ形で読むため).
    数値の配列の出力の形は, 定義に書いた例の大きさではなく, 学習で流れる
    データセットの入力の形で推定する

    Parameters
    ----------
    outline: DatasetOutline
        記録のデータセットの説明 (dataset_outline)
    assembly: Optional[AssemblyParts]
        受け渡しの部品の組 (型 assembly でなければ None)
    spec: dict[str, Any]
        保存する定義

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は outputs.<名前>). データ
        セットの入力の形で計算できないことは, level を warning にして足す
        (保存は止めない)
    notes: list[str]
        形を推定できず確かめなかった通知
    """
    # 比べるものが無ければ形を推定しない (推定は重いため). 1 つの次元の
    # 大きさは, 正解が文, 時間の区間, 音声のどれかのときだけ比べる
    ranks = ITEM_RANKS.get(assembly.shape or "") if assembly else None
    axis, last = WIDTH_AXES.get(outline.target_kind or "", (-1, None))
    width = outline.outputs if last is not None else None
    # 数で始まる呼び方は, 前の「の」との間を空ける
    where = "最後の次元" if axis == -1 else f" {axis + 1} 番目の次元"
    listed = spec.get("outputs")
    outputs = listed if isinstance(listed, dict) else {}
    name = first_output(outputs)
    if name is None:
        return [], []
    unknown = (
        [f"データセットから{last}を読めないため、出力 {name} の{where}の"
         "大きさは確認していません。"]
        if last is not None and width is None else []
    )
    if ranks is None and width is None:
        return [], unknown
    words = "と".join(
        word for word, used in (("次元の数", ranks), (last, width))
        if used is not None and word is not None
    )
    if outline.target_kind == "array" and len(outline.target_shape or ()) > 1:
        words += "と空間の大きさ"

    # 推定できなければ止めない (学習済みのモデルの設定を読めないなど, 学習で
    # 止まるとは限らないため). 数値の配列は, 学習で流すデータセットの入力の
    # 形で推定し, その形で計算がエラーになれば定義に書いた形で推定する.
    # 入力が推定の上限を超えるなど, 計算のエラーでなければ定義の形に戻さない
    # (例の大きさの出力を正解と比べると, 正しいモデルも止めるため)
    sized = (
        sized_spec(spec, outline.input_shape)
        if outline.target_kind == "array" else spec
    )
    given = None if sized is spec else shape_text(
        next(iter(sized["inputs"].values()))["shape"]
    )
    result = inferred_shapes(sized)
    value = result["outputs"].get(name)
    failure: list[dict[str, Any]] = []
    if given is not None and (
        value is None or (isinstance(value, dict) and "error" in value)
    ) and computed_error(result, outputs[name], name):
        written = inferred_shapes(spec)["outputs"].get(name)
        if isinstance(written, dict) and "error" not in written:
            # 計算が止まった最初のノード (無ければ出力の取り出しのエラー)
            place, why = next((
                (f"ノード {node}", str(item["error"]))
                for node, item in result["nodes"].items()
                if item["status"] == "error"
            ), (f"出力 {name}", unsized_reason(result, outputs[name], name)))
            failure = [{
                "level": "warning", "id": f"outputs.{name}",
                "message": f"データセットの入力 {given} では{place} を計算"
                f"できないので、このまま学習すると失敗します: {why}"
            }]
            value = written
            given = None
    if value is None or (isinstance(value, dict) and "error" in value):
        why = unsized_reason(result, outputs[name], name)
        basis = "" if given is None else f"データセットの入力 {given} では"
        return [], [*unknown, f"{basis}出力 {name} の形を推定できないので、"
                    f"{words}は確認していません: {why}"]
    why_not = shape_reason(value)
    if why_not is not None:
        return failure, [*unknown, f"出力 {name} の{words}は確認していま"
                         f"せん: {why_not}"]
    shape = value["shape"]

    # 次元の数を先に (違えば最後の次元が何の大きさかも分からないため)
    if assembly is not None and ranks is not None and len(shape) not in ranks:
        kind = ITEM_NAMES[str(assembly.shape)]
        dims = "か".join(f"{rank} 次元" for rank in ranks)
        return [{
            "level": "error", "id": f"outputs.{name}",
            "message": f"1 件あたりの出力の形は{kind}なので、出力 {name} を"
            f"件数の次元を含めて {dims}の形にしてください (今は "
            f"{shape_text(shape)})。"
        }], unknown
    if outline.target_kind == "audio" and width is not None:
        return audio_findings(spec, name, shape, width), unknown
    if outline.target_kind == "array" and outline.target_shape is not None:
        found = array_findings(name, shape, outline.target_shape, given)
        return [*found, *failure], unknown
    if width is None or len(shape) < 2 or shape[-1] == width:
        return [], unknown

    # 直し方に添える数の出どころ (区間のラベルの種類か, 正解の文の語彙)
    if outline.target_kind == "segments":
        reason = f"正解の区間のラベルは {width} 種類です。"
    else:
        tokenizer = f"{outline.target.model} の " if outline.target else ""
        reason = (f"正解の文は {tokenizer}tokenizer で番号にしてあり、語彙は "
                  f"{width} 個です。")
    found = [{
        "level": "error", "id": f"outputs.{name}",
        "message": f"出力 {name} の最後の次元 ({last}) を {width} にして"
        f"ください (今は {shape[-1]})。{reason}"
    }]

    return found, []


def sized_spec(
    spec: dict[str, Any], input_shape: Optional[tuple[int, ...]]
) -> dict[str, Any]:
    """
    定義のただ 1 つの入力の形を, データセットの入力の形に替えた定義を返す関数

    定義に書いた入力の大きさは例で, 学習ではデータセットの大きさが流れる.
    大きさを保つモデルや割合で広げるモデルは, 入力の大きさで出力の大きさが
    変わるので, 例の大きさのままでは正しいモデルを止めることがある. 件数が 1
    の例は 2 にする (大きさが 1 まで縮む所の正規化は, 学習で流れる 2 件以上
    なら計算できるのに, 1 件ではエラーになることがあるため)

    Parameters
    ----------
    spec: dict[str, Any]
        保存する定義 (書き換えない)
    input_shape: Optional[tuple[int, ...]]
        データセットの 1 件の入力の形 (分からなければ None)

    Returns
    ----------
    sized: dict[str, Any]
        形を替えた定義のコピー (入力が 1 つでないか, 次元の数が違うか,
        形が同じなら元の定義)
    """
    # 次元の数が違う入力は, 替えると何の次元か分からなくなるのでそのまま
    inputs = spec.get("inputs")
    if input_shape is None or not isinstance(inputs, dict) or (
        len(inputs) != 1
    ):
        return spec
    name, entry = next(iter(inputs.items()))
    shape = entry.get("shape") if isinstance(entry, dict) else None
    if not isinstance(shape, list) or len(shape) != len(input_shape) + 1:
        return spec
    if shape[1:] == list(input_shape):
        return spec
    count = 2 if shape[0] == 1 else shape[0]
    sized = {
        **spec, "inputs": {name: {**entry, "shape": [count, *input_shape]}}
    }

    return sized


def audio_findings(
    spec: dict[str, Any], name: str, shape: list[Optional[int]],
    channels: int
) -> list[dict[str, Any]]:
    """
    正解が音声のデータセットで, 定義の最初の出力の形が入力にそろうかを
    比べる関数

    出力は (件数, チャンネル, 標本の数) で, チャンネル数はデータセットの
    outputs (正解の音声のチャンネル数) と, 標本の数は最初の入力の最後の
    次元と同じにする (正解の波形は入力と同じ形にそろえてあるため)

    Parameters
    ----------
    spec: dict[str, Any]
        保存する定義
    name: str
        最初の出力の名前
    shape: list[Optional[int]]
        推定した最初の出力の形 (件数の次元を含む)
    channels: int
        データセットの outputs (正解の音声のチャンネル数)

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は outputs.<名前>). チャンネル
        数を先に比べ, 合えば標本の数を比べる
    """
    # 次元の数が 3 でなければ, 何の次元か分からないので比べない (次元の数
    # は受け渡しの 1 件あたりの出力の形で確かめる)
    if len(shape) != 3:
        return []
    if shape[1] != channels:
        # 呼び方は WIDTH_AXES と同じくテンプレートの引数の名前から受け取る
        word = WIDTH_AXES["audio"][1]
        return [{
            "level": "error", "id": f"outputs.{name}",
            "message": f"出力 {name} の 2 番目の次元 ({word}) を "
            f"{channels} にしてください (今は {shape[1]})。正解の音声は"
            f"入力と同じ形にそろえてあり、{channels} チャンネルです。"
        }]

    # 標本の数は, 最初の入力の最後の次元 (読めなければ比べない)
    inputs = spec.get("inputs")
    first = (next(iter(inputs.values()), None)
             if isinstance(inputs, dict) else None)
    sizes = first.get("shape") if isinstance(first, dict) else None
    samples = sizes[-1] if isinstance(sizes, list) and sizes else None
    if not isinstance(samples, int) or shape[2] in (None, samples):
        return []
    found = [{
        "level": "error", "id": f"outputs.{name}",
        "message": f"出力 {name} の最後の次元 (標本の数) を入力と同じ "
        f"{samples} にしてください (今は {shape[2]})。正解の音声は入力と"
        "同じ長さにそろえてあります。長さを変える部品 (stride のある畳み込み"
        "など) を見直してください。"
    }]

    return found


def array_findings(
    name: str, shape: list[Optional[int]], target_shape: tuple[int, ...],
    given: Optional[str] = None
) -> list[dict[str, Any]]:
    """
    正解が数値の配列のデータセットで, 定義の最初の出力の形が正解の配列に
    そろうかを比べる関数

    出力は (件数, チャンネル, 空間...) で, チャンネルと空間の大きさは正解の
    配列の 1 件の形 (target_shape) と同じにする. 次元の数, チャンネル,
    空間の軸の順に比べ, 最初に違う所を伝える

    Parameters
    ----------
    name: str
        最初の出力の名前
    shape: list[Optional[int]]
        推定した最初の出力の形 (件数の次元を含む)
    target_shape: tuple[int, ...]
        正解の配列の 1 件の形 (チャンネル, 空間...)
    given: Optional[str] = None
        定義の入力の形をデータセットの形に替えて推定したときの, 替えた形の
        文字 (定義の形のまま推定したなら None)

    Returns
    ----------
    found: list[dict[str, Any]]
        合わない所 (level, id, message. id は outputs.<名前>)
    """
    # 替えた形で推定したなら, 画面のノードに出る形 (定義の形で推定) と違う
    # 理由も伝える
    word = WIDTH_AXES["array"][1]
    wanted = "" if given is None else (
        f"今の形は、データセットの入力 {given} で計算したものです。"
    )

    # 正解の配列の形の呼び方 (空間が無い軸は書かない)
    wanted += f"正解の配列は {target_shape[0]} チャンネル"
    if len(target_shape) > 1:
        wanted += f"で、空間の大きさは {size_text(target_shape[1:])} です。"
    else:
        wanted += "です。"

    # 次元の数を先に (違えば, 何の次元が違うのか分からないため).
    # 大きさが決まらない次元 (None) は比べない
    message = None
    if len(shape) != len(target_shape) + 1:
        message = (
            f"出力 {name} を件数の次元を含めて {len(target_shape) + 1} 次元の"
            f"形にしてください (今は {shape_text(shape)})。{wanted}"
        )
    elif shape[1] not in (None, target_shape[0]):
        message = (
            f"出力 {name} の 2 番目の次元 ({word}) を {target_shape[0]} に"
            f"してください (今は {shape[1]})。{wanted}"
        )
    else:
        for axis, (made, want) in enumerate(
            zip(shape[2:], target_shape[1:], strict=True), start=3
        ):
            if made in (None, want):
                continue
            message = (
                f"出力 {name} の {axis} 番目の次元を {want} にしてください "
                f"(今は {made})。{wanted}大きさを縮めたり広げたりする部品 "
                "(stride のある畳み込み、Upsample など) を見直してください。"
            )
            break
    found = [] if message is None else [{
        "level": "error", "id": f"outputs.{name}", "message": message
    }]

    return found


def size_text(sizes: tuple[int, ...]) -> str:
    """
    空間の軸ごとの大きさを, 画面の文に入れる文字にする関数

    Parameters
    ----------
    sizes: tuple[int, ...]
        軸ごとの大きさ

    Returns
    ----------
    text: str
        大きさを × でつないだ文字 (例: 32 × 32)
    """
    text = " × ".join(str(size) for size in sizes)

    return text


def saved_output_shape(
    spec_path: Path, problem_path: Path
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """
    列の予測の問題で, 書いた定義のファイルを一度だけ読み, 中身の sha256
    と, 中身から出力の形を推定した結果を求める関数

    進みと同じ読み方 (実験のコピーを開くときの読み方) で読む (進みが
    比べる定義と同じものにするため). 目印の spec_sha256 と推定の結果を同じ
    中身から作り, 読む間に書き換えられても別の中身を指さないようにする

    Parameters
    ----------
    spec_path: Path
        書いた定義のファイル
    problem_path: Path
        問題の設定のファイル

    Returns
    ----------
    sha256: Optional[str]
        読んだ中身の sha256 (列の予測でない問題と, 読めない場合は None)
    shape: Optional[dict[str, Any]]
        出力の形の推定の結果 (output_shape). 列の予測でない問題, 出力が
        1 つでない定義と, 読めないか求められない場合は None (目印に残さず,
        進みが推定する. 定義を書いた後に呼ぶので, どの例外でも保存は
        落とさない)
    """
    # 循環する読み込みを避けて関数の中で
    from ml_createarchitecture.experiments import (
        MAX_SPEC_BYTES,
        parse_copy,
        read_plain,
    )

    try:
        if not is_column(read_problem(problem_path)):
            return None, None
        content = read_plain(spec_path, MAX_SPEC_BYTES)
    except Exception as error:
        LOGGER.warning("出力の形を目印に残せません", exc_info=error)
        return None, None
    if content is None:
        return None, None
    sha256 = hashlib.sha256(content).hexdigest()
    try:
        shape = output_shape(parse_copy(content))
    except Exception as error:
        LOGGER.warning("出力の形を目印に残せません", exc_info=error)
        return sha256, None

    return sha256, shape


@router.put("/project/model")
def save_project_model(body: ProjectSaveBody) -> ProjectSaved:
    """
    定義をプロジェクトの保存先に書く関数

    Parameters
    ----------
    body: ProjectSaveBody
        保存先を決める場所, models/ の下の名前か選んだモデル, 定義, 上書き
        するか

    Returns
    ----------
    saved: ProjectSaved
        書いたファイル, 更新時刻, 骨組みの約束の確認の通知と, 学習済みのモデル
        のリビジョンの警告

    問題の記録から決めた保存先では, 定義の隣の models/<名前>.dataset.json
    にデータセットの目印 (dataset.yaml か, ファイル 1 つのデータセットの
    ファイルの sha256 と, 書いた定義の sha256) を残す

    Raises
    ----------
    HTTPException
        確かめた保存先 (target) と違う場合と, 既にあり上書きしない場合は
        409, 定義を読めない場合は 422, 骨組みの約束に合わない所か, 列の
        予測でデータセットと形が合わない所か, 正解が文か部品の組の問題で
        最初の出力の形が合わない所か, 学習済みのモデルの名前と
        リビジョンか, 音声の周波数がデータセットの前処理と違う所か, 前処理
        が 2 度かかる所があり, それぞれを飛ばす旗
        (前の 3 つは accept_contract, 最後は accept_pretrained) が無い場合は
        409 (detail に画面の文 message, 種類 kind (contract,
        dataset か pretrained), 直す
        場所 findings, 通知 notes と比べた数 widths), 書けない場合は 500
        (他は保存先を決めるときと同じ)
    """
    # 押した時点の保存先を決め直し, 確かめた保存先と違うか, 既にあれば
    # 確認を求める (上書きの旗を確かめた保存先にだけ効かせるため)
    target = resolve_target(body.path, body.name, body.network)
    path = Path(target.path)
    if body.target is not None and body.target != target.path:
        raise HTTPException(
            409,
            f"確認したときの保存先 {body.target} が {path} に変わりました。"
            "保存先を選び直してください。"
        )
    if path.exists() and not body.overwrite:
        raise HTTPException(409, f"{path} が既にあります。")
    try:
        text = spec_text(body.spec)
    except ModelError as error:
        raise HTTPException(422, str(error)) from error

    # 学習済みの重みのノードは, データセットの前処理と名前とリビジョンを先に
    # 比べる (違うとエラーにならずに予測だけが悪くなるため. 別のモデルの
    # 名前では形も変わり, 形の確認が先だと当てはまらない直し方を勧めるため.
    # 骨組みの型に依らない)
    found: list[dict[str, Any]] = []
    notes: list[str] = []
    widths: dict[str, Any] = {}
    warnings: list[str] = []
    kind = "pretrained"
    message = ""
    # 読むのは比べるときだけ (どちらの確認も飛ばす保存では読まない)
    outline = (
        NO_OUTLINE if target.problem_path is None
        or (body.accept_pretrained and body.accept_contract)
        else dataset_outline(target.dataset)
    )
    if not body.accept_pretrained and target.problem_path is not None:
        found, warnings = pretrained_findings(outline, body.spec)
        message = pretrained_message(found)

    # 問題の設定の骨組みの約束に合わない所があれば, 書くかはユーザーの選択
    # (学習を始めてから食い違いに気付かないため. 直さずに書く指定では確認
    # 無し)
    if not found and not body.accept_contract:
        if target.composed:
            found, notes = formula_findings(target, body.spec)
        else:
            found, notes, widths = contract_findings(target, body.spec)
        message = (
            "モデルの入力と出力に、学習スクリプトのテンプレートが読む形と"
            f"合わない所が {len(found)} 件あります。直してから保存するか、"
            "直さずに保存するかを選んでください。"
        )
        kind = "contract"

    # 入力の形をデータセットで決める骨組みは, データセットの形と比べる
    # (約束が無く, 学習を始めてから初めて食い違いに気付くため). 式で組み立て
    # る課題は比べない (データセットの入力をそのままモデルに渡さないため)
    if not found and not body.accept_contract and not target.composed and (
        target.problem_path is not None
    ):
        found, more = column_findings(
            read_problem(Path(target.problem_path)), target.problem_path,
            target.dataset, body.spec
        )
        notes = [*notes, *more]
        # 正解が文か, 部品の組で書き出す問題は, 最初の出力の形を比べる
        # (列の予測の形の確認と重ねないため, 合わない所が無いときだけ)
        if not found:
            listed, more = form_findings(outline, target.assembly, body.spec)
            found = [item for item in listed if item["level"] == "error"]
            # 学習すると失敗する注意は, 保存したら警告に, 止めるなら通知に
            cautions = [str(item["message"]) for item in listed
                        if item["level"] == "warning"]
            notes = [*notes, *more, *(cautions if found else [])]
            warnings = [*warnings, *cautions]
        kind = "dataset"
        message = (
            "モデルの入力と出力に、データセットと形が合わない所が "
            f"{len(found)} 件あります。このまま学習すると失敗します。"
        )
    if found:
        raise HTTPException(409, {
            "message": message, "kind": kind,
            "findings": found, "notes": notes, "widths": widths,
        })

    # 保存先までの無いディレクトリは, プロジェクトの中だけ作る
    try:
        make_parents(path, target.project)
        updated_at = write_atomic(path, text)
    except OSError as error:
        raise HTTPException(
            500, f"{path} に書けません: {error}"
        ) from error

    # 問題の記録から決めた保存先には, 元にしたデータセットの目印を隣に残す.
    # 学習のプロジェクトのディレクトリから決めた保存先では, 記録のデータ
    # セットが分からないので残さず, 前の目印は消す. 目印を残せなくても保存は
    # 落とさず, 通知に書く
    if target.problem_path is not None and target.project is not None:
        inputs = None
        shape = None
        spec_sha256 = None
        if target.dataset and target.problem_path is not None:
            inputs = inputs_sha256(
                Path(target.project) / Path(target.dataset).expanduser(),
                Path(target.problem_path)
            )
            spec_sha256, shape = saved_output_shape(
                path, Path(target.problem_path)
            )
        note = write_mark(
            path, target.dataset, Path(target.project), inputs,
            model_answers(Path(target.problem_path)), shape, spec_sha256
        )
        if note is not None:
            notes = [*notes, note]
    else:
        remove_mark(path)
    saved = ProjectSaved(
        path=str(path), updated_at=updated_at, notes=notes,
        warnings=warnings
    )

    return saved
