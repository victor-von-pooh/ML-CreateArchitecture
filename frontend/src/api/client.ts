import { createContext, useContext } from 'react'

import { errorText, fetchApi } from '../components/common-utils'
import type { components } from './schema'
import type { Spec, UnitSpec } from '../lib/graph'

// API の型 (バックエンドの OpenAPI から生成)
type Schemas = components['schemas']
export type Issue = Schemas['Issue']
export type NodeResult = Schemas['NodeResult']
export type CheckResult = Schemas['CheckResult']
export type ModelSummary = Schemas['ModelSummary']
export type Info = Schemas['AppInfo']
export type Names = Schemas['Names']
export type ModelFile = Schemas['ModelFile']
export type ExportResult = Schemas['ExportResult']
export type ExampleSummary = Schemas['ExampleSummary']
export type PretrainedInfo = Schemas['PretrainedInfo']
export type WeightsResult = Schemas['WeightsResult']
export type WeightsReport = Schemas['WeightsReport']
export type ModulesInfo = Schemas['ModulesInfo']
export type DatasetInputs = Schemas['DatasetInputs']
export type ProjectTarget = Schemas['ProjectTarget']
export type ProjectNetwork = Schemas['ProjectNetwork']
export type ProjectSaved = Schemas['ProjectSaved']
export type ProblemEntry = Schemas['ProblemEntry']
export type ProblemList = Schemas['ProblemList']
export type ProjectModel = Schemas['ProjectModel']
export type CarriedModel = Schemas['ModelCarried']
export type ExperimentList = Schemas['ExperimentList']
export type ExperimentEntry = Schemas['ExperimentEntry']
export type ExperimentSpec = Schemas['ExperimentSpec']
export type TemplateMatch = Schemas['TemplateMatch']
export type TemplateAdapted = Schemas['TemplateAdapted']

/** 進みの次の操作 (ML-Studio が出すボタン. path は段階のパスの頭からの相対で, 頭でよければ null) */
export interface StageNext {
  label: string
  detail: string
  path: string | null
}

/**
 * この段階の進み (`GET /progress`. back は戻る段階の鍵で, 無いときは null.
 * next は次の操作で, 無いときは null)
 */
export interface StageProgress {
  state: 'skip' | 'blocked' | 'none' | 'stale' | 'done'
  summary: string
  back: string | null
  next?: StageNext | null
  /** 問題の設定が完了していないときの, 直すところが残る問い (名前は ML-Quest の値) */
  missing?: MissingQuestion[]
}

/** 問題の設定で直すところが残る問い (問いに結べない直すところは section, title, answered が null) */
export interface MissingQuestion {
  id: string
  section: number | null
  section_title: string | null
  title: string | null
  /** 答えたか (答えていない問いか, 答えた値のエラーか) */
  answered: boolean | null
  message: string
}

/** API がエラーを返したときの例外 (detail は文でない detail の中身. 文なら null) */
export class ApiError extends Error {
  readonly status: number
  readonly detail: unknown

  constructor(status: number, message: string, detail: unknown = null) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

/** 骨組みの約束に合わない所の 1 件 (ML-Quest の check_model_contract. id は直す場所) */
export type ContractFinding = { level: string; id: string; message: string }

/**
 * 保存の 409 で断られた所の種類. contract は骨組みの約束, dataset は列の予測でデータセットと形が
 * 合わない所, pretrained は学習済みのモデルの名前, リビジョン, 音声の周波数がデータセットの前処理と
 * 違う所
 */
export type ContractKind = 'contract' | 'dataset' | 'pretrained'

/** 保存の 409 で断られた所 (文, 直す場所, 通知, 種類) */
export type ContractRefusal = {
  message: string
  findings: ContractFinding[]
  notes: string[]
  kind: ContractKind
}

/**
 * 保存の 409 の detail が骨組みの約束に合わない所なら, 文, 直す場所, 通知, 種類を返す
 * (知らない種類は骨組みの約束として扱う)
 */
export function contractDetail(error: unknown): ContractRefusal | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null
  const detail = error.detail
  if (!detail || typeof detail !== 'object' || !('findings' in detail)) return null
  const { findings, notes, kind } = detail as {
    findings: unknown
    notes?: unknown
    kind?: unknown
  }
  if (!Array.isArray(findings)) return null
  return {
    message: error.message,
    findings: findings.map((item: unknown) => {
      const record = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>
      return {
        level: String(record.level ?? 'error'),
        id: String(record.id ?? ''),
        message: String(record.message ?? ''),
      }
    }),
    notes: Array.isArray(notes) ? notes.map(String) : [],
    kind: kind === 'dataset' || kind === 'pretrained' ? kind : 'contract',
  }
}

/**
 * エラーのレスポンスから表示する文と, 文でない detail を取り出す. 文は共通の
 * errorText で作る (422 は欄ごとに 1 行, 既定の 404 はエンドポイントのエラー, message を持つ
 * detail はその文)
 */
async function readError(response: Response): Promise<{ message: string; detail: unknown }> {
  let body: unknown = undefined
  try {
    body = await response.json()
  } catch {
    // JSON でない場合は状態の文を使う
  }
  const message = errorText(response.status, response.statusText, body)
  const detail =
    body && typeof body === 'object' && 'detail' in body
      ? (body as { detail: unknown }).detail
      : null
  return { message, detail: typeof detail === 'string' ? null : (detail ?? null) }
}

/** JSON の API を呼ぶ */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchApi(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    const { message, detail } = await readError(response)
    throw new ApiError(response.status, message, detail)
  }
  // 中身の無い応答 (消した場合の 204) は undefined
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** 段に分けた問題で選んだ段の名前を送るヘッダー (URL エンコードした名前) */
export const PART_HEADER = 'x-ml-part'

/**
 * API の頭 (単独では `/api`, ML-Studio に載せたときは `/api/model`) の下に送る呼び出しの関数のまとまりを作る
 *
 * @param base - API の頭 (末尾の `/` は無し)
 * @param part - ML-Studio で選んだ段の名前 (段に分けた問題のときだけ. 全ての呼び出しのヘッダーで送る)
 */
export function createApi(base: string, part: string | null = null) {
  // 段を選んでいれば全ての呼び出しに段の名前を足す (サーバーが選んだ段の問題として読む)
  const call = <T>(path: string, init?: RequestInit): Promise<T> =>
    part === null
      ? request<T>(path, init)
      : request<T>(path, {
          ...init,
          headers: { ...init?.headers, [PART_HEADER]: encodeURIComponent(part) },
        })
  return {
    listUnits: () => call<UnitSpec[]>(`${base}/units`),
    info: () => call<Info>(`${base}/info`),
    /** 画面に出す名前の表 (タスクの名前は ML-Quest から) */
    names: () => call<Names>(`${base}/names`),
    /** 起動の設定で読み込んだ自作の部品のモジュール */
    listModules: () => call<ModulesInfo>(`${base}/modules`),
    /** 確認と形の推定 (infer が false なら確認だけ) */
    check: (spec: Spec, infer = true) =>
      call<CheckResult>(`${base}/check`, {
        method: 'POST',
        body: JSON.stringify({ spec, infer }),
      }),
    exportPython: (spec: Spec, className: string) =>
      call<ExportResult>(`${base}/export`, {
        method: 'POST',
        body: JSON.stringify({ spec, class_name: className }),
      }),
    /** 学習済みの重みのライセンス (重みを読まない場合は null) */
    pretrained: (unit: string, params: Record<string, unknown>) =>
      call<PretrainedInfo | null>(`${base}/pretrained`, {
        method: 'POST',
        body: JSON.stringify({ unit, params }),
      }),
    /** 定義全体を組み立てて外部の重みを読み, ノードごとの報告を返す */
    weights: (spec: Spec) =>
      call<WeightsResult>(`${base}/weights`, {
        method: 'POST',
        body: JSON.stringify({ spec }),
      }),
    listModels: () => call<ModelSummary[]>(`${base}/models`),
    listExamples: () => call<ExampleSummary[]>(`${base}/examples`),
    getExample: (name: string) => call<ModelFile>(`${base}/examples/${encodeURIComponent(name)}`),
    getModel: (name: string) => call<ModelFile>(`${base}/models/${encodeURIComponent(name)}`),
    deleteModel: (name: string) =>
      call<void>(`${base}/models/${encodeURIComponent(name)}`, { method: 'DELETE' }),
    /** データセットのディレクトリから, 入力と出す値の数を読む (ML-EDA) */
    datasetInputs: (path: string, problem: string | null = null) =>
      call<DatasetInputs>(`${base}/dataset/inputs`, {
        method: 'POST',
        body: JSON.stringify({ path, problem }),
      }),
    /** 定義が書き換えられるテンプレートのままなら, テンプレートと引数の今の値と場所 (テンプレートでなければ null) */
    matchTemplate: (spec: Spec) =>
      call<TemplateMatch | null>(`${base}/templates/match`, {
        method: 'POST',
        body: JSON.stringify({ spec }),
      }),
    /** テンプレートのままの定義の引数を ML-ModelControl の adapt_example で書き換える (書かない引数は今の値) */
    adaptTemplate: (spec: Spec, name: string, values: Record<string, number>) =>
      call<TemplateAdapted>(`${base}/templates/adapt`, {
        method: 'POST',
        body: JSON.stringify({ spec, name, values }),
      }),
    /** ML-Pathfinder の保存場所の問題の設定 (更新の新しい順. 使えないものは理由付き) */
    listProblems: () => call<ProblemList>(`${base}/problems`),
    /** ML-Studio で選んだ問題の, この段階の進み (識別子は問題の保存場所のディレクトリの名前) */
    getProgress: (problem: string) =>
      call<StageProgress>(`${base}/progress?problem=${encodeURIComponent(problem)}`),
    /** 問題の始まりの定義として預かった, 前の問題で選んだモデルの定義 (頼まれていない問題は null) */
    carriedModel: (problem: string) =>
      call<CarriedModel | null>(`${base}/problems/carried?problem=${encodeURIComponent(problem)}`),
    /** プロジェクトのディレクトリか問題の設定から, 定義の保存先を求める (name は models/ の下の名前. 空なら既定) */
    projectTarget: (path: string, name: string, network: string | null = null) =>
      call<ProjectTarget>(`${base}/project/target`, {
        method: 'POST',
        body: JSON.stringify({ path, name, network }),
      }),
    /**
     * 定義をプロジェクトの保存先に書く (target は確かめた保存先. 決め直した保存先と違うか,
     * 既にあり overwrite が偽なら 409. 骨組みの約束に合わない所があり acceptContract が偽なら,
     * 直す場所を detail に付けて 409. 学習済みのモデルがデータセットの前処理と違い acceptPretrained が偽でも 409)
     */
    saveProjectModel: (
      path: string,
      name: string,
      spec: Spec,
      target: string,
      overwrite: boolean,
      acceptContract = false,
      acceptPretrained = false,
      network: string | null = null,
    ) =>
      call<ProjectSaved>(`${base}/project/model`, {
        method: 'PUT',
        body: JSON.stringify({
          path,
          name,
          spec,
          target,
          overwrite,
          accept_contract: acceptContract,
          accept_pretrained: acceptPretrained,
          network,
        }),
      }),
    /** プロジェクトか問題の保存先の定義を読む (ML-Studio で選んだ問題の定義を開くため. 無ければ exists が偽) */
    readProjectModel: (path: string, network: string | null = null) =>
      call<ProjectModel>(`${base}/project/model/read`, {
        method: 'POST',
        body: JSON.stringify({ path, network }),
      }),
    /** プロジェクトの実験と, 学習に使った定義のコピーを開けるかの一覧 */
    listExperiments: (path: string) =>
      call<ExperimentList>(`${base}/project/experiments`, {
        method: 'POST',
        body: JSON.stringify({ path }),
      }),
    /** 実験の定義のコピーを読む (run と root は一覧の run と保存場所) */
    openExperimentSpec: (path: string, run: string, root: string) =>
      call<ExperimentSpec>(`${base}/project/experiment-spec`, {
        method: 'POST',
        body: JSON.stringify({ path, run, root }),
      }),
    saveModel: (name: string, spec: Spec) =>
      call<ModelSummary>(`${base}/models/${encodeURIComponent(name)}`, {
        method: 'PUT',
        body: JSON.stringify({ spec }),
      }),
  }
}

/** API の呼び出しの関数のまとまり */
export type Api = ReturnType<typeof createApi>

/** ルートの部品が決めた API の頭の呼び出しの関数のまとまり (既定は単独の頭 `/api`) */
export const ApiContext = createContext<Api>(createApi('/api'))

/** ルートの部品が決めた API の頭の呼び出しの関数のまとまりを使う */
export function useApi(): Api {
  return useContext(ApiContext)
}
