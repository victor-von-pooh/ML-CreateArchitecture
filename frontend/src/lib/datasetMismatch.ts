import { useQuery } from '@tanstack/react-query'

import { useApi, type DatasetInputs } from '../api/client'
import type { BaseNotice } from './baseModel'
import { baseDifference, contractInputs, repeatedStepNotes } from './dataset'
import type { Spec, UnitSpec } from './graph'
import { problemIdOf } from './stage'
import { useStepNames } from './useNames'

/** 形の文 (決まらない次元は, 先頭ならバッチ, 他は「不定」と書く) */
function shapeLabel(dims: (number | null)[]): string {
  const words = dims.map((dim, at) => (dim !== null ? String(dim) : at === 0 ? 'バッチ' : '不定'))
  return `[${words.join(', ')}]`
}

/** データセットの入力の形 (読んだ形. 骨組みが足す分は入れる) */
function datasetDims(item: DatasetInputs['inputs'][number]): (number | null)[] {
  const dims = item.dataset_shape
  return dims && dims.length === item.shape.length ? dims : item.shape
}

/**
 * 開いている定義の入力の形が, データセットの入力の形と違うときの通知の文 (同じなら null).
 * 先頭の次元 (バッチ) は比べない. 定義の入力が空 (新しい空の定義) のときと, 形を書いていない
 * 入力は比べない. データセットの入力で, 定義に無い名前は違うとみなす
 */
export function datasetMismatch(spec: Spec, raw: DatasetInputs): string | null {
  const names = Object.keys(spec.inputs)
  if (names.length === 0) return null
  for (const item of contractInputs(raw).inputs) {
    const dims = datasetDims(item)
    const input = spec.inputs[item.name]
    if (item.name in spec.inputs && input?.shape === undefined) continue
    const shape = input?.shape
    const same =
      shape !== undefined &&
      shape.length === dims.length &&
      dims.every((dim, at) => at === 0 || dim === null || dim === shape[at])
    if (!same) {
      const now = shape ? `${item.name} [${shape.join(', ')}]` : `${item.name} 無し`
      return `データセットの入力の形 ${item.name} ${shapeLabel(dims)} と今の定義の入力 ${now} が違います。「データセットと学習のプロジェクト」の「入力と出力を作る」で作り直してください。`
    }
  }
  return null
}

/** 定義の入力とデータセットの入力の形を比べた結果 */
export type DatasetMatch =
  /** 比べていない (データセットが無い, 読めない, 定義の入力が空) */
  | { status: 'none' }
  /** データセットを読んでいる */
  | { status: 'loading' }
  /** 形が合う */
  | { status: 'match' }
  /** 形が違う (text は通知の文) */
  | { status: 'mismatch'; text: string }

/** データセットの入力を読んだ結果の置き場所の名前 (引数は useDatasetInputs と同じ) */
export function datasetInputsKey(dataset: string | null, problem: string | null) {
  return ['dataset-inputs', dataset, problem] as const
}

/**
 * データセットの入力を読む. dataset はデータセットの場所 (無ければ読まない), problem は問題の設定の
 * ファイル (読み方を問題から決めるため. 無ければ null)
 */
function useDatasetInputs(dataset: string | null, problem: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: datasetInputsKey(dataset, problem),
    queryFn: () => api.datasetInputs(dataset ?? '', problem),
    enabled: dataset !== null,
    retry: false,
  })
}

/**
 * 読み終えたデータセットの入力 (データセットが無いか, 読めなければ null). 読み直している間も null に
 * する (useDatasetMatch と同じ)
 */
function useSettledInputs(dataset: string | null, problem: string | null): DatasetInputs | null {
  const { data, isError, isFetching } = useDatasetInputs(dataset, problem)
  return isError || isFetching ? null : (data ?? null)
}

/**
 * データセットの入力の形を読み, 定義の入力と比べる. dataset はデータセットの場所,
 * problem は問題の設定のファイル (読み方を問題から決めるため. 無ければ null)
 */
export function useDatasetMatch(
  dataset: string | null,
  problem: string | null,
  spec: Spec,
): DatasetMatch {
  const inputs = useDatasetInputs(dataset, problem)
  if (dataset === null) return { status: 'none' }
  // 読み直している間も比べない (データセットを作り直した後に, 前の形で食い違いを出さないため).
  // 前に読めなかった後の読み直しも同じなので, 読めなかったかより先に見る
  if (inputs.isFetching) return { status: 'loading' }
  if (inputs.isError) return { status: 'none' }
  if (!inputs.data) return { status: 'loading' }
  if (Object.keys(spec.inputs).length === 0) return { status: 'none' }
  const text = datasetMismatch(spec, inputs.data)
  return text === null ? { status: 'match' } : { status: 'mismatch', text }
}

/**
 * 問題の設定で選んだ公開のモデルと層が, 今の定義に入っていないときの通知 (選んでいないか, 入って
 * いるか, 読めなければ null). dataset と problem は useDatasetMatch と同じ. opened は開いたテンプレートの定義
 * (テンプレートから始めていなければ null)
 */
export function useBaseNotice(
  dataset: string | null,
  problem: string | null,
  spec: Spec,
  units: Map<string, UnitSpec>,
  opened: Spec | null,
): BaseNotice | null {
  const inputs = useSettledInputs(dataset, problem)
  return inputs && baseDifference(spec, inputs, units, opened)
}

/**
 * データセットの前処理が, 部品の中の前処理と重なって 2 度かかるときの通知 (無いか, 読めなければ空).
 * dataset と problem は useDatasetMatch と同じ
 */
export function useRepeatedSteps(
  dataset: string | null,
  problem: string | null,
  spec: Spec,
  units: Map<string, UnitSpec>,
): string[] {
  const inputs = useSettledInputs(dataset, problem)
  const steps = useStepNames()
  return inputs ? repeatedStepNotes(spec, inputs, units, steps) : []
}

/**
 * ML-Studio で選んだ問題に記録したデータセットの場所と, 問題の設定のファイル. 問題を選んでいない間と
 * 読めなかった間の場所は null. 式で組み立てる課題も null (データセットの入力をそのままモデルに
 * 渡さないので, 違っていても正しいため)
 */
export function useRecordedDataset(project: string | null): {
  dataset: string | null
  problem: string | null
} {
  const api = useApi()
  const problems = useQuery({
    queryKey: ['problems'],
    queryFn: api.listProblems,
    enabled: project !== null,
    retry: false,
  })
  const entry = problems.data?.problems.find((item) => problemIdOf(item.path) === project)
  return {
    dataset: entry?.usable && !entry.composed ? (entry.dataset ?? null) : null,
    problem: entry?.path ?? null,
  }
}

/**
 * ML-Studio で選んだ問題に記録したデータセットの入力の形を読み, 開いている定義の入力と違うときの
 * 通知の文を返す. 問題を選んでいない間, 読み込み中, 読めなかった間と, 式で組み立てる課題は null
 */
export function useDatasetMismatch(project: string | null, spec: Spec): string | null {
  const { dataset, problem } = useRecordedDataset(project)
  const match = useDatasetMatch(dataset, problem, spec)
  return match.status === 'mismatch' ? match.text : null
}
