import { useQuery } from '@tanstack/react-query'

import { useApi, type DatasetInputs } from '../api/client'
import { contractInputs } from './dataset'
import type { Spec } from './graph'
import { problemIdOf } from './stage'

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
 * 開いている定義の入力の形が, データセットの入力の形と違うときの知らせの文 (同じなら null).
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

/**
 * ML-Studio で選んだ問題に記録したデータセットの入力の形を読み, 開いている定義の入力と違うときの
 * 知らせの文を返す. 問題を選んでいない間, 読み込み中, 読めなかった間は null
 */
export function useDatasetMismatch(project: string | null, spec: Spec): string | null {
  const api = useApi()
  const problems = useQuery({
    queryKey: ['problems'],
    queryFn: api.listProblems,
    enabled: project !== null,
    retry: false,
  })
  const entry = problems.data?.problems.find((item) => problemIdOf(item.path) === project)
  const dataset = entry?.usable ? (entry.dataset ?? null) : null
  const inputs = useQuery({
    queryKey: ['dataset-inputs', dataset, entry?.path],
    queryFn: () => api.datasetInputs(dataset ?? '', entry?.path ?? null),
    enabled: dataset !== null,
    retry: false,
  })
  if (inputs.isError || !inputs.data) return null
  return datasetMismatch(spec, inputs.data)
}
