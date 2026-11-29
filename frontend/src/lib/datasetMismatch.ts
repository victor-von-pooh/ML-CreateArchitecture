import { useQuery } from '@tanstack/react-query'

import { useApi, type DatasetInputs } from '../api/client'
import { contractInputs } from './dataset'
import type { Spec } from './graph'
import { problemIdOf } from './stage'

/** 形の文 (決まらない次元 (バッチ) は「バッチ」と書く) */
function shapeLabel(dims: (number | null)[]): string {
  return `[${dims.map((dim) => (dim === null ? 'バッチ' : String(dim))).join(', ')}]`
}

/** データセットの入力の形 (読んだ形. 骨組みが足す分は入れる) */
function datasetDims(item: DatasetInputs['inputs'][number]): (number | null)[] {
  const dims = item.dataset_shape
  return dims && dims.length === item.shape.length ? dims : item.shape
}

/**
 * 開いている定義の入力の形が, データセットの入力の形と違うときの知らせの文 (同じなら null).
 * 先頭の次元 (バッチ) は比べず, 同じ名前の入力だけを比べる. 同じ名前が 1 つも無ければ,
 * 先頭の入力どうしを比べる
 */
export function datasetMismatch(spec: Spec, raw: DatasetInputs): string | null {
  const info = contractInputs(raw)
  const names = Object.keys(spec.inputs)
  const pairs = info.inputs.filter((item) => names.includes(item.name))
  const targets = pairs.length > 0 ? pairs : info.inputs.slice(0, 1)
  for (const item of targets) {
    const name = pairs.length > 0 ? item.name : names[0]
    const shape = name === undefined ? undefined : spec.inputs[name]?.shape
    const dims = datasetDims(item)
    const same =
      shape !== undefined &&
      shape.length === dims.length &&
      dims.every((dim, at) => at === 0 || dim === null || dim === shape[at])
    if (!same) {
      const now =
        name === undefined ? '無し' : `${name} ${shape ? `[${shape.join(', ')}]` : '(形なし)'}`
      return `データセットの入力の形 ${shapeLabel(datasetDims(item))} と今の定義の入力 ${now} が違います. 「データセットと学習のプロジェクト」の「入力と出力を作る」で作り直してください`
    }
  }
  return null
}

/**
 * 殻で選んだ問題に記録したデータセットの入力の形を読み, 開いている定義の入力と違うときの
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
