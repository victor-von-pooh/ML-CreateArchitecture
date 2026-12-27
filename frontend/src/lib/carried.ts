import { useQuery } from '@tanstack/react-query'

import { ApiError, useApi, type Api, type CarriedModel } from '../api/client'
import { withoutEnd } from './format'
import { parseRef, specWires, type Spec, type UnitSpec } from './graph'
import { isUnstarted } from './issues'

// 「入力と出力を作る」が, データセットに合わせて変える大きさの引数 (入力に直につながる部品と, 出力の
// つなぎ元の部品)
const INPUT_SIZES = ['in_features', 'in_channels', 'num_embeddings']
const OUTPUT_SIZES = ['out_features', 'out_channels']

/** 辞書の鍵を並べ直した値 (YAML に書いて読み直すと鍵の順が変わることがあるため) */
function sorted(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sorted)
  if (value === null || typeof value !== 'object') return value
  const record = value as Record<string, unknown>
  return Object.fromEntries(
    Object.keys(record)
      .sort()
      .map((key) => [key, sorted(record[key])]),
  )
}

/** 名前, 説明, 位置と, データセットに合わせて変わる大きさを除いた定義の文字 */
function essence(spec: Spec, units: Map<string, UnitSpec>): string {
  const sizes = new Map<string, Set<string>>()
  const ignore = (node: string, params: string[]) => {
    const names = sizes.get(node) ?? new Set<string>()
    params.forEach((param) => names.add(param))
    sizes.set(node, names)
  }
  for (const wire of specWires(spec, units)) {
    if (wire.source in spec.inputs && !(wire.source in spec.nodes)) ignore(wire.target, INPUT_SIZES)
  }
  for (const ref of Object.values(spec.outputs)) ignore(parseRef(ref).name, OUTPUT_SIZES)
  const nodes = Object.fromEntries(
    Object.entries(spec.nodes).map(([name, { ui: _ui, params, ...rest }]) => [
      name,
      {
        ...rest,
        params: Object.fromEntries(
          Object.entries(params ?? {}).filter(([param]) => !sizes.get(name)?.has(param)),
        ),
      },
    ]),
  )
  return JSON.stringify(
    sorted({
      inputs: Object.keys(spec.inputs),
      nodes,
      outputs: spec.outputs,
      subgraphs: spec.subgraphs ?? {},
    }),
  )
}

/**
 * 2 つの定義が同じモデルか. 入力と出力の大きさは, 今の問題のデータセットに合わせると変わるので,
 * 違っていても同じとみなす
 */
export function sameModel(first: Spec, second: Spec, units: Map<string, UnitSpec>): boolean {
  return essence(first, units) === essence(second, units)
}

/** 引き継いでいない理由を付けた文 */
export function notCarriedText(carried: Pick<CarriedModel, 'name' | 'reason'>): string {
  return `前の問題「${carried.name}」のモデルの定義は引き継いでいません。${carried.reason ?? ''}`
}

/**
 * 段階を開いた人に見せる, 前の問題のモデルの定義を引き継いだかの文. 引き継いだものは, 画面の定義と
 * 比べて, 引き継いだままか, 変わったかを分ける
 */
export function carriedText(
  carried: CarriedModel,
  current: Spec,
  units: Map<string, UnitSpec>,
): string {
  if (!carried.spec) return notCarriedText(carried)
  const source = `前の問題「${carried.name}」で選んだモデル`
  if (isUnstarted(current)) {
    return `${source}の定義を引き継ぎます。入力と出力を作るときに開きます。`
  }
  return sameModel(carried.spec as unknown as Spec, current, units)
    ? `${source}の定義を引き継いでいます。`
    : `今の定義は、${source}から変わっています。引き継いだ定義は「データセットと学習のプロジェクト」で開き直せます。`
}

/** 引き継いだ定義を読んだ結果 (carried は頼まれていない問題なら null, failure は読めなかった理由) */
export type CarriedRead = { carried: CarriedModel | null; failure: string | null }

/** 読めなかったときの文 (引き継いだかが分からないことを黙っていないため) */
export function carriedFailure(error: unknown): string {
  const reason = error instanceof Error ? error.message : String(error)
  return `前の問題のモデルの定義を引き継いだかを確認できません。${withoutEnd(reason)}。`
}

/**
 * 問題の始まりの定義として預かった, 前の問題のモデルの定義を読む. 保存場所に無い問題 (404) は,
 * 頼まれていない問題と同じ
 */
export async function readCarried(api: Api, problem: string): Promise<CarriedRead> {
  try {
    return { carried: (await api.carriedModel(problem)) ?? null, failure: null }
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return { carried: null, failure: null }
    return { carried: null, failure: carriedFailure(error) }
  }
}

/** ML-Studio で選んだ問題の, 引き継いだ定義を読む (選んでいない間と読む間は undefined) */
export function useCarried(project: string | null): CarriedRead | undefined {
  const api = useApi()
  const query = useQuery({
    queryKey: ['carried', project],
    queryFn: () => readCarried(api, project ?? ''),
    enabled: project !== null,
    retry: false,
  })
  return query.data
}
