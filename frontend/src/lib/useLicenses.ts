import { useQueries } from '@tanstack/react-query'

import { useApi, type PretrainedInfo } from '../api/client'
import { useDebounced } from './debounce'
import type { Spec, UnitSpec } from './graph'
import { licenseParams } from './license'

/** 学習済みの重みを読む部品のノード 1 つのライセンス (本体のノードは sub が null) */
export interface NodeLicense {
  node: string
  sub: string | null
  unit: string
  info: PretrainedInfo | null | undefined
}

/**
 * 定義の全てのノード (本体と部分モデルの中) のうち, 学習済みの重みを読む部品のライセンスを読む.
 * 詳細の欄と同じキーで読むので, 一度読んだものは読み直さない. 打っている途中のモデルの名前で
 * 読みに行かないように, 詳細の欄と同じく値が 0.6 秒落ち着いてから聞く
 */
export function useLicenses(whole: Spec, units: Map<string, UnitSpec>): NodeLicense[] {
  const api = useApi()
  const targets = [
    ...Object.entries(whole.nodes).map(([node, def]) => ({ node, sub: null, def })),
    ...Object.entries(whole.subgraphs ?? {}).flatMap(([sub, graph]) =>
      Object.entries(graph.nodes ?? {}).map(([node, def]) => ({ node, sub, def })),
    ),
  ].flatMap(({ node, sub, def }) => {
    const weights = units.get(def.unit)?.weights_params ?? []
    if (weights.length === 0) return []
    return [{ node, sub, unit: def.unit, key: licenseParams(def.params ?? {}, weights) }]
  })
  // 落ち着いた後の対象 (文字列にして比べ, 同じ中身なら待ちを始め直さない)
  const settled = JSON.parse(useDebounced(JSON.stringify(targets), 600)) as typeof targets
  const results = useQueries({
    queries: settled.map((target) => ({
      queryKey: ['pretrained', target.unit, target.key],
      queryFn: () =>
        api.pretrained(
          target.unit,
          Object.fromEntries(JSON.parse(target.key) as [string, unknown][]),
        ),
      staleTime: 10 * 60 * 1000,
      retry: false,
    })),
  })
  return settled.map((target, index) => ({
    node: target.node,
    sub: target.sub,
    unit: target.unit,
    info: results[index]?.data,
  }))
}
