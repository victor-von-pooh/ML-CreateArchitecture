import { Plus } from 'lucide-react'
import { useId, useState } from 'react'

import type { ExampleSummary } from '../../api/client'
import { Button } from '../../components/ui'
import type { UnitSpec } from '../../lib/graph'
import { previewParams, valuesOf } from '../../lib/license'
import { PretrainedStatus } from './PretrainedLicense'

/**
 * 部品の一覧で, 学習済みの重みを読む部品を置く前に, 読む重みを選んでライセンス, 大きさ,
 * パラメータ数, 配布元のページを見る欄. 「この重みで置く」で, 書いた引数の値のまま置く
 */
export function WeightsPreview({
  unit,
  onPlace,
}: {
  unit: UnitSpec
  onPlace: (params: Record<string, unknown>) => void
}) {
  const id = useId()
  const params = previewParams(unit)
  // 欄の値 (部品の既定から始める. 文字の既定が無ければ空)
  const [values, setValues] = useState<Record<string, string | boolean>>(() =>
    Object.fromEntries(
      params.map((param) => [
        param.name,
        param.kind === 'bool'
          ? param.default === true
          : typeof param.default === 'string'
            ? param.default
            : '',
      ]),
    ),
  )
  const written = valuesOf(params, values)
  return (
    <section
      aria-label={`${unit.name} の学習済みの重み`}
      className="mx-1 mb-1 space-y-2 rounded-md border border-line bg-surface-2/40 p-2 text-xs"
    >
      <p className="text-ink-2">
        読む重みを書くと、置く前にライセンス、重みの大きさ、パラメータ数を確認できます。
      </p>
      {params.map((param) => {
        const field = `${id}-${param.name}`
        const suggestions = (param.suggestions ?? param.choices ?? []).filter(
          (value): value is string => typeof value === 'string',
        )
        return param.kind === 'bool' ? (
          <label key={param.name} className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={values[param.name] === true}
              onChange={(event) =>
                setValues((current) => ({ ...current, [param.name]: event.target.checked }))
              }
            />
            <span className="font-mono">{param.name}</span>
          </label>
        ) : (
          <label key={param.name} htmlFor={field} className="block space-y-0.5">
            <span className="block font-mono text-ink-2">{param.name}</span>
            <input
              id={field}
              value={String(values[param.name] ?? '')}
              onChange={(event) =>
                setValues((current) => ({ ...current, [param.name]: event.target.value }))
              }
              list={suggestions.length > 0 ? `${field}-list` : undefined}
              placeholder={param.description}
              className="h-7 w-full rounded border border-line bg-bg px-1.5 font-mono"
            />
            {suggestions.length > 0 && (
              <datalist id={`${field}-list`}>
                {suggestions.map((value) => (
                  <option key={value} value={value} />
                ))}
              </datalist>
            )}
          </label>
        )
      })}
      <PretrainedStatus
        unit={unit.name}
        params={written}
        weightsParams={unit.weights_params ?? []}
        compact
      />
      <Button variant="secondary" icon={Plus} onClick={() => onPlace(written)}>
        この重みで置く
      </Button>
    </section>
  )
}

/** 同梱の例の, 学習済みの重みを読むノードのライセンス, 大きさ, パラメータ数, 配布元のページ (開く前に見る分) */
export function ExampleWeights({ weights }: { weights: ExampleSummary['weights'] }) {
  if (!weights || weights.length === 0) return null
  return (
    <div className="space-y-1 px-2 pb-2 text-xs">
      {weights.map((item) => (
        <section key={item.node} aria-label={`${item.node} の学習済みの重み`} className="space-y-1">
          <p className="text-ink-3">
            学習済みの重みを読むノード <span className="font-mono">{item.node}</span>
          </p>
          <PretrainedStatus
            unit={item.unit}
            params={item.params ?? {}}
            weightsParams={Object.keys(item.params ?? {})}
            compact
          />
        </section>
      ))}
    </div>
  )
}
