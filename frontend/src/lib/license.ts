import type { ParamSpec, UnitSpec } from './graph'

// 読む重みを決める引数 (これと重みを読む引数だけが変わったときに聞き直す). 名前とバージョンと,
// 名前とバージョン以外で重みを変える引数 (ML-ModelControl の pretrained.py の WEIGHT_OVERRIDE_PARAMS
// と timm の pretrained_cfg. 足したら合わせる)
export const SOURCE_PARAMS = [
  'model_name',
  'revision',
  'name',
  'encoder_name',
  'pretrained_cfg',
  'pretrained_cfg_overlay',
  'checkpoint_path',
  'pretrained_url',
  'weights_url',
  'pretrained_path',
]

/** ライセンスに関わる引数だけを, 決まった順の JSON の文字にする (落ち着くまで待つ値を安定させる) */
export function licenseParams(params: Record<string, unknown>, weightsParams: string[]): string {
  const keys = [...new Set([...SOURCE_PARAMS, ...weightsParams])].sort()
  return JSON.stringify(keys.filter((key) => key in params).map((key) => [key, params[key]]))
}

/** 重みの大きさのバイト数を, 人が読める単位 (B, KB, MB, GB, TB. 1024 ごと) の文字にする.
 * 負の値, 無限, NaN は null */
export function formatBytes(size: number): string | null {
  if (!Number.isFinite(size) || size < 0) return null
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  // バイトと 10 以上は整数, 他は小数 1 桁に丸める
  const round = (value: number, index: number) =>
    index === 0 || value >= 10 ? Math.round(value) : Math.round(value * 10) / 10
  // 単位を上げるかは丸めた後の値で決める (1048575 B を 1024 KB にしないため)
  let index = 0
  let value = size
  let rounded = round(value, index)
  while (rounded >= 1024 && index < units.length - 1) {
    value /= 1024
    index += 1
    rounded = round(value, index)
  }
  // 丸めて 10 になったもの (9.97 MB) は整数で出す
  const text = index === 0 || rounded >= 10 ? rounded.toString() : rounded.toFixed(1)
  return `${text} ${units[index]}`
}

/** 置く前に書ける, 読む重みを決める引数 (モデルの名前, バージョン, 重みを読む引数のうち, 文字と真偽の値のもの) */
export function previewParams(unit: UnitSpec): ParamSpec[] {
  const keys = new Set([...SOURCE_PARAMS, ...(unit.weights_params ?? [])])
  return unit.params.filter(
    (param) => keys.has(param.name) && (param.kind === 'str' || param.kind === 'bool'),
  )
}

/** 欄の値から, 部品に書く引数の値を作る (空の文字と既定と同じ値は書かない. 書かない引数は既定の値で読む) */
export function valuesOf(params: ParamSpec[], values: Record<string, string | boolean>) {
  const result: Record<string, unknown> = {}
  for (const param of params) {
    const raw = values[param.name]
    const value = typeof raw === 'string' ? raw.trim() : raw
    if (value === undefined || value === '' || value === param.default) continue
    result[param.name] = value
  }
  return result
}
