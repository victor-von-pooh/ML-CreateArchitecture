// 学習のプロジェクトに保存したときの「models/ の下の名前」を, 定義の名前 (保存する名前) ごとに
// ブラウザに覚える. 候補ごとに違う名前を付けて保存し直すため

// ブラウザに保存する鍵と, 覚える定義の数の上限 (古いものから忘れる)
const MODEL_NAMES_KEY = 'ml-createarchitecture:project-model-names'
export const MODEL_NAMES_LIMIT = 100

/**
 * 覚えた名前の並び (定義の名前と「models/ の下の名前」の組. 古い順). 読めない場合と形が違う場合は空.
 * 定義の名前が数だけでも順を保つよう, オブジェクトではなく組の並びで持つ
 */
function modelNames(): Map<string, string> {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(MODEL_NAMES_KEY) ?? '[]')
    if (!Array.isArray(value)) return new Map()
    return new Map(
      value.filter(
        (entry: unknown): entry is [string, string] =>
          Array.isArray(entry) &&
          entry.length === 2 &&
          typeof entry[0] === 'string' &&
          typeof entry[1] === 'string',
      ),
    )
  } catch {
    return new Map()
  }
}

/** 定義の名前に対して覚えた「models/ の下の名前」(無ければ空) */
export function rememberedModelName(spec: string): string {
  if (!spec) return ''
  return modelNames().get(spec) ?? ''
}

/** 定義の名前に対して「models/ の下の名前」を覚える (空の名前は忘れる. 書けない場合は覚えない) */
export function rememberModelName(spec: string, name: string): void {
  if (!spec) return
  const table = modelNames()
  // 最後に保存した定義を後ろに置き, 上限を超えたら前から消す
  table.delete(spec)
  if (name) table.set(spec, name)
  const entries = [...table].slice(-MODEL_NAMES_LIMIT)
  try {
    window.localStorage.setItem(MODEL_NAMES_KEY, JSON.stringify(entries))
  } catch {
    // 覚えられなくても操作は続ける
  }
}
