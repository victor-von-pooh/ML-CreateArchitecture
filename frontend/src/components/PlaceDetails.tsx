/**
 * 保存場所 (problem.yaml などのパス) をたたんだ「場所」の中に出す (段階の画面の
 * ③ 詳しく見るに当たる). 画面の文にパスを出さず, 慣れた人が開いて全体を確認
 * できるようにする. label はたたんだ行に出す名前
 */
export function PlaceDetails({ path, label = '場所' }: { path: string; label?: string }) {
  return (
    <details className="text-xs text-ink-3">
      <summary className="cursor-pointer">{label}</summary>
      <p className="mt-1 font-mono [overflow-wrap:anywhere] text-ink-2">{path}</p>
    </details>
  )
}
