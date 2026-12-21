import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { AlertTriangle, CheckCircle2, ExternalLink, Loader2 } from 'lucide-react'

import { useApi, type PretrainedInfo } from '../../api/client'
import { ErrorBox } from '../../components/ui'
import { useDebounced } from '../../lib/debounce'
import { formatCount } from '../../lib/format'
import { formatBytes, licenseParams } from '../../lib/license'
import { useLicenseNames } from '../../lib/useNames'

// 分類ごとの色と, 見出しに「警告: 」を付けるか (商用で使えないものはエラー, 分からないものは注意の色).
// 分類の名前は画面に持たず, ML-ModelControl の表 (`/api/names` の licenses) から引く
const STATUS_STYLE: Record<string, { warn: boolean; className: string }> = {
  commercial: { warn: false, className: 'border-accent/30 bg-accent/5' },
  noncommercial: { warn: true, className: 'border-critical/40 bg-critical/5 text-critical-text' },
  unknown: { warn: true, className: 'border-warning/50 bg-warning/10 text-warning-text' },
}

/** 学習済みの重みのライセンス (配布元から読んだもの) と警告. 重みを読む部品のノードの詳細に出す
 * (ノードを選び直したら前のノードの結果を出さないように, 呼ぶ側はノードの名前を key にする) */
export function PretrainedLicense({
  unit,
  params,
  weightsParams,
}: {
  unit: string
  params: Record<string, unknown>
  weightsParams: string[]
}) {
  return (
    <section aria-label="学習済みの重みのライセンス" className="space-y-1 text-xs">
      <h3 className="font-semibold">学習済みの重みのライセンス</h3>
      <PretrainedStatus unit={unit} params={params} weightsParams={weightsParams} />
    </section>
  )
}

/** 引数の値が落ち着いてから配布元の情報を読み, 読んでいる間, エラー, 結果 (compact なら置く前に見る分だけ),
 * 重みを読まないことのどれかを出す (詳細の欄と部品の一覧で使う) */
export function PretrainedStatus({
  unit,
  params,
  weightsParams,
  compact = false,
}: {
  unit: string
  params: Record<string, unknown>
  weightsParams: string[]
  compact?: boolean
}) {
  const api = useApi()
  // 打っている途中のモデルの名前で読みに行かないように, 落ち着いてから聞く
  const current = licenseParams(params, weightsParams)
  const target = useDebounced(current, 600)
  // 落ち着くまでの間は, 前の引数の結果を今の引数の結果として見せない
  const settling = current !== target
  const query = useQuery({
    queryKey: ['pretrained', unit, target],
    queryFn: () =>
      api.pretrained(unit, Object.fromEntries(JSON.parse(target) as [string, unknown][])),
    // バックエンドが結果をキャッシュするので, 画面では選び直しても聞き直さない
    staleTime: 10 * 60 * 1000,
    retry: false,
  })
  return settling || query.isPending ? (
    <p role="status" className="flex items-center gap-1.5 text-ink-3">
      <Loader2 className="size-3.5 animate-spin" aria-hidden />
      配布元からライセンスを読んでいます。
    </p>
  ) : query.isError ? (
    <ErrorBox error={`ライセンスを読めませんでした: ${query.error.message}`} />
  ) : query.data ? (
    <LicenseCard info={query.data} compact={compact} />
  ) : (
    <p className="text-ink-3">今の引数では学習済みの重みを読みません。</p>
  )
}

/** ライセンスの分類 (分類の元が使う人の記載なら印を付ける), 説明, ライセンス, どこから読んだか, 重みの大きさ,
 * パラメータ数, 推論パッケージでの扱い, 表示の義務, 出どころの表記, 微調整したものが引き継ぐこと (値の無いものは出さない).
 * compact は置く前に見る分 (分類, 説明, ライセンス, モデル, 大きさ, パラメータ数, 引き継ぐこと, ページ) だけ */
export function LicenseCard({
  info,
  compact = false,
}: {
  info: PretrainedInfo
  compact?: boolean
}) {
  const licenseNames = useLicenseNames()
  // 知らない分類は分からないものとして出す
  const status = Object.hasOwn(STATUS_STYLE, info.status) ? info.status : 'unknown'
  const style = STATUS_STYLE[status]!
  const name = Object.hasOwn(licenseNames, status) ? licenseNames[status]! : status
  const label = style.warn ? `警告: ${name}` : name
  // 使う人が定義に書いたライセンスによる分類 (配布元の記載による分類と見た目で分ける.
  // 書いていない手元のファイルの重みも basis は user なので, ライセンスがあるものだけ)
  const byUser = info.basis === 'user' && info.licenses.length > 0
  // 読めない大きさ (負の値など) は行ごと出さない
  const size = info.size_bytes == null ? null : formatBytes(info.size_bytes)
  // 短い形では, 説明の頭の「ライセンス: X (分類)。」を出さない (見出しが分類を, 表がライセンスを
  // 出すので重なる). 残りの理由と次にすることだけを出す
  const message = compact ? info.message.replace(/^ライセンス: .*?\)。/, '') : info.message
  // torchvision の url は配布元ではなくモデルの文書のページ (ML-ModelControl の torchvision_info)
  const page = info.library === 'torchvision' ? 'torchvision の文書のページ' : '配布元のページ'
  return (
    <div
      // 結果は控えめに読み上げる (ノードを選ぶたびに割り込まないように)
      role="status"
      className={clsx(
        'space-y-1 rounded-md border p-2',
        style.className,
        byUser && 'border-dashed',
      )}
      data-basis={byUser ? 'user' : 'source'}
    >
      <p className="flex items-start gap-1.5 font-semibold">
        {info.alert ? (
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        ) : (
          <CheckCircle2 className="mt-0.5 size-3.5 shrink-0 text-accent-text" aria-hidden />
        )}
        {label}
        {byUser && (
          <span className="ml-auto shrink-0 rounded border border-dashed border-current px-1 text-[11px] font-normal">
            使う人の記載による
          </span>
        )}
      </p>
      {message && <p className="[overflow-wrap:anywhere]">{message}</p>}
      <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 text-ink-2">
        {/* 読めなかったものは言い切らずに「分からない」 */}
        <dt className="text-ink-3">ライセンス</dt>
        <dd className="font-mono [overflow-wrap:anywhere]">{info.license ?? '分からない'}</dd>
        {!compact && (
          <>
            <dt className="text-ink-3">どこから</dt>
            <dd className="[overflow-wrap:anywhere]">{info.source}</dd>
          </>
        )}
        <dt className="text-ink-3">モデル</dt>
        <dd className="font-mono [overflow-wrap:anywhere]">{info.hub_id ?? info.model}</dd>
        {!compact && info.pinned_revision && (
          <>
            <dt className="text-ink-3">読んだバージョン</dt>
            <dd className="font-mono" title={info.pinned_revision}>
              {info.pinned_revision.slice(0, 12)}
            </dd>
          </>
        )}
        {size && (
          <>
            <dt className="text-ink-3">重みの大きさ</dt>
            <dd title={`${info.size_bytes} バイト`}>{size}</dd>
          </>
        )}
        {info.num_params != null && info.num_params >= 0 && (
          <>
            <dt className="text-ink-3">パラメータ数</dt>
            <dd title={`${info.num_params.toLocaleString()} 個`}>{formatCount(info.num_params)}</dd>
          </>
        )}
        {!compact && (
          <>
            <dt className="text-ink-3">推論パッケージ</dt>
            <dd>
              {info.redistributable
                ? '重みをコピーして固定できる'
                : '重みをコピーせず、出どころの名前とバージョンから読む'}
            </dd>
          </>
        )}
        {!compact && info.attribution && (
          <>
            <dt className="text-ink-3">表示の義務</dt>
            <dd className="[overflow-wrap:anywhere]">{info.attribution}</dd>
          </>
        )}
        {!compact && info.credit && (
          <>
            <dt className="text-ink-3">出どころの表記</dt>
            <dd className="select-all font-mono [overflow-wrap:anywhere]">{info.credit}</dd>
          </>
        )}
      </dl>
      <p className="text-ink-2">微調整したモデルは、元の重みのライセンスを引き継ぎます。</p>
      {info.url && (
        <a
          href={info.url}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-accent-text underline"
        >
          {page}
          <ExternalLink className="size-3" aria-hidden />
          <span className="sr-only">(新しいタブで開く)</span>
        </a>
      )}
    </div>
  )
}
