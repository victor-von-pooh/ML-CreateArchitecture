import type { ReactNode } from 'react'

import { Badge } from '../../components/ui'

/** 手順の中の注意 (ラベルと文と, あれば次の操作) */
export function StepWarning({
  label,
  badge,
  text,
  children,
}: {
  /** 読み上げる注意の名前 */
  label: string
  badge: string
  text: string
  children?: ReactNode
}) {
  return (
    <div
      role="note"
      aria-label={label}
      className="space-y-2 rounded-md border border-warning/30 bg-warning/5 px-3 py-2 text-[13px]"
    >
      <Badge tone="warn">{badge}</Badge>
      <p className="[overflow-wrap:anywhere]">{text}</p>
      {children}
    </div>
  )
}
