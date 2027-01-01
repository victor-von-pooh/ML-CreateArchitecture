import { Button } from '../../components/ui'
import type { UnusedInput } from '../../lib/issues'
import { StepWarning } from './StepWarning'

/** 入力の言い方 (部分モデルの中の入力は, 部分モデルの名前を添える) */
function inputLabel({ name, sub }: UnusedInput): string {
  return sub === null ? name : `sub.${sub} の ${name}`
}

/**
 * 予測に使われない入力があることの注意. データに入力データを足した人が, つなぎ忘れたまま学習して
 * 「足しても良くならない」と答えないように, たたまない所に出す. わざと使わないこともあるので止めない
 */
export function UnusedInputs({
  inputs,
  disabled = false,
  onPick,
}: {
  inputs: UnusedInput[]
  /** 選ぶ操作を止める (保存の間は, ダイアログを閉じないため) */
  disabled?: boolean
  /** 入力を「調整する」のキャンバスで選ぶ */
  onPick: (input: UnusedInput) => void
}) {
  if (inputs.length === 0) return null
  const names = (items: UnusedInput[]) => items.map(inputLabel).join('、')
  const loose = inputs.filter((item) => !item.connected)
  const stopped = inputs.filter((item) => item.connected)
  return (
    <StepWarning
      label="使われていない入力"
      badge="使われていない入力"
      text={`${inputs.map((item) => item.message).join('')}このまま学習すると、${names(inputs)} の値は予測に使われません。`}
    >
      <p className="[overflow-wrap:anywhere]">
        {loose.length > 0 &&
          `${names(loose)} を使うなら、その値を読む部品につなぎます。例えば数の入力なら、部品 op.Concat を置いて今の特徴と並べ、後ろの部品の入力元を op.Concat に替えます。`}
        {stopped.length > 0 &&
          `${names(stopped)} を使うなら、つないだ部品から出力まで、線が続くようにつなぎます。`}
        わざと使わないなら、このままで構いません。
      </p>
      <div className="flex flex-wrap gap-2">
        {inputs.map((item) => (
          <Button
            key={`${item.sub ?? ''}:${item.name}`}
            disabled={disabled}
            onClick={() => onPick(item)}
          >
            {inputLabel(item)} をキャンバスで選ぶ
          </Button>
        ))}
      </div>
    </StepWarning>
  )
}
