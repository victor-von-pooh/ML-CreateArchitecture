import { beforeEach, describe, expect, it } from 'vitest'
import { MODEL_NAMES_LIMIT, rememberedModelName, rememberModelName } from './projectModelNames'

describe('定義ごとに覚える「models/ の下の名前」', () => {
  beforeEach(() => window.localStorage.clear())

  it('定義の名前ごとに別の名前を覚え, 覚えていない定義は空', () => {
    rememberModelName('cnn', 'cnn_wide')
    rememberModelName('mlp', 'mlp_small')
    expect(rememberedModelName('cnn')).toBe('cnn_wide')
    expect(rememberedModelName('mlp')).toBe('mlp_small')
    expect(rememberedModelName('other')).toBe('')
  })

  it('空の名前で保存すると忘れ, 定義の名前が空なら覚えない', () => {
    rememberModelName('cnn', 'cnn_wide')
    rememberModelName('cnn', '')
    expect(rememberedModelName('cnn')).toBe('')
    rememberModelName('', 'x')
    expect(rememberedModelName('')).toBe('')
  })

  it('上限を超えると, 最後に保存したのが古い定義から忘れる', () => {
    rememberModelName('1', 'first')
    for (let index = 2; index <= MODEL_NAMES_LIMIT; index += 1) {
      rememberModelName(String(index), `name${index}`)
    }
    // 最初の定義を保存し直すと新しい側に移り, 次に古い定義を忘れる
    rememberModelName('1', 'again')
    rememberModelName('extra', 'extra')
    expect(rememberedModelName('1')).toBe('again')
    expect(rememberedModelName('2')).toBe('')
    expect(rememberedModelName('3')).toBe('name3')
  })

  it('壊れた値は空として読む', () => {
    window.localStorage.setItem('ml-createarchitecture:project-model-names', '{broken')
    expect(rememberedModelName('cnn')).toBe('')
    window.localStorage.setItem('ml-createarchitecture:project-model-names', '{"cnn":"x"}')
    expect(rememberedModelName('cnn')).toBe('')
  })
})
