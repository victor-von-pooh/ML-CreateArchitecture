# ML-CreateArchitecture

[ML-ModelControl](https://github.com/victor-von-pooh/ML-ModelControl) の部品を GUI 上で並べてつなぎ, PyTorch のモデルを組み立てるローカルの Web アプリ.

「機械学習を全て GUI 上で行う」取り組みのうち, 「モデルの作成・選定」の段階を担う画面. 作った定義 (YAML) は ML-ModelControl でそのまま `nn.Module` に変換でき, ML-Found で学習できる.

![VAE のテンプレート: エンコーダーの出力を平均と対数分散に分け, 再パラメータ化のノード z を選んだ画面. 右の詳細には, 入力と出力の形, ポートの説明 (平均, 対数分散), 引数, パラメータの状態が出る](docs/images/vae.png)

<table>
  <tr>
    <td><img src="docs/images/cnn.png" alt="CNN の例: 畳み込みのノードを選ぶと, 入力と出力の形, パラメータ数, 引数のフォーム (説明と範囲付き) が出る"></td>
    <td><img src="docs/images/open.png" alt="開く: 保存した定義, 同梱の例, 役割ごとのテンプレートが並ぶ. テンプレートの説明には学習の step で行うことも書いてある"></td>
  </tr>
  <tr>
    <td>CNN の例. ノードごとに, 推定した出力の形が出る. 引数は右の詳細のフォームで決める (説明と範囲付き)</td>
    <td>「開く」の一覧. 並ぶものは, 保存した定義, 同梱の例 (CNN, LSTM, Transformer, GCN, BERT など), 役割ごとのテンプレート (VAE, GAN, 拡散, 対照学習, 2 タワーモデル, 方策と価値, 異常の検知, 効果を見積もる, 価格の最適化, 需要の予測と発注)</td>
  </tr>
  <tr>
    <td><img src="docs/images/error.png" alt="形のエラー: 全結合の in_features が前のノードの出力と合わないため, PyTorch のエラーと直し方が出る"></td>
    <td><img src="docs/images/param_state.png" alt="パラメータの状態: 凍結, 外部の重みのファイル, キーの付け替えを欄に書き, 読み込んだ重みの数を確認する"></td>
  </tr>
  <tr>
    <td>形のエラー. 実際に入ってきた値の形と, どの引数をどう直せばよいかが出る</td>
    <td>パラメータの状態. 凍結, ゼロ初期化, 外部の重み (キーの付け替え付き) を設定する. 「重みを読んで確認する」を押すと, 重みの数が状態ごと (読み込み済み / 形の不一致 / ファイルに無い / 未使用) に出る</td>
  </tr>
  <tr>
    <td><img src="docs/images/dataset.png" alt="データセットと学習のプロジェクト: 問題を選ぶと, データセットから入力と出力が作られ, 学習のプロジェクトの保存先が決まる"></td>
    <td><img src="docs/images/run_copy.png" alt="学習の実験の定義のコピー: 学習のプロジェクトから実験を探し, その学習に使った定義のコピーを開く"></td>
  </tr>
  <tr>
    <td>データセットと学習のプロジェクト. 問題の設定の段階で作った問題を選ぶと, 学習のプロジェクトの保存先が入る. 入力と出力は, データの分析の段階で書き出したデータセットから作る</td>
    <td>学習の実験の定義のコピー. 学習のプロジェクトから実験 (ML-Found) を探し, その学習に使った定義を開いて手直しの元にする</td>
  </tr>
</table>

画面の例で開いたものは次の 3 つ. ML-ModelControl に同梱の例 (`vae`, `cnn_classifier`), 全結合の層を 1 つだけ置いた定義 (外部の重みは小さな見本のファイル), e2e テストの見本 (3 クラスの分類のデータセット, 学習のプロジェクト, 問題の設定, 実験). どれも外部のライブラリを入れずに (`make setup` のまま) 起動して撮った. 作業フォルダの場所は `~` で示す.

## できること

- **組み立てる**: 部品を一覧から選んで置き, 線でつなぎ, 引数をフォームで決める. 部品には, `nn.Linear` のような層, 足し算や連結のような演算, PyTorch Geometric, Hugging Face, torchvision, timm などのモデルがある. 保存した定義を 1 つの部品として重ねて使える. 別の部品を引数に取るクラス (`nn.TransformerEncoder` の `encoder_layer` など) では, 引数に入れる部品も書ける
- **確認する**: 編集するたびに定義を確認し, ノードごとの出力の形とパラメータ数を推定する. エラーには理由と直し方が付く. つなぎ忘れなどで予測に使われない入力があれば, 学習へ進む前に知らせ, つなぎ方を示す. 学習済みの重みを読む部品では, ライセンス, 商用で使えるか, 重みの大きさを確認できる
- **例とテンプレートから始める**: 同梱の例や, 役割ごとのテンプレートから始められる
- **前の問題のモデルから始める**: ML-Studio で次の問題を作ると, 前の問題で選んだモデルの定義を引き継ぐ. 入力と出力の大きさを今の問題のデータセットに合わせ, それでもモデルの中に合わない所が残れば場所を示す. 直すかテンプレートから始めるかを選べる. 問題の種類, 目的変数, 作り方のどれかが変わったときや, 選んだモデルの実験をたどれないときは引き継がず, 理由を画面に出す. 段に分けた問題と学習の設定は引き継がない
- **パラメータの状態**: 凍結, 評価モードの固定, ゼロ初期化, 重みの共有, 外部の重みの読み込みを設定する
- **自作の部品**: 研究で書いた `nn.Module` を部品の一覧に加える. 読み込み方は「導入と起動」にある
- **データセットと学習のプロジェクトにつなぐ**: データの分析の段階で書き出したデータセットから, 入力の名前と形, 出力の大きさを入れる. 問題の設定の段階で公開のモデルと層を選んでいれば, 開いたテンプレートにそのモデルと層を入れ, 後ろの部品の幅も合わせる. 今の定義が選んだものと違う間は, 違いを知らせる. 定義は, 問題の設定の段階で書き出した学習のプロジェクトに保存する. 保存先は, 学習のスクリプトが読む場所か, `models/` の下の名前 (学習・評価の段階で比べるモデルの候補) のどちらか. 学習の実験に残った定義のコピーを開いて手直しすることもできる
- **一緒に学ぶモデルを 1 つずつ直す**: 生成する側と見分ける側のように, 1 つの課題で 2 つ以上のモデルを学ぶときは, 直すモデルを選んで開き, そのモデルの定義の場所に保存する
- **書き出す**: 定義の YAML と, 同じ計算をする Python のコードをコピーかダウンロードできる. Python のコードは ML-ModelControl を入れていない環境でも動く
- そのほか: 元に戻す・やり直す, 整列, 下書き, キーボードでの操作, ライトとダークの表示

## 使い方

### 必要なもの

- [uv](https://docs.astral.sh/uv/) 0.13.10 以上 (Python 3.11 以上が必要. uv が用意する). ML-ModelControl が依存する PyTorch も入るので, 最初の `make setup` には時間がかかる
- Node.js 24 以上と [pnpm](https://pnpm.io/) 11 以上 (`corepack enable` で `package.json` のバージョンが入る)

### 導入と起動

```bash
git clone --recursive https://github.com/victor-von-pooh/ML-CreateArchitecture.git
cd ML-CreateArchitecture
make setup   # submodule と, Python と Node.js の依存を入れる (ML-EDA, ML-Quest, pyarrow も入る. 前の 2 つはデータセットと学習のプロジェクトにつなぐため, pyarrow は parquet の表を読むため)
make serve   # 画面をビルドして http://127.0.0.1:8766 で起動 (使う間は端末を開いたままにする. Ctrl+C で止める)
```

起動すると, 画面のビルドのログの後に `ML-CreateArchitecture を開く: http://127.0.0.1:8766/api/auth?token=...` の行が出る. その URL をブラウザで開く (トークンは起動ごとに変わる). 毎回同じトークンを使う場合は, 環境変数 `ML_CREATEARCHITECTURE_TOKEN` で指定する. ポートは `make serve PORT=8800` のように変えられる. 問題の一覧は, ML-Pathfinder の保存場所 `~/.ml-pathfinder/` から読む. この場所は, ML-Pathfinder と同じ環境変数 `ML_PATHFINDER_HOME` で変えられる.

自作の部品を使うときは, 部品を宣言したモジュールの名前を環境変数 `ML_CREATEARCHITECTURE_MODULES` に `,` で区切って書いて起動する. モジュールを置いたディレクトリは, 環境変数 `PYTHONPATH` に足して, バックエンドの Python から import できるようにする. `make serve` は `backend` のディレクトリで起動するので, `PYTHONPATH` は絶対パスで書く. バックエンドの環境にパッケージとして入れると, `make setup` のたびに消える. 読めないモジュールがあると起動しない. モジュールを直したら起動し直す. 部品の書き方は [ML-ModelControl の README](https://github.com/victor-von-pooh/ML-ModelControl#readme) にある.

外部のライブラリの部品を使う場合は, `make setup` に `EXTRAS` を付けて, そのライブラリをバックエンドに入れる. 入れていないライブラリの部品には, 一覧に「使えない」と理由が出る. 全て入れると数 GB になり, 時間がかかる. `EXTRAS` を付けると既定の `project` が置き換わるので, `project` も一緒に書く. `EXTRAS` から外したライブラリは, `make setup` をやり直すとアンインストールされる.

```bash
make setup EXTRAS="project all"                       # 全て
make setup EXTRAS="project torchvision timm"          # 一部だけ
```

`EXTRAS` に書ける名前は次の通り: `project` (ML-EDA, ML-Quest, pyarrow. 既定), `geometric` (PyTorch Geometric), `huggingface`, `diffusers` (Hugging Face の diffusers), `torchvision`, `timm`, `torchaudio`, `einops`, `kornia`, `monai`, `smp` (segmentation_models_pytorch), `all` (外部のライブラリの全て).

Hugging Face で利用の申請が必要な重み (申請制の重み) を読むときは, 申請が承認されたアカウントのトークンを環境変数 `HF_TOKEN` に設定してから起動する.

保存した定義は `~/.ml-createarchitecture/models/<名前>.yaml` に置かれる (保存場所は環境変数 `ML_CREATEARCHITECTURE_HOME` で変えられる). 前の問題から引き継ぐ定義の写しは同じ場所の `carried/` に置かれ, 次の問題を消すと消える. [ML-ModelControl](https://github.com/victor-von-pooh/ML-ModelControl) の `build_model` で `nn.Module` に変換できる.

```python
from pathlib import Path
from ml_modelcontrol import build_model

model = build_model(Path("~/.ml-createarchitecture/models/<名前>.yaml").expanduser())
```

問題の設定の段階で書き出した学習のプロジェクトがある場合は, 定義を学習のプロジェクトに保存できる (上の「データセットと学習のプロジェクトにつなぐ」). 学習のスクリプトで定義からモデルを組み立てる方法は [ML-ModelControl](https://github.com/victor-von-pooh/ML-ModelControl) の README に, 学習のプロジェクトの作り方は [ML-Found](https://github.com/victor-von-pooh/ML-Found) の README にある.

## 開発

```bash
make dev-backend    # API を起動する (変更を自動で読み込み直す. 開く URL を表示する)
make dev-frontend   # 画面を起動する (別の端末で. make dev-backend が表示する http://localhost:5173/api/auth?token=... を開く)
make check          # lint, 型検査, テストを走らせる
make api            # API を変えたときに, 画面の型を作り直す
cd frontend && pnpm exec playwright install chromium   # e2e テストのブラウザを入れる (最初の 1 回だけ)
cd frontend && pnpm e2e   # e2e テスト (アプリを起動し, ブラウザで操作する)
```

`make dev-frontend` で起動する画面のサーバーは, `/api` への要求を Host を変えずに転送する (`frontend/vite.config.ts` の `changeOrigin: false`). バックエンドは Origin と Host が違う書き込みを拒否する. このため, Host を転送先に書き換えると, 画面からの書き込みが全て 403 になる.

README の画面の例 (`docs/images/*.png`) を撮り直す手順は次の通り. まず `cd frontend && pnpm build && bash e2e/serve.sh` で, e2e テストの見本を置いて起動する. 次に, 別の端末で `cd frontend && node e2e/screenshots.ts` を実行する (Chrome を使う).

| ディレクトリ | 内容 |
| --- | --- |
| `backend/` | API (Python, FastAPI). ML-ModelControl の確認, 形の推定, 書き出しの機能を呼び出し, 定義のファイルを保存する |
| `frontend/` | 画面 (TypeScript, React, Vite, React Flow) |
| `ML-ModelControl/` | submodule (モデルの定義のライブラリ) |
| `docs/` | README の画面の例 (`images/`) |

## ライセンス

MIT
