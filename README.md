# Aikimi Forge Neo

[English](README.en.md) · 日本語

**[v7.1.0](https://github.com/AiWithYou/aikimi-forge-neo/tree/v7.1.0)** · [最新リリース v7.1.0](https://github.com/AiWithYou/aikimi-forge-neo/releases/tag/v7.1.0) · [変更履歴](CHANGELOG.md)

<img src="assets/aikimi/pet.png" alt="ちびあいきみ" width="112" align="right">

**画像の生成・編集、音声付き動画の作成、作曲、画像や文章の評価をひとつのWebUIで扱える、Windows向けのForge Neo派生版です。** モデルの導入や高解像度化、画像の仕上げ機能も備えています。

[セットアップ方法](#セットアップ方法) · [主な機能](#主な機能) · [LoRAの使い方](#手動でダウンロードしたloraを使う) · [更新方法](#更新方法) · [困ったとき](#トラブルシューティング)

## neo ブランチの主な機能

- **作品を探して条件を再利用する**　[ギャラリー](docs/image-workspace.md#ギャラリーで作品を見返す)で画像・動画・音声を検索し、左右キーで作品と生成条件を見比べられます。プロンプト集（Alt+P）では `{朝|夕暮れ}` のような選択肢を残したまま、展開結果を確認して Studio に挿入できます。お気に入りとプロンプト集の保存先はデータディレクトリの `config_states/aikimi_workspace/` です。
- **導入状態と GPU を確認する**　セットアップハブの1〜12番から使いたいモデルを選べます。`aikimi-setup.bat -Status` は導入状態、**Settings → Diagnostics** はモデル件数と容量を表示します。ちびあいきみの詳細では GPU を使用中の Studio を確認し、待機中のモデルを解放できます。
- **用途に合う画面を選ぶ**　Forge 共通画面は SDXL、Anima 3.8B、Krea2 に対応します。専用 Studio は画像用の H3 Image（P-H3 Image／MiniMax-H3-Image）、MOSS Image、Ming Image、Qwen Image 2.1、FLUX 3 と、動画用の MiniMax H3、読み上げ用の Irodori TTS、作曲用の YuE2 Music、評価・仕分け用の Clef の9種類です。
- **生成と仕上げを調整する**　本家 Forge Neo（`6d5aa3bc`）から、Anima の4チャンネル RGBA VAE による透過画像生成、JSON Builder から MOSS Image への転送、LoRA 強度のステップ別制御を取り込みました。SolAttn、DeGrid、Spectrum、対応モデル限定の SLG、X/Y/Z plot の追加軸、プリセットの表示・並べ替え（`--disable-preset`／`--sort-preset`）も使えます。[各機能の操作と対応条件](docs/upstream-sync.md)
- **軽量化した MiniMax H3 動画と REST API を使う**　標準プロファイル（`hybrid_w4`）を7ファイル合計 **33.80 GB**（Hybrid W4A8 本体、Vision 対応 Qwen3-VL W4A8、Lite 入力 VAE＋Sol 出力 VAE、モード別8ステップ Turbo）へ刷新し、条件再利用キャッシュと無音書き出しに対応しました。AI や外部ツールから呼び出せる認証付きの [動画 REST API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api)（`/sdapi/v1/h3-video/`）も利用できます。

## neo ブランチでの改善

- **画面表示と一覧の読み込み**　WebUIの初回表示とタブ切り替えの待ち時間を短縮しました。LoRAやTextual Inversionの一覧を読み込む際の重複処理も減らしました。
- **プリセットとチェックポイント**　プリセットを続けて切り替えると、設定が別のプリセットに保存される問題を修正しました。チェックポイントのカードを1枚だけ更新しても、一覧の並び順は変わりません。
- **Hires.fixとAPI**　Hires.fixで追加モジュールを切り替えると、切り替え後のテキストエンコーダーで生成条件を計算します。txt2img・img2imgのAPIで `"disable_extra_networks": true` を指定すると、直前の生成に使ったLoRAを引き継ぎません。

## セットアップ方法

<a id="quick-start"></a>

### 必要な環境

先に次の環境を用意してください。以下のコマンドはPowerShell 7（`pwsh`）で実行します。

- Windows 11（主な対応環境）
- NVIDIA GPUとCUDA 13.0対応のドライバー
- Git、Python 3.13、PowerShell 7、[uv](https://docs.astral.sh/uv/getting-started/installation/)

必要なGPUメモリと、モデルの保存・変換に使う空き容量はモデルごとに異なります。**YuE2 Musicには別途Python 3.12が必要です。**

### 1. リポジトリをクローンする

`neo` のソースは **ZIPで約13 MiB、展開後は同梱ファイルを含めて約27 MiB** です。Gitの履歴、Python環境、生成モデルには別途空き容量が必要です。

次のコマンドで `neo` の最新コミットだけを取得します。その後は [git pull](#更新方法) で更新できます。既存の環境を更新しても、取得済みのGit履歴は残ります。

```powershell
git clone --depth 1 --branch neo https://github.com/AiWithYou/aikimi-forge-neo.git
cd aikimi-forge-neo
```

ガイドの作例は閲覧時に GitHub から読み込みます。SDXL・Anima・Krea2 のトークナイザーは圧縮して同梱しているため、辞書の読み込みにネット接続は不要です。

<a id="model-setup"></a>

### 2. 使いたいモデルだけ導入する

セットアップハブを開き、表の番号を選びます。モデル本体は別途ダウンロードします。

```powershell
.\aikimi-setup.bat
```

| ハブ番号 | モデル | できること・使う画面 | 個別の導入方法 |
|---:|---|---|---|
| 1 | Krea2 | 画像生成・4K/8K処理。上部 **Krea2** から使用 | — |
| 2 | [Anima 3.8B v1.1](extensions-builtin/anima-3-8b/README.md) | 画像生成。上部 **Anima** から使用 | — |
| 3 | [MiniMax H3](extensions-builtin/minimax-h3-studio/README.md) | **H3 Studio** と [動画API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api) でテキスト・画像・始終点・参照画像から動画を生成。音声は任意。写真1枚からの360°周回にも対応 | **H3 Studio → 実行環境とモデル → 環境とモデルを準備**（Hybrid W4A8・33.80 GB） |
| 4 | [MiniMax-H3-Image](extensions-builtin/minimax-h3-studio/OFFICIAL_IMAGE_GUIDE.md) | 約16 MPの直接生成と最大16枚の入力を使う画像編集 | **H3 Image → MiniMax-H3-Image → 環境とモデルを準備** |
| 5 | [P-H3 Image](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md) | 画像生成・最大8枚の画像を使う編集。**H3 Image** を使用 | 起動後に **P-H3 Image → 準備を開く** |
| 6 | [Qwen Image 2.1](extensions-builtin/qwen-image21-studio/README.md) | 画像生成・編集・透過PNG・拡張。専用画面を使用 | [`aikimi-qwen-image21-setup.bat`](aikimi-qwen-image21-setup.bat) |
| 7 | [FLUX 3 Image Klein](docs/flux3-klein.md) | 蒸留版／Baseの画像生成、最大10枚の参照編集、配置ボックス。PUPは任意の追加機能。**FLUX 3** タブを使用 | [`aikimi-flux3-klein-setup.bat`](aikimi-flux3-klein-setup.bat) |
| 8 | [MOSS-Image-SFT](docs/moss-image.md) | 自然文・タグ・JSONレイアウトから画像生成、Hires.fix、元画像からの再描画、編集用LoRAによる最大3枚の参照入力。**MOSS Image** タブを使用 | [`aikimi-moss-image-setup.bat`](aikimi-moss-image-setup.bat) |
| 9 | [Irodori TTS](docs/irodori-tts.md) | 日本語読み上げ、声の説明によるVoice Design、参照音声からの声の再現。**Irodori TTS** タブを使用 | [`aikimi-irodori-setup.bat`](aikimi-irodori-setup.bat) |
| 10 | [YuE2 Music](extensions-builtin/yue2-studio/README.md) | 作曲・ABC楽譜編集。**YuE2 Music** タブを使用 | [`aikimi-yue2-setup.bat`](aikimi-yue2-setup.bat) → **1：公式Python** |
| 11 | [Clef / Clef-Flash](extensions-builtin/clef-studio/README.md) | 画像・文章・JSONの評価と画像の仕分け。上部 **Clef** で判断項目ごとの確率を確認 | [`aikimi-clef-setup.bat`](aikimi-clef-setup.bat) |
| 12 | [Ming Image 0.2 Studio](docs/ming-image.md) | 透過PNGの生成と最大8枚の参照画像を使った編集。VRAM 24 GBは `vram24g_hq`、16 GBは `vram16g_hq` を使用 | [`aikimi-ming-image-setup.bat --profile vram24g_hq`](aikimi-ming-image-setup.bat) |

P-H3の初回セットアップは、WebUIの **H3 Image → P-H3 Image → 準備を開く → 環境とモデルを準備** から行います。標準モデル4ファイルの合計サイズは約29.8 GBです。モデルおよび生成物には地域制限が適用されるため、SNSへ公開する前に利用条件を確認してください。[使い方と利用条件](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md)

### MiniMax H3 動画を Aikimi Forge Neo で使う

Aikimi Forge Neo の **H3 Studio** タブと [動画 REST API](extensions-builtin/minimax-h3-studio/README.md#動画rest-api)（`/sdapi/v1/h3-video/`）で、テキスト（T2V）、開始画像（I2V）、開始・終了の2枚（FLF2V）、1〜9枚の参照画像（Ref2V）から動画を生成できます。

1. セットアップハブ（`.\aikimi-setup.bat`）の3番、または WebUI の **H3 Studio → 実行環境とモデル → 環境とモデルを準備** を実行します（空き容量の目安：実行環境 15 GiB 以上、モデル 33.80 GB）。
2. **H3 Studio** を開き、既定の **864×480・73フレーム（24 fps・約3.04秒）**、プリセット **自動（`auto`）** から試します。
3. 同じプロンプトと画像で Seed を変えて試すときは **条件を再利用** をオンにします。音声トラックが不要な場合は **音声を含める** をオフにします。

| 部品 | 標準構成（`hybrid_w4`） | サイズ |
|---|---|---:|
| 動画本体（DiT） | Hybrid W4A8（境界25・FL2VA／Ref2VA 兼用） | 12.54 GB |
| テキストエンコーダー | Qwen3-VL 32B W4A8 g16（Vision 層保持） | 16.48 GB |
| 映像 VAE | LightVAE Lite INT8（入力）＋ Sol VAE INT8（出力） | 1.04 GB ＋ 1.99 GB |
| 音声 VAE | Audio VAE FP32 | 0.61 GB |
| 8ステップ Turbo LoRA | FL Turbo v1.2（T2V／I2V／FLF2V）＋ Ref Turbo Fusion r32（Ref2V） | 0.34 GB ＋ 0.82 GB |
| **合計** | **7ファイル（ComfyUI `9d14e332`・comfy-kitchen `0.2.45`）** | **33.80 GB** |

- `auto` プリセットは、開始・終了の2枚を指定する `flf2v` では全8ステップ評価（`quality`）、それ以外は変化の小さい区間を省略する `fast`（実評価5〜6回）を自動で選びます。
- 始終点の忠実度や複数参照で公式のモード別 INT8 本体を使いたい場合は、`python tools/setup_minimax_h3.py --model-profile official_int8` で追加できます。[高速化とモデル構成の詳細](docs/minimax-h3-acceleration.md)
- モデルと生成物には [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) が適用されます（EU・英国・米国・韓国は対象地域から除外）。[Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) はコードが Apache-2.0、重みが MiniMax H3 の条件です。

### MiniMax-H3-Image の参照編集作例

同じ参照画像1枚を使い、光・構図・画材をそれぞれ変更しました。RTX 3090、INT8本体、Euler / simple、6ステップ、CFG 1で生成しています。

| 夜景化 | 縦長への再構成 | 水彩風 |
| --- | --- | --- |
| [![夜景化](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/night.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/night.webp) | [![縦長への再構成](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/portrait.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/portrait.webp) | [![水彩風](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/watercolor.webp)](https://raw.githubusercontent.com/AiWithYou/aikimi-forge-neo/4aed440915698e4790553626740be56331e4977e/docs/assets/minimax-h3-image/watercolor.webp) |

### Ming Image 0.2 を Aikimi Forge Neo で使う

Aikimi Forge Neo の **Ming Image** タブで、Ming Image 0.2 Design による画像生成、最大8枚の参照画像を使った編集、透過 PNG の保存ができます。

1. VRAM に合うモデルを導入します（`.\aikimi-setup.bat` の12番、または下表の導入コマンド）。タブ内の **モデルを準備** ボタンからも導入できます。
2. WebUI を起動し、上部の **Ming Image** タブを開きます。
3. **モデルプロファイル** で「24GB 高画質 (Aikimi HQ)」（`vram24g_hq`、既定）か「16GB 省メモリ高画質 (Aikimi HQ)」（`vram16g_hq`）を選び、プロンプトを入力して **生成** を押します。

80 GB 級 GPU 向けの [BF16 原本](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)（約 52.9 GB）を、24 GB / 16 GB の GPU 向けに量子化して [Hugging Face](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant) で公開しています。**GPU の VRAM に合わせて、次のどちらか一方を使います。**

| GPU の VRAM | 使うモデル | 画像生成本体（DiT） | テキストエンコーダー | VAE | 合計サイズ | 導入コマンド |
|---|---|---|---|---|---:|---|
| **24 GB 以上** | `vram24g_hq` | 8/16 bit・8.98 GB | MoE 5/6 bit・17.50 GB | BF16・0.26 GB | **約 26.7 GB** | `aikimi-ming-image-setup.bat --profile vram24g_hq` |
| **16 GB** | `vram16g_hq` | 8/16 bit・6.50 GB | MoE 3/4 bit・11.45 GB | BF16・0.26 GB | **約 18.2 GB** | `aikimi-ming-image-setup.bat --profile vram16g_hq` |
| 参考：原本 | BF16 | 16 bit・12.3 GB | 16 bit・約 40 GB | BF16・0.25 GB | 約 52.9 GB | — |

<details>
<summary>BF16 原本との比較画像と評価値</summary>

ビット数は層ごとに使い分けた量子化の幅です。埋め込みや最終層など影響の大きい層は BF16 のまま残しています。下の画像は左から BF16 原本、`vram24g_hq`、`vram16g_hq` です（512×512、12ステップ、同一 seed）。

[![Ming Image 0.2 の原本と量子化モデルの比較（表紙デザイン）](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant/resolve/main/comparisons/final_vs_original_0.png)](https://huggingface.co/Aikimi/Ming-Image-0.2-Design-HQ-Quant)

| 評価例 | `vram24g_hq` PSNR / SSIM | `vram16g_hq` PSNR / SSIM |
|---|---|---|
| 表紙デザイン（日本語見出し） | 30.74 dB / 0.984 | 25.06 dB / 0.937 |
| 人物写真 | 21.33 dB / 0.876 | 19.12 dB / 0.783 |
| 透過ステッカー | 29.49 dB / 0.963 | 21.10 dB / 0.867 |
| 参照画像による編集 | 36.61 dB / 0.988 | 29.89 dB / 0.960 |

数値が高いほど原本に近い結果です。`vram24g_hq` は4例とも構図・色・文字配置が原本とほぼ一致し、`vram16g_hq` は細部の質感に差が出ます。[全比較画像と詳細](docs/ming-image.md#原本との比較)

</details>

初回はモデルと必要な実行環境のダウンロード・変換に時間がかかります。Qwenの既定モデルは通常版Q4_K_Mです。

AnimaはGPUでINT8へ変換し、検証成功後にBF16変換元を削除します。残す場合は `.\aikimi-setup.bat -Model anima38 -KeepSource` を実行してください。

BATで準備したモデルの追加や中断後の再開は、WebUIを終了して該当BATを再実行します。P-H3は画面から準備を再実行できます。取得済みのファイルは検証して再利用します。手元の互換モデルを使う場合は[ローカルモデルの使い方](docs/local-models.md)を参照してください。Qwenは標準本体を取得せず、実行環境と共通部品だけを準備できます。

<details>
<summary>モデルの個別取得・コマンド指定・追加設定</summary>

モデルを指定して実行する例です。`-DryRun -NoPause`を付けると、変更せずに実行予定を確認できます。

```powershell
.\aikimi-setup.bat -Model anima38
```

環境を導入済みでモデルだけ取得する場合は、次のBATを使えます。

- Krea2: [download_krea2_int8_convrot_models.bat](download_krea2_int8_convrot_models.bat)
- Anima: [download_anima38_v11_int8_convrot_models.bat](download_anima38_v11_int8_convrot_models.bat)（要GPU）
- MiniMax H3: [download_minimax_h3_models.bat](download_minimax_h3_models.bat) ／ [モード別W4A8（任意）](download_minimax_h3_w4a8_models.bat)

Animaの個別取得・変換には準備済みのNeo環境とNVIDIA GPUが必要です。H3の個別BATは専用実行環境を導入しません。

Qwen公式フルモデル（INT8／W4A8／BF16）は `.\aikimi-qwen-image21-setup.bat --official-full`、任意のプロンプト書き換えは `.\aikimi-qwen-image21-setup.bat --prompt-rewriter-only` で追加します。[Qwenガイド](extensions-builtin/qwen-image21-studio/README.md) · [量子化導入ガイド](docs/w4a8.md) · [モデル導入ガイド](docs/model-installation.md)

[公式Qwen Image 2.1 Turbo](docs/qwen21-official-turbo.md)は `.\aikimi-qwen-image21-setup.bat --official-turbo-only` で追加し、Qwen画面で**公式Turbo · W4A8／INT8／BF16**を選びます。公式Turboは8 steps、Viggle Turboは4 stepsを推奨しますが、Stepsは変更できます。ControlNetの併用や推奨範囲外の強度も設定でき、推奨事項は生成を止めない通知で表示します。

公式Turboの変換済み[INT8](https://huggingface.co/Aikimi/Forge-Neo-Image-2.1-Turbo-INT8)・[W4A8](https://huggingface.co/Aikimi/Forge-Neo-Image-2.1-Turbo-W4A8)はHugging Faceから導入できます。必要な共通部品・対応環境・導入コマンドは[公式Turboガイド](docs/qwen21-official-turbo.md)を参照してください。

</details>

### 3. 起動して生成する

1. `aikimi-launch.bat`をダブルクリックします。普段の起動もこのBATを使います。
2. ログにURLが表示されたら、ブラウザーで [http://127.0.0.1:7861](http://127.0.0.1:7861) を開きます。
3. 使いたい画面を開き、生成条件を設定して生成します。詳しい操作や作例は、上の表のモデル名から確認できます。

通常の`LocalSafe`起動は自分のPC内だけで利用し、LANやインターネットへ自動公開しません。初回起動では本体の必要なライブラリも準備します。

起動時の GPU 確認は本体で行います。モデル読み込み、顔補正、動画処理などのライブラリは使うときに読み込むため、起動後にその機能を初めて使う際に準備時間がかかります。

<a id="起動profile"></a>

<details>
<summary>低VRAM・API・LAN利用などの起動設定</summary>

PowerShellからプロファイルを指定して起動できます。

```powershell
.\aikimi-launch.ps1 -Profile LowVRAM
```

| プロファイル | 用途 |
|---|---|
| `LocalSafe` | 通常利用（WebUI+API、PC内限定） |
| `LocalAPI` | API専用起動（PC内限定） |
| `LowVRAM` | 低GPUメモリ環境向け |
| `RTX3090Recommended` | RTX 3090向け |
| `Development` | 開発・UI確認用 |
| `LANAuthenticated` | LAN内別端末からの認証付き利用 |

LAN利用では、Git管理外の`secrets/gradio-auth.txt`と`secrets/api-auth.txt`に、各行を`username:password`形式で記述します。インターネットへ公開する場合はTLSとファイアウォールも必要です。[接続と認証の設定](docs/security-model.md)

`webui-user.bat`を使う場合の個人設定は、次のファイルを作って編集してください。

```powershell
Copy-Item .\webui-user.example.bat .\webui-user.local.bat
```

</details>

## 主な機能

### 画像の編集・拡張・仕上げ

| 目的 | 機能・参照ガイド |
|---|---|
| 周囲の描き足し | [Qwen Outpaint](extensions-builtin/qwen-image21-studio/README.md#outpaint補助)。辺や角をドラッグして範囲を指定。境界幅0では元画像の全画素を保持します |
| マスク・制御画像編集 | [Qwen Image 2.1](extensions-builtin/qwen-image21-studio/README.md)（囲み注釈、マスク、Fun ControlNet） |
| 4K／8K再作画 | [HyperWeave](extensions-builtin/hyperweave/README.md)。細部はモデルが推定するため変化します。一部は実験機能です |
| 粒状感抑制 | Extras → [Grain Cleaner](docs/grain-cleaner.md)（追加モデル不要・CPU処理） |
| 背景透過PNG化 | Extras → [背景除去](docs/background-removal.md)（単画像・バッチ対応） |
| 明るさ・色むら補正 | ExtrasのColor Flatten・色むら確認、生成時の[CD Tuner](docs/cd-tuner-negpip.md) |

### 普段の操作

- Forgeの`txt2img`・`img2img`・Extrasを使えます。上部のモデルボタンから画像生成の系列を選び、共通の配置で生成・編集できます。LoRAやControlNetなどは上部ボタンで開閉します。[画像生成の共通画面](docs/image-workspace.md)
- **GPU・モデル保持** で「連続生成を優先」を選ぶと、次の生成までモデルを保持します。手動解放もできます。[モデル保持の使い方](docs/model-retention.md)
- **ちびあいきみ** をクリックすると進行状況や順番待ちを確認できます。ドラッグで移動し、上部のメニューで表示を切り替えられます。

<a id="手動でダウンロードしたloraを使う"></a>

### 手元のLoRAを使う

同じ系列を追加学習したモデル本体（Full FT）も選べます。画像生成ではForgeの共通画面、P-H3 Image、MOSS Image、Qwen Image 2.1、FLUX 3に対応しています。H3動画、Clef、Irodori TTS、YuE2でも互換の本体を選べます。LoRAはモデル本体に重ねて使う追加データです。通常版・INT8・W4A8など、選べる保存形式や必要な共通部品は系列ごとに異なります。[モデル・LoRAの配置と対応形式](docs/local-models.md)

対応LoRAを下記フォルダーに配置します。画面によっては選択欄へのフルパス入力も使えます。

| 画面 | 本体フォルダー内の保存先 | 適用方法 |
|---|---|---|
| Forge `txt2img` / `img2img` | `models/Lora/` | **LoRAを組み合わせる** で選択、または `<lora:名前:0.8>` |
| P-H3 Image | `models/MiniMax-H3/loras/` | **LoRA → 一覧を更新 → 選択**。共有モデル保存先を変更した場合はその中の `loras/` を使用 |
| Qwen Image 2.1 | `models/Qwen-Image-2.1/loras/` | **LoRA → 一覧更新 → 複数選択** |

強度は−2〜2で指定します。0は無効、×は選択解除です。同じLoRAを選択欄とプロンプトの両方へ指定しないでください。モデルの世代や形式が異なると使えません。[対応形式と外部モデルの指定方法](docs/local-models.md) · [Qwen追加LoRAガイド](extensions-builtin/qwen-image21-studio/README.md#追加lora)

Qwenの画風・色・照明の編集で構図を保ちたい場合は、[Consistency LoRA](docs/qwen21-consistency-lora.md)をLoRA欄から準備できます。通常版1500を取得し、既存の選択と強度を保って追加します。新しいポーズへの変更を抑える場合があります。

手元のQwen Image 2.1用GGUFやINT8 ConvRot本体は、**チェックポイント**から選択できます。配置・対応形式・共通部品は[ローカルモデルの使い方](docs/local-models.md)を参照してください。

<details>
<summary>タグ入力補助・高速化・詳細設定</summary>

Danbooruタグなどの入力候補を使う場合は[Tag Autocomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete)を追加し、Neoを再起動します。先頭候補はTab、矢印キーで選んだ候補はEnterで確定できます。

```powershell
git clone https://github.com/DominikDoom/a1111-sd-webui-tagcomplete.git extensions/tag-autocomplete
```

- **Qwen拡張**: [Qwen Fun Acc（4-step）](docs/assets/qwen-image21-fun-acc/README.md) · [Fun ControlNet](docs/assets/qwen-image21-fun-controlnet/README.md)
- **MiniMax H3詳細**: [360°周回](docs/minimax-h3-orbit-lora.md) · [長尺生成](extensions-builtin/minimax-h3-studio/README.md#長尺生成) · [高速化](docs/minimax-h3-acceleration.md) · [CLIPキャッシュ](docs/minimax-h3-clipcache.md) · [ControlNet](docs/minimax-h3-fun-control.md)
- **量子化比較**: [INT8／W4A8量子化](docs/w4a8.md)
- **H3 Image（静止画）**：[MiniMax-H3-Imageガイド](extensions-builtin/minimax-h3-studio/OFFICIAL_IMAGE_GUIDE.md)で約16 MPの直接生成と最大16枚の入力を使う編集を案内しています。[P-H3 Imageガイド](extensions-builtin/minimax-h3-studio/P_H3_IMAGE_GUIDE.md)で画像生成と最大8枚を使う編集を案内しています。

</details>

<a id="update"></a>

## 更新方法

WebUIを終了し、本体フォルダーでPowerShellを開いて次のコマンドを実行します。

```powershell
git switch neo
git pull --ff-only origin neo
```

古い取得元を使っている場合は、先に一度だけ `git remote set-url origin https://github.com/AiWithYou/aikimi-forge-neo.git` を実行してください。

**2026-09-24より前のQwen環境から更新する場合**は、起動前に該当するコマンドを実行して専用環境を更新します。モデルの再取得は不要です。

```powershell
# Qwen Image 2.1導入済み環境
.\aikimi-qwen-image21-setup.bat --runtime-only
```

必要な更新が終わったら`aikimi-launch.bat`で起動します。本体の依存環境は起動時に準備します。`TORCH_COMMAND`や`TORCH_INDEX_URL`を指定している場合は、その設定が優先されます。個別の注意事項は[変更履歴](CHANGELOG.md)を参照してください。

v3.6.0より前の開発版でClefを導入した場合は、WebUIを終了して`.\aikimi-clef-setup.bat --runtime-only`を実行し、専用環境を更新してください。取得済みの量子化モデルをそのまま使えます。

v4.9.0でMOSS Imageを導入した場合は、使用中の保存形式を指定してセットアップを一度実行し、ファイルの検証情報を更新してください。既定のINT8構成は`.\aikimi-moss-image-setup.bat`です。取得済みの同じ重みは検証して再利用します。BF16やW4A8を使用している場合は、[保存形式の指定方法](docs/moss-image.md#導入)を参照してください。

既存の MiniMax H3 環境（H3 Image との共有環境を含む）から今回の動画構成へ更新する場合は、WebUI を終了して `.\aikimi-setup.bat` の3番、または **H3 Studio → 実行環境とモデル → 環境とモデルを準備** を実行してください。新しい専用環境（`repositories/minimax-h3-9d14e332/ComfyUI`）と標準モデル（33.80 GB）を準備し、音声 VAE など一致する既存ファイルは検証して再利用します。

<a id="troubleshooting"></a>

## トラブルシューティング

起動できない、モデルを読み込めない、GPUメモリが足りない場合は[トラブルシューティング](docs/troubleshooting.md)を参照してください。Settingsの **Diagnostics** から環境状態を確認できます。

通常のtxt2img／img2imgでは、Settings → Optimizationsの **Batch Cond/Uncond** をOFFにすると、画像枚数を保ったまま正・負の条件を順に処理します。初期値はONです。

ログや生成条件を共有する前に、パスワード、個人用のフォルダーパス、プロンプトが含まれていないか確認してください。

<a id="forge-neoとの違い"></a>

<details>
<summary>Forge Neoとの違い・開発資料</summary>

[Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) を基盤とし、各モデルStudio・セットアップ支援・仕上げ機能・UIナビゲーションを追加しています。

Krea2・Animaの基本対応や量子化モデルの読み込みはForgeから引き継いでいます。既定ブランチは `neo` です。v7.0.0 では同期基準 `6d5aa3bc0c9316a0764a4b61ea76835fb4d82fb1` から必要な機能を選んで取り込みました。[上流との同期](docs/upstream-sync.md)

<a id="documentation"></a>
<a id="test"></a>

- [開発環境・テスト手順](CONTRIBUTING.md)
- [アーキテクチャ](docs/architecture.md)
- [API・セキュリティモデル](docs/security-model.md)
- [セキュリティ問題の報告](SECURITY.md)
- [リリース確認項目](docs/release-checklist.md)

</details>

<a id="licenseと配布条件"></a>

## ライセンスと利用条件

コードのライセンスは[AGPL-3.0](LICENSE)です。モデル・VAE・テキストエンコーダー・LoRA・素材の利用条件は各配布元で確認してください。モデルやComfyUIは各開発元の成果です。出典と個別の条件は各機能ガイドと[Third-party notices](THIRD_PARTY_NOTICES.md)に記載しています。
