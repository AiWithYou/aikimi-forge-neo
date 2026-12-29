# Architecture

## 全体像

Aikimi Forge Neoは、Forge Neo本体へすべてのruntimeを埋め込まず、機能ごとに責務を分けます。

```text
Windows launcher / Docker entrypoint
  -> startup security policy
  -> Forge WebUI and FastAPI
     -> txt2img / img2img (SDXL, Anima 3.8B, Krea2) / Extras
     -> Aikimi tab aliases
        -> Krea2 -> UI Preset krea / keep txt2img or img2img / other tabs -> txt2img
        -> Anima -> UI Preset anima / keep txt2img or img2img / other tabs -> txt2img / matching accordion
     -> Aikimi native tabs
        -> H3 Image (P-H3 Image, MiniMax-H3-Image) / MiniMax H3 video -> local ComfyUI process
        -> Qwen Image 2.1 / FLUX 3 / MOSS Image
        -> Irodori TTS / YuE2 Music / Clef
     -> scoped Aikimi status
     -> Diagnostics and read-only API
  -> managed output and temporary directories
```

## 起動とsecurity policy

`launch.py`と`modules/initialize_util.py`は、modelを読み込む前に起動引数を検証します。`modules/aikimi_security`は、次の共通処理を持ちます。

- loopback既定とremote opt-in
- GradioとAPIの認証file
- APIへ返す設定の公開policy
- log、sysinfo、URL、例外のredaction
- 外部URL画像入力のfetch policy
- Gradioへ公開するpathの限定

`aikimi-launch.ps1`は、用途別profileを明示的な引数へ変換します。`webui-user.bat`は既存更新との互換を保つ入口です。新しい設定はGit管理外の`webui-user.local.bat`へ置きます。

## WebUIとAPI

`webui.py`がGradioとFastAPIを構築し、`modules/api/api.py`が標準APIとAikimi独自routeを登録します。APIの設定変更は`modules/options.py`の型と`restrict_api`を通ります。

Gradio UI callbackは、`api_name`と`api_visibility`をどちらも指定していない場合に限りprivateとして登録します。明示した`api_name`と`api_visibility="public"`は公開contractを維持します。この既定値は意図しないGradio API surfaceを減らすためのもので、remote modeの認証境界を置き換えません。

component constructorと通常のcallbackが返す`visible=False`は、lazyな既定動作を維持します。mounted hiddenは、DOM上の内部状態を必要とする`settings_json`とInputAccordion、MiniMax H3のmedia group、HyperWeaveのcustom size control、ControlNetのadvanced controlだけへ明示します。通常componentをすべて初期mountする方式には戻しません。

`modules/gradio_frontend_compat.py`は、固定したGradio 6.17.3のTabs reactive stormを避ける限定patchです。version、asset filename、元と置換後のSHA-256、三つの対象snippetを起動前に検証し、完全一致した場合だけ対象assetのexact routeを登録します。site-packagesと他のGradio assetは変更しません。

`modules/aikimi_diagnostics.py`はDiagnostics UIを構築し、次のread-only APIからJSONを返します。

```text
/aikimi/api/v1/health
/aikimi/api/v1/status
/aikimi/api/v1/capabilities
```

通常の WebUI 起動でもこの3つの API を利用できます。各ルートは共通の認証処理を使います。healthは最小情報、statusとcapabilitiesはredaction済みの状態だけを返します。

ワークスペース API の基底パスは `/aikimi/api/v1` です。WebUI の通常起動でも利用できます。変更操作の Content-Type は `application/json` を指定します。

| メソッド | パス | 用途 |
| --- | --- | --- |
| GET | `/gallery` | `studio`、`media`、`query`、`favorites`、`order` で絞り込み、`offset` と `limit`（1〜100）でページを取得 |
| GET | `/gallery/media` | 一覧で取得した `id` の画像・動画・音声を取得。単一のバイト範囲を `Range` で指定すると 206、範囲外は 416。`If-None-Match` が ETag と一致すると 304 |
| GET | `/gallery/thumbnail` | 画像の `id` を指定して長辺最大384 px の WebP を取得。透過は維持し、埋め込み情報は除外。入力は4,000万画素まで |
| POST | `/gallery/favorite`、`/gallery/quarantine` | 相対 ID でお気に入りの登録・解除、作品の隔離 |
| GET / POST | `/prompt-library` | テンプレートの一覧・保存。同じ ID の保存で更新 |
| DELETE | `/prompt-library/{entry_id}` | 指定したテンプレートを削除 |
| POST | `/prompt-library/expand` | `text` と任意の `seed` を渡し、展開したプロンプトと使用した Seed を取得 |
| GET | `/models/summary` | スタジオの準備状態、管理フォルダーの Checkpoint・LoRA 件数と容量 |
| POST | `/gpu/release` | GPU が待機中なら常駐モデルを解放 |

## Aikimi UIとStatus

`extensions-builtin/aikimi-ui`は、Aikimi固有の小型ナビゲーション、ちびあいきみ、status用CSSを所有します。AikimiナビゲーションはGradioのタブ列へbuttonを挿入せず、`#tabs`直前の独立した1行として配置します。Forge由来の上部タブ、Quick Settings、`txt2img`、`img2img`、`Extras`、`Settings`は維持します。専用の画像Studioを開いている間はForge側のtxt2img／img2imgボタンを隠し、そのStudio内で切り替えます。FLUX 3では用途のないCheckpoint・VAEのQuick Settingsも隠します。

画像生成はモデルごとの能力に合わせた[共通画面](image-workspace.md)を使用します。設定パネルの開閉は機能の有効・無効と独立し、元のコンポーネント・実行サービスを使います。Forge共通画面はSDXL、Anima 3.8B、Krea2を扱います。

`aikimi_tabs.js`は`window.AikimiTabs`と`aikimi:feature-tab-change`を公開します。feature keyとcapabilities APIは、`krea2`、`anima38`、`minimax_h3`の識別子を共用します。Krea2はUI Presetの`krea`を選択し、現在のForgeタブが`txt2img`または`img2img`ならそのタブを維持するaliasです。別のタブから開いた場合は`txt2img`へ移動し、`Krea2 2-Stage Upscale`は自動選択しません。AnimaはUI Presetの`anima`を選択し、現在のForgeタブが`txt2img`または`img2img`ならそのタブを維持するaliasです。別のタブから開いた場合は`txt2img`へ移動し、選択したタブの`Anima 3.8B`設定欄を展開します。生成設定、queue、model状態を別のUI stateへ複製しません。

`modules/aikimi_status.py`が生成状態、queue、VRAM、model読込状態を要約し、`aikimiStatus.js`がactiveなAikimi操作領域の先頭へ一つのstatus要素をinline表示します。通常のForgeタブへ移動すると表示とstatus pollingを停止します。従来の全画面共通ヘッダーと固定オーバーレイは使用しません。技術logは残したまま、キャラクター向けmessageと詳細情報を分離しています。

assetは`assets/aikimi`から読みます。assetの読込失敗はUI全体の起動を止めません。animationを無効にした場合やreduced motion環境では、still assetを使います。UI再読込後もevent listenerとstatus要素を重複させず、keyboardとARIAの操作契約を維持します。

## Anima 3.8B

`extensions-builtin/anima-3-8b`は、通常のForge `txt2img`と`img2img`へQwen3.5 conditioningを追加するbuilt-in extensionです。v1.1では、checkpointに内包されたSemantic Connector v2がdenoiseの各stepで動作します。実装上は、52層checkpointの検査、encoder、connector、旧v1 adapter、UI callbackを別の責務として分離しています。

`modules_forge/anima_lora.py`は、28層、40層、52層のLoRA layoutを検査し、安全に特定できる完全なcoverageだけを変換します。sparseまたは曖昧なLoRAは自動変換しません。

INT8 ConvRot変換では、`tools/convert_anima38_int8_convrot.py`から共通streaming converterを呼び、v1.1のSemantic Connector v2をBF16のまま保持します。出力先は一時ファイルであり、tensor layoutとmetadataの検証を通過した場合だけ正式名へ移す設計です。

## MiniMax H3

MiniMax H3 Studioは、Aikimi Forge NeoへComfyUI runtime全体を組み込みません。

```text
extensions-builtin/minimax-h3-studio
  -> modules_forge/minimax_h3_bridge.py
     -> loopback ComfyUI runtime
```

bridgeは、runtime path、process identity、ComfyUI revision、必要node、model一覧を検査します。Forgeが起動したprocessだけを再起動し、外部launcherが所有するprocessを自動停止しません。

H3動画とP-H3 Imageは固定版の実行環境を共有します。生成方式と必要なモデル・ノードは別々に確認します。MOSS Imageは独立した実行環境と固定版を使います。

## FLUX 3 Image Klein

`extensions-builtin/flux3-klein-studio`から`modules_forge/flux3_klein/service.py`へ生成を渡し、共通GPU使用権の下でresident workerを実行します。専用のPythonと固定ComfyUI checkoutを使い、ComfyUI HTTPサーバーは起動しません。

参照画像は受付時に画素を保存し、順序とハッシュを保持します。PUP・テキストエンコーダー・VAE・生成本体を必要な段階で読み込み、使わないモデルをGPUから退避します。PUPは標準OFFの別途導入です。FP32 VAEは空きメモリに応じて分割処理し、保存前に数値と生成条件を検証します。中断・失敗時はworkerの終了を確認してからGPU使用権を返します。[使い方と制限](flux3-klein.md)

## MOSS-Image-SFT

`extensions-builtin/moss-image-studio`は`modules_forge/moss_image`へ生成を渡します。専用Pythonと固定ComfyUIの標準MOSS対応をresident workerから使用し、HTTPサーバーは起動しません。テキストエンコーダーとDiTを段階的に読み込み、共有GPU使用権で他エンジンとの重複を防ぎます。

`tools/setup_moss_image.py`は選択した形式のファイルを固定リビジョンとSHA-256で検証します。既定は本体・テキストともINT8で、W4A8テキストとBF16も選択できます。VAEはFP32を保持します。互換LoRAは元の量子化ファイルを変更せずモデルのcloneへ適用し、全対象の形状・登録を確認します。PNG内にモデル・量子化元・LoRAの識別と生成条件を保存します。中断時はworkerの終了を確認してからGPU使用権を返します。[使い方と制限](moss-image.md)

テキストの計算精度は、読み込んだComfyUIテキストモデルが宣言するdtypeから記録します。保存形式と計算精度、出力されたテキスト特徴の精度はそれぞれ分けて保存します。
配布ファイルの`language_model.*`形式は、量子化情報を保持したまま標準ローダーの`model.language_model.*`へ揃えます。Qwen3.5-9BとMOSSのトークナイザーを確認し、別のエンコーダーへフォールバックしません。

## Ming Image 0.2 Studio

専用の Python 3.13 プロセスで ComfyUI のモデルと編集ノードを直接読み込みます。常駐ワーカーは選択した DiT、テキストエンコーダー、VAE をジョブ間で再利用し、Forge の GPU 解放操作で終了します。参照画像の順序、内容のハッシュ、シードと生成条件をジョブごとに保存します。[使い方と制限](ming-image.md)

## model setup

`tools/aikimi_setup.py` のインストーラーは標準ライブラリで動作し、固定manifest、download、resume、size、SHA-256、path containment、disk preflight、verify、repairを共通化します。Anima conversionだけは、準備済みForge venvとCUDAを使って既存converterを実行します。

既存のKrea2、Anima用batとPowerShell scriptは互換入口として残します。詳しい契約は[model-installation.md](model-installation.md)を参照してください。

## 保存先

- 通常画像はForgeの`output`または`outputs`
- MiniMax H3は`outputs/minimax_h3`
- setup partialは正式ファイルと同じdirectoryの`.part`
- repairで隔離したファイルは`tmp/aikimi-setup/quarantine`

管理対象外の任意pathをcleanup対象へ加えません。model、output、cache、log、secretはGit管理外です。

ギャラリーは `output/` と `outputs/` を読み、作品をデータディレクトリからの相対 ID で参照します。WebUI では設定済みの Gradio セッションまたは API Basic 認証を使い、API 専用起動では API 認証設定に従います。JSON Builder のスタイル一覧にも同じ認証を適用します。お気に入りとプロンプト集は `config_states/aikimi_workspace/` に保存します。ギャラリーは1回にディレクトリエントリーを最大8,192件調べ、その範囲から指定順にページを返します。

Extensions の一覧からインストールするときは、DOM に残した非表示の入力欄とボタンを使います。バックアップ復元は確認後に開始します。
