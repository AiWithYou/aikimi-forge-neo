# MiniMax H3 動画の高速化と条件の再利用

[H3 Studio](../extensions-builtin/minimax-h3-studio/README.md) の初期設定は `auto` です。解像度や出力時間を変えずに、動きの確認と細部の調整を切り替えられます。

| プリセット | Accelerator | サンプリング |
| --- | --- | --- |
| `auto` | 開始と終了を指定する場合は quality、それ以外は fast | 入力に合わせて決定 |
| `fast` | Balanced | 8ステップのうち変化の小さい区間の評価を省略。実評価の目安は5〜6回 |
| `quality` | Reference Cache Only | 8ステップすべてを評価 |

テキスト・開始画像・始終点の生成には FL Turbo と `res_multistep`、参照素材の生成には Ref Turbo と `euler` を使います。各 LoRA の強度は 1.0 で、同時には適用しません。スケジューラーは `simple`、CFG は 1、映像と音声のシフトはそれぞれ 12 と 3 です。Orbit や長尺、追加本体の選択時は専用設定を使用します。Studio の「Turbo オフ・20ステップ」（`standard_20step`）で Turbo と Accelerator を外せます。詳細設定でステップ数を8以外にするか、スケジューラーを変更した場合も Turbo と Accelerator は使いません。

## モデル

標準の `hybrid_w4` は両モード兼用の Hybrid W4A8 本体、画像を扱える W4A8 g16 テキストエンコーダー、入力用の LightVAE Lite INT8 と出力用の Sol INT8、音声 VAE、2種類の Turbo LoRA を使用します。7ファイルの合計は 33.80 GB です。[配布元、固定リビジョン、サイズ、SHA-256](../tools/minimax_h3_runtime_manifest.json) を確認できます。

公式 INT8 のモード別本体は `python tools/setup_minimax_h3.py --model-profile official_int8` で選択できます。既定のセットアップでは取得しません。追加本体や [モード別 W4A8](w4a8.md) の指定は標準の本体より優先されます。モデルと生成物には [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) の条件が適用されます。[Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) はコードが Apache 2.0、重みが MiniMax H3 の条件です。

## 2種類のキャッシュ

- 「条件を再利用」は、プロンプト、モード、画像の内容と順序、寸法、フレーム数、fps、テキストエンコーダーと入力 VAE の SHA-256、前処理の版が一致したときに、文章と画像のエンコード結果を再利用します。Seed を変えても利用できます。映像と音声は毎回生成するため、同じ Seed でも細部が変わる場合があります。専用プロセスの CPU メモリを最大256 MiB使い、古いものから破棄します。破損時は再計算します。標準の動画プロファイルで「条件を再利用」をオフにすると、同じプロンプトでも毎回エンコードします。動画・音声を含む参照、長尺、NegPiP、別途 [CLIPCached](minimax-h3-clipcache.md) を使う場合はこの再利用を行いません。
- Accelerator の Reference Cache は1回の生成内で参照のキーと値を再利用します。ジョブをまたいで参照や残差を引き継ぎません。Balanced と Reference Cache Only はいずれも Sol-Attn・SLA と併用できません。同時に指定した場合は送信前に停止します。標準の Sol VAE デコーダーは併用できます。

## 追加設定

標準では密な Attention と通常の VAEDecode を使います。Sol-Attn と SLA は近似計算を行い、音や細部が変わる場合があります。適用する場合は Turbo と Accelerator をオフにします。Comfy Compiler は画像・動画共通で無効です。専用環境では音声デコードの修正を含む PyAV 19.0.2 以降を使います。

## 追加モデルとノードの導入

追加モデルは H3 のモデル保存先に配置します。共有フォルダーを指定している場合はそのフォルダーを使用してください。画面で項目を選択しても、この項のファイルは取得されません。

- **INT8 ConvRot VAE** は [Kijai 配布版](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/7f5705937cc106963a9dd77c322f7631e3610e89/minimax_h3_video_vae_int8_convrot.safetensors) を `vae/` に配置します。この設定では入出力の両方で同じ VAE を使います。
- **MATLOWAI Fused Turbo** は [配布元のモデル](https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot/blob/e6df16857722fdd9b79f6ed6b63251119202a91f/README.md) を `diffusion_models/minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors` に配置します。用途別の本体を「標準モデル」にして「1. 標準本体の種類」で選択します。4または8ステップをボタンで適用できます。両モードで同じ本体を使います。組み込み済みの LoRA は個別に解除できません。
- **Fast VAE Decode** は [MotionCache](https://github.com/starsFriday/ComfyUI-MiniMax-H3-MotionCache) を H3 専用 ComfyUI の `custom_nodes/ComfyUI-MiniMax-H3-MotionCache` に配置します。Fast VAE を選び「実行環境とモデル → 選択設定で再起動」を押してください。この設定はデコードだけに作用します。タイルのバッチサイズは1〜8で、VRAM 不足時はノードが1で再試行します。標準デコードに戻すときも再起動してください。

## 出力にも LightVAE を使う場合

標準で入力に使う Lite と、出力に使う Sol は標準セットアップに含まれます。追加で出力用に LightVAE Lite（INT8／FP32）または LynnReal Light VAE（INT8）を選べます。追加の LightVAE Lite では、FL2VA の入力用に元の FP16 VAE が必要です。参照生成では個別に導入した Lite エンコーダーを使います。

H3のセットアップを実行して専用Coreを更新した後、次のコマンドで任意のVAEを取得します。モデルの取得元・固定リビジョン・サイズ・SHA-256を検証し、既存の標準VAEは保持します。LiteエンコーダーとFP32デコーダーは導入時に標準ローダー用の形式へ変換し、変換後もサイズとSHA-256を照合します。元の配布ファイルも保持するため、その2種類は保存先に元ファイルと同程度の追加空き容量が必要です。

```powershell
.\venv\Scripts\python.exe -m tools.setup_h3_lightvae
```

FP32は配布重みの保存形式を示し、計算精度は専用ランタイムの設定に従います。この追加取得コマンドの既定はLightVAE LiteのINT8デコーダーとLiteエンコーダーです。`--variant light_fp32`でFP32版、`--variant lynnreal`でLynnReal版、`--all`で全種類を取得します。`--dry-run`で保存前に必要量を確認できます。

LightVAE Liteは[Lightx2vの配布](https://huggingface.co/lightx2v/LightVAE)、LynnReal版は[Kijaiの変換済み重み](https://huggingface.co/Kijai/MiniMax-H3-experimental)を使用します。標準の`VAEDecode`で利用し、Fast VAEの外部ノードは必要ありません。LightVAE選択時も生成結果からComfyUIへワークフローを引き継げます。H3専用ランタイムにはVAEオフロード時の正規化修正も含まれます。

## 履歴と再利用

動画と同名の JSON には、モデル名、生成設定、デコーダー、実行環境の版、条件キャッシュの使用結果と動画の検査結果が残ります。履歴から設定を復元したとき、入力画像と参照素材は再指定してください。履歴の Attention 設定とタイル数は指定値です。ノードが実際に使用したタイル数などは実行ログで確認できます。

条件の再利用は専用プロセスを終了すると解除されます。「生成後に解放」を選んでいる場合は、次の生成で条件を作り直します。
