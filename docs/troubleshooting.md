# Troubleshooting

## Local Safeが起動しない

最初にPowerShell 7、Python、Gitを確認します。

```powershell
pwsh --version
python --version
git --version
```

Aikimi Forge Neoの対象はPython 3.13です。別のPythonで作成した`venv`を使い回さないでください。再構築前に必要なローカル設定を退避し、modelや生成物を削除対象へ含めないでください。

```powershell
.\aikimi-launch.ps1 -Profile LocalSafe
```

既定URLは`http://127.0.0.1:7861`です。

## モデルの読み込みが失敗する

safetensors固有の読込エラーはモデル名と元の内容を表示します。メモリ不足・アクセス拒否・ファイル不在は、それぞれのエラーを保持します。メモリや権限が原因の場合、モデルの再ダウンロードでは解決しません。表示された原因に応じて、使用メモリ、ファイルの権限、指定した保存先を確認してください。

## Clefで「Clef公式実装の検証に失敗しました。」と表示される

Windowsでは、`git pull`後も同梱ファイルの改行がCRLFのまま残り、重みを読む前に止まることがあります。Forge Neoを終了し、更新したリポジトリの直下でPowerShell 7を開いて確認します。

```powershell
$file = 'modules_forge/clef/official_joint_schema_model.py.txt'
git ls-files --eol -- $file
```

`i/lf`、`w/crlf`、`attr/text eol=lf`が揃い、改行だけが異なる場合に限り、次のコマンドで元ファイルを`.bak`に退避し、この1ファイルを復元します。ステージ済みの変更、改行以外の差分、同名の退避先がある場合や、`skip-worktree`・`assume-unchanged` が有効な場合は退避せずに停止します。

```powershell
if ((git ls-files -v -- $file) -ceq "H $file") {
    git diff --cached --quiet -- $file &&
        git diff --ignore-cr-at-eol --quiet -- $file &&
        Rename-Item -LiteralPath $file -NewName "$(Split-Path -Leaf $file).bak" -ErrorAction Stop &&
        git restore --worktree -- $file
} else {
    throw '通常の追跡状態を確認できないため、復元を中止しました。'
}
```

もう一度`git ls-files --eol -- $file`で`w/lf`を確認し、Clefを再実行してください。

## txt2img の「✨」で画像を拡大できない

ギャラリーで拡大したい画像を選んでから「✨」を押します。未選択のときや、グリッド、生成情報のない制御画像を選んだときは、拡大を開始しません。処理に失敗した場合も元の画像と選択位置、Seed を含む生成情報は残ります。

拡大した画像は、設定に応じて元画像と入れ替わるか、その直後に挿入されます。複数枚できたときはグリッドを除く最初の拡大画像が選ばれ、その生成情報が表示されます。

X/Y/Z plot でグリッドだけを出力したときは、メインのグリッドを表示します。個別に拡大したい場合は「Include Sub Images」を有効にして生成し、個別の画像を選んでください。全セルの生成に失敗した場合は、元のギャラリーが残ります。

画像をギャラリーに表示しない設定でも、ギャラリーが空なら最後の生成画像の Seed を再利用できます。制御画像だけが表示されている場合、その画像に非表示の生成画像の情報は割り当てません。

## remote exposureの起動エラー

`--listen`、loopback以外のserver name、share、ngrokだけを追加すると、安全policyが起動を止めます。LAN公開には次を使います。

```powershell
.\aikimi-launch.ps1 -Profile LANAuthenticated
```

次の両方を用意してください。

```text
secrets/gradio-auth.txt
secrets/api-auth.txt
```

各行は`username:password`です。空file、書式違反、64 KiB超過は拒否されます。認証情報をcommand lineへ移さないでください。

## containerをLANへ公開できない

containerはloopbackが既定です。外部bindには`AIKIMI_CONTAINER_REMOTE=1`を設定し、GradioとAPIのauth fileをread-onlyでmountします。

```text
AIKIMI_CONTAINER_REMOTE=1
COMMANDLINE_ARGS=--gradio-auth-path /run/secrets/gradio-auth.txt --api-auth-path /run/secrets/api-auth.txt
```

auth fileがない状態でremote modeを有効にすると、起動前に失敗します。host側のport公開、firewall、TLS reverse proxyも別途確認してください。

## APIへ接続できない

Local SafeはAPIもloopbackへ起動します。最小確認は次です。

```powershell
Invoke-RestMethod http://127.0.0.1:7861/aikimi/api/v1/health
Invoke-RestMethod http://127.0.0.1:7861/aikimi/api/v1/capabilities
```

`LocalAPI`は`--nowebui`を使うため、Gradio画面を表示しません。remote modeではBasic認証が必要です。

## DiagnosticsがWarningまたはBlockedになる

Diagnosticsは、Python、PyTorch、CUDA、GPU、RAM、disk、runtime、model、output書込、公開状態、認証状態を確認します。項目のdetailにある修復手順を先に試してください。

- model missing: model setupの`verify`を実行
- output not writable: repositoryとoutput directoryの権限を確認
- CUDA unavailable: NVIDIA driverとPyTorch buildを照合
- ComfyUI unavailable: H3 Studioのruntime pathとrevisionを確認
- remote authentication blocked: 2つのauth fileと書式を確認

## model setupが失敗する

計画と空き容量を先に確認します。

```powershell
python .\tools\aikimi_setup.py install krea2 --dry-run
python .\tools\aikimi_setup.py verify krea2
```

hash mismatch、size mismatch、完成済みの不正partialがある場合は、通常installで上書きしません。

```powershell
python .\tools\aikimi_setup.py repair krea2 --dry-run
python .\tools\aikimi_setup.py repair krea2
```

repairは破損fileを`tmp/aikimi-setup/quarantine`へ移します。隔離しても空き容量は増えません。

## downloadが途中で止まる

同じinstall commandを再実行してください。`.part`の長さからHTTP Rangeで再開します。proxyやCDNがRangeを無視した場合は、partialへ完全responseを追記せず、先頭から安全に再取得します。

長時間停止する場合は、firewall、HTTPS inspection、proxy、空き容量を確認してください。tokenをURL queryへ追加しないでください。現在の固定artifactはpublicです。

## Anima conversionが失敗する

Anima 3.8Bの変換には、準備済みForge venv、CUDA、対応GPU、RAM、diskが必要です。Local Safeを一度起動して依存関係を準備し、他のGPU処理を止めてから再実行してください。

変換中断後は、BF16 sourceと`.safetensors.part`を保持します。手動で正式名へ変更せず、repairの計画を確認してください。

```powershell
python .\tools\aikimi_setup.py repair anima38 --dry-run
```

## MiniMax H3 backendへ接続できない

H3 Studioはloopback ComfyUI、必要node、model、core revisionを検査します。UNC path、network drive、外部URL runtimeは拒否します。外部launcherが起動したComfyUIをAikimi Forge Neoが自動停止することはありません。

runtime cardで次を確認してください。

- ComfyUI directory
- core revision
- Comfy Kitchen version
- 動画用の標準7ファイル（[モデル構成と導入方法](../extensions-builtin/minimax-h3-studio/README.md#初回セットアップ)）
- 固定版の Accelerator と同梱の条件再利用ノード
- process identity
- RAMとOS commit余力

## unit testがmodel downloadを始める

共通runnerを使います。runnerはCPUとoffline環境変数をtest import前に設定します。

```powershell
.\venv\Scripts\python.exe .\tools\run_ci_tests.py --verbosity 1
```

live test用環境変数を個別に有効にしたshellでは実行しないでください。

## GPU異常後の停止

MOSS ImageでGPUの実行異常や推論プロセスの予期しない終了を検出すると、Forge Neoの共有GPUキューから新しい処理を開始できなくなります。待機中の生成、自動メモリ解放、モデル切替も停止対象です。プロセスの終了確認にはOSの停止処理を使い、別の演算方式への切替や生成の再試行は行いません。通常の中断、入力エラー、単独のメモリ不足は、GPU実行異常とは区別します。

通常の中断は、実行中の処理が中断を確認できる区切りまで待機します。高解像度では1ステップにも時間がかかるため、待ち時間だけを理由に計算中のワーカーを強制終了しません。「停止を確認中…」の間もGPUキューの所有権と未完了記録を保持し、新しい処理は開始しません。待機中にGPU実行異常やプロセスの予期しない終了を検出した場合は、上記の停止状態へ移ります。中断ボタンは即時のGPU処理停止や温度制御を行う機能ではありません。

停止状態は再起動後も保持され、Forge Neoの起動時のGPU初期化も拒否します。MOSSの生成開始前に未完了の記録を保存し、通常の終了と停止を確認してから削除します。アプリが途中で落ちて記録が残った場合も、新しいGPU処理を拒否します。状態の表示には次のコマンドを使います。GPUにはアクセスしません。

```powershell
.\venv\Scripts\python.exe tools/gpu_fault.py status
```

解除するときはForge Neoを終了し、GPUとドライバーの状態を確認してください。そのあと、次のコマンドで確認済みであることを明示してからForge Neoを起動します。このコマンド自体はGPUの診断、再起動、生成を行いません。

```powershell
.\venv\Scripts\python.exe tools/gpu_fault.py clear --acknowledge-recovery
```

この停止機能は異常後の連続実行を防ぐためのものです。実行済みのGPU演算や、ほかのアプリの処理は取り消せません。GPUや電源などの故障を検出・修復する機能ではありません。

## ワーカーのログ

専用ワーカーが異常終了した場合、終了コードとネイティブ出力を確認してください。ジョブログが`run.log`の場合、プロセスのネイティブ出力全文は同じフォルダーの`run.native.log`に保存されます。ワーカーの一時制御フォルダーを削除した後も残ります。ネイティブログには、そのプロセスが担当した過去のジョブの出力も含まれる場合があります。保存に失敗した場合は、その旨を終了エラーに記録します。

MOSSの`run.lifecycle.jsonl`には、中断要求の受理・検知、ワーカーの停止要求・終了確認、予期しない終了を記録します。UTC時刻と単調増加時計、PID、停止方法、期待する終了コードと観測した終了コードを保存します。これはOSへの停止要求とプロセスの終了を記録するもので、GPUカーネルの完了時刻やドライバー障害の原因を示すものではありません。記録に失敗しても、必要なプロセス停止やGPUキューの保持は継続します。

## logやsysinfoを共有する

自動redaction後でも、認証情報、URL query、絶対path、prompt、入力basenameを目視してください。公開場所へ貼る前に[SECURITY.md](../SECURITY.md)を確認してください。
