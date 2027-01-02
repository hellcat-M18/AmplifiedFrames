# Amplified Frames

**日本語** | [English](README.en.md)

SteamVR のゲーム映像に、NN による**フレーム生成（2x）**と**アップスケール**をかけて Virtual Desktop へ渡す、実験的なドライバと GUI です。

![メイン画面](images/main_ja.png)

*画面の数値は表示例です（RX 7800 XT、片目 2688×2688）。*

> **実験版です。** SteamVR のドライバとして動くため、不具合があると SteamVR が起動しない・映像が乱れることがあります。下の「元に戻す」を先に読んでください。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | Windows 11（64-bit） |
| 接続 | Virtual Desktop Streamer（標準の場所にインストールされたもの）と SteamVR |
| GPU | Vulkan 1.3 と、シェーダの 16-bit float に対応したもの。フレーム生成には 8-bit 整数の内積命令も必要。`VK_KHR_cooperative_matrix` は、使えればアップスケールが速くなりますが必須ではありません。世代ごとの目安は[対応 GPU の目安](#対応-gpu-の目安)を見てください |
| 動作確認済み | **Radeon RX 7800 XT のみ**（matrix・compatibility とも）。ほかの GPU（NVIDIA・Intel、行列命令のない世代を含む）は未確認 |
| ランタイム | Microsoft Visual C++ 2015-2022 再頒布可能パッケージ（x64） |

Steam Link、ALVR、有線接続の HMD には対応していません。

## 使い方

1. zip を好きな場所に展開します（後で動かさないフォルダにしてください）。
2. `AmplifiedFrames.exe` を起動します。SteamVR へのドライバ登録は自動で済みます。
3. SteamVR を起動します。すでに動いていた場合は再起動してください。フレーム生成とアップスケールは、それぞれ GUI で切り替えられます。

新しい版を別のフォルダに展開したときも、新しいほうの `AmplifiedFrames.exe` を起動すれば登録先が切り替わります。

### 画面の言語

日本語と英語に対応しています。最初は Windows の表示言語に合わせます。変えるときは、**設定**タブの一番上にある「言語 / Language」で選んでください（すぐに切り替わります）。ログは英語のままです。

`v0.1.0-pre1` の画面は英語だけです。この文書では、`v0.1.0-pre2` からの日本語の表記を使っています。

### 既定の設定

初めて起動したときは次の設定になります。以前の設定が残っている場合は、それを引き継ぎます。

| 項目 | 既定値 |
|---|---|
| フレーム生成（Frame Generation） | 有効（2x） |
| フレーム生成の方針（FG Policy） | `balanced`（リフレッシュレートの 75% を下回るとオン。`aggressive` は 90%） |
| アップスケール（Upscaling） | 有効、描画解像度（Render Scale）100% |
| シャープネス（RCAS Sharpness） | 15% |
| 軽量なアップスケーリング（Lightweight upscaling） | 有効 |

「軽量なアップスケーリング」は、フレーム生成とアップスケールを両方使っている間の GPU の負荷を減らします。映像に気になる点があればオフにしてください。

描画解像度が 100% のとき、アップスケールは主にアンチエイリアスとして働きます。GPU の負荷を下げたいときは、描画解像度を下げてください。

アップスケール先の解像度は、**Virtual Desktop 側の設定**（ヘッドセットの Streaming タブの VR Graphics Quality）で決まります。描画解像度で変わるのはゲームが描く解像度だけで、出力は常に Virtual Desktop が指定する片目の解像度に合わせます。描画解像度は画素数の割合なので、50% なら縦横それぞれ約 71% です。Virtual Desktop の設定を変えたら SteamVR を再起動してください。

GUI の起動中は、SteamVR 全体の解像度倍率を描画解像度の値に置き換え、GUI の終了時に元へ戻します。SteamVR が異常終了した場合などは戻らないことがあるので、そのときは SteamVR の設定で解像度を確認してください。

### アップスケールの計算方法

アップスケールの計算方法は 2 つあります。設定タブの「アップスケールの計算方法」で選べます（SteamVR の再起動で反映）。

- **compatibility**：行列命令を使わない互換モード。ほとんどの GPU で動きます。
- **matrix**：行列命令（`VK_KHR_cooperative_matrix`）を使う方法。画質はほぼ同じで、少し速くなります。RX 7800 XT では、互換モードの約 2.5 ms に対して約 2.1 ms でした（片目 1920×1920 → 2712×2712、両目分）。

matrix は、GPU とグラフィックドライバの組み合わせによっては計算結果が壊れ、映像に黒い四角などが出ることがあります。そのため、**初回の起動時に検証し、問題がなかったときだけ matrix を使います**（約 30 秒、進み具合を表示します）。グラフィックドライバ、GPU、本ソフトのアップスケールの処理が変わったときも、自動で検証し直します。

- SteamVR の起動中に検証した場合、切り替えは次に SteamVR を起動したときから有効になります。検証中は映像がカクつくことがあります。
- 検証が終わる前に本ソフトを閉じると、次の起動時にやり直します。
- 検証を中止したときは、互換モードのままです。設定で matrix を選ぶと、もう一度検証します。
- 自分で compatibility を選ぶと、そのあとは自動で検証しません。
- 異常が見つかったときや、非対応のとき、互換モードより速くないときは、互換モードのままです。
- 異常が見つかったときは、表示される「不具合を報告」から知らせてもらえると助かります。
- 検証は短時間なので、まれな異常は見逃すことがあります。映像がおかしいときは compatibility に戻してください。

GPU で使える機能は設定タブの「GPU の対応状況」に出ます。初回と更新後の起動時に、数秒で確認します。GPU が対応していない機能は、理由を GUI に表示します。

### 対応 GPU の目安

デスクトップ向け GPU の世代ごとの見込みです。**動作を確認したのは RX 7800 XT だけ**で、ほかは各 GPU の対応機能（[Vulkan Hardware Database](https://vulkan.gpuinfo.org/) の Windows での報告など）からの推定です。matrix が使えるかは、初回の起動時などに行う検証で決まり、使えなければ compatibility で動きます。

| 見込み | NVIDIA | AMD | Intel |
|---|---|---|---|
| **matrix** も使える | GeForce RTX 20 / 30 / 40 / 50 | Radeon RX 7000 / 9000 | — |
| **compatibility** だけ使える | GeForce GTX 16 | Radeon RX 5000 / 6000、RX Vega、Radeon VII | Arc A / B シリーズ |
| 動かない（シェーダの 16-bit float に非対応） | GeForce GTX 10 以前 | Radeon RX 400 / 500 | — |

- GeForce で matrix を使うには、グラフィックドライバを 621.47 以降に更新してください（[既知の問題](#既知の問題)）。
- Radeon RX 6000 以前と Intel Arc は、ドライバが行列命令に対応と報告することがありますが、専用の回路がない、または計算の形が合わないため、matrix は使えない見込みです。
- グラフィックドライバは新しいものを使ってください。古い版では、対応世代でも必要な機能が足りないことがあります。
- 動くことと、VR で十分な速さが出ることは別です。性能の低い GPU では、処理が間に合わないことがあります。

### VRChat の推奨設定

描画設定は**普段使っているもののままで、MSAA だけ無効**にしたものを推奨します（Graphics 設定の Multisample Antialiasing を Disabled）。アンチエイリアスはアップスケール（VASS）が受け持つので、MSAA に使っていた GPU の負荷を減らせます。アップスケールを切って使うときは、MSAA を元に戻してください。

### 元に戻す

GUI の設定タブで **無効化** を押し、SteamVR を再起動します。一度無効にすると、**有効化** を押すまで自動では有効になりません。フォルダを削除するときも、先に「無効化」を押してください。登録先は `%LOCALAPPDATA%\openvr\openvrpaths.vrpath` で、初回の変更前の内容が同じ場所の `openvrpaths.vrpath.af_backup` に残ります。GUI が開けないときは、この JSON の `external_drivers` から `driver_amplified_frames` の行を消してください。

## モデル

| 名前 | 役割 |
|---|---|
| SPIRE 1.7 | フレーム生成 |
| VASS 1.3 | アンチエイリアスを兼ねたアップスケール |

重みの扱いは [models/README.md](models/README.md)、学習素材は [DATASETS.md](DATASETS.md) を見てください。

## 既知の問題

- NVIDIA の 615 系のグラフィックドライバ（616.92、617.42 など）では、matrix の計算結果が壊れることがあります。**621.47 以降に更新してください**。RTX 3060 Ti、RTX 4090、RTX 5080 で、更新で直ったと報告がありました。compatibility では、この問題は報告されていません。
- 動きの速い場面や細かい繰り返し模様では、生成フレームが乱れることがあります。
- フレーム生成を使っているとき、映像が頭の動きとずれて見えること（姿勢ずれ）があります。`v0.1.0-pre2` から、この状態を見つけると自動で元に戻すようにしました。ただし、すべての場合に効くかは確認中です。ずれが続くときは、SteamVR のダッシュボードを一度開いて閉じると収まることがあります。
- フレーム生成は 2x だけです。

不具合の報告は、アプリの **不具合を報告** からできます。問題・発生条件・頻度を書いて「作成」を押すと、PC の構成・各ソフトの版・設定・直近のログを加えた文章と、ログの zip ができます。開いた GitHub のページに貼り付けて投稿してください（GitHub のアカウントが必要です）。

アプリが自動で送信することはありません。ユーザー名と機器のシリアル番号は伏せますが、投稿すると誰でも読めるので、中身を見てから投稿してください。

## ビルド

必要なもの：Visual Studio 2022（C++）、Windows SDK 10.0.26100、CMake 3.20 以降、Vulkan SDK、[DXC](https://github.com/microsoft/DirectXShaderCompiler/releases) 1.10 以降（`dxc.exe` に PATH を通す）、Python 3.11。

```powershell
# 1. シェーダ
cmake -S sr/vulkan -B build/vkw -G "Visual Studio 17 2022" -A x64
cmake --build build/vkw --config Release
cmake -S fg/vulkan -B build/fgvk -G "Visual Studio 17 2022" -A x64
cmake --build build/fgvk --config Release

# 2. ドライバとランチャー
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release

# 3. 配布用の一式（dist/amplified_frames_app/）
python -m venv .venv
.\.venv\Scripts\pip install -r gui\requirements.txt
.\.venv\Scripts\python .\tools\build_gui_dist.py
```

ヘッドセットなしの確認：

```powershell
.\build\Release\af_interop_test.exe 60                                      # D3D11 と D3D12 の受け渡し
.\build\Release\af_interop_test.exe --fgsrlive spire_1_7 vass_1_3_tanfxaa 1920 1920 2712 2712  # フレーム生成とアップスケール
.\build\Release\af_srio_bench.exe --sr vass_1_3_tanfxaa --edge-load --sec 10  # アップスケール
.\.venv\Scripts\python .\gui\af_app.pyw --selftest
```

## 開発について

このリポジトリは、非公開の開発用リポジトリから実行に必要な部分を書き出したものです。学習コードと実験記録は含みません。Pull Request は開発側に取り込んでから、次の書き出しで反映します。

## ライセンス

コードは [MIT](LICENSE) です。モデルの重み（`models/`）は別で、[FSL-1.1-MIT](models/LICENSE.md) です。競合する商用製品・サービスへの組み込み以外は自由に使え、各版は公開から 2 年後に MIT でも使えるようになります（[説明](models/README.md)）。第三者の成果物は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にまとめています。

HMD の姿勢を揺らしてアップスケールの標本を増やす発想は [DLSSVRCHAT](https://github.com/patinbsb/DLSSVRCHAT) を参考にしました（コードは使っていません）。

Virtual Desktop、SteamVR、VRChat の各権利者とは関係のない、非公式のソフトウェアです。
