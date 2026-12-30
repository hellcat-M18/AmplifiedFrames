# Amplified Frames

SteamVR のゲーム映像に、NN による**フレーム生成（2x）**と**超解像**をかけて Virtual Desktop へ渡す、実験的なドライバと GUI です。

*Experimental SteamVR proxy driver that adds neural frame generation (2x) and upscaling to PC VR games streamed through Virtual Desktop. The GUI is in English; this document is in Japanese for now.*

> **実験版です。** SteamVR のドライバとして動くため、不具合があると SteamVR が起動しない・映像が乱れることがあります。下の「元に戻す」を先に読んでください。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | Windows 11（64-bit） |
| 接続 | Virtual Desktop Streamer（標準の場所にインストールされたもの）と SteamVR |
| GPU | Vulkan 1.3 と、シェーダの 16-bit float に対応したもの。フレーム生成には 8-bit 整数の内積命令も必要。`VK_KHR_cooperative_matrix` は、使えれば超解像が速くなりますが必須ではありません。世代ごとの目安は[対応 GPU の目安](#対応-gpu-の目安)を見てください |
| 動作確認済み | **Radeon RX 7800 XT のみ**（matrix・compatibility とも）。ほかの GPU（NVIDIA・Intel、行列命令のない世代を含む）は未確認 |
| ランタイム | Microsoft Visual C++ 2015-2022 再頒布可能パッケージ（x64） |

Steam Link、ALVR、有線接続の HMD には対応していません。

## 使い方

1. zip を好きな場所に展開します（後で動かさないフォルダにしてください）。
2. `AmplifiedFrames.exe` を起動します。SteamVR へのドライバ登録は自動で済みます。
3. SteamVR を起動します。すでに動いていた場合は再起動してください。Frame Generation と Upscaling はそれぞれ GUI で切り替えられます。

新しい版を別のフォルダに展開したときも、新しいほうの `AmplifiedFrames.exe` を起動すれば登録先が切り替わります。

### 既定の設定

初めて起動したときは次の設定になります。以前の設定が残っている場合は、それを引き継ぎます。

| 項目 | 既定値 |
|---|---|
| Frame Generation | 有効（2x） |
| Upscaling | 有効、Render Scale 100% |
| RCAS Sharpness | 15%（0.15） |

Render Scale が 100% のとき、Upscaling は主にアンチエイリアスとして働きます。GPU の負荷を下げたいときは Render Scale を下げてください。

アップスケール先の解像度は、**Virtual Desktop 側の設定**（ヘッドセットの Streaming タブの VR Graphics Quality）で決まります。Render Scale で変わるのはゲームが描く解像度だけで、出力は常に Virtual Desktop が指定する片目の解像度に合わせます。Render Scale は画素数の割合なので、50% なら縦横それぞれ約 71% です。Virtual Desktop の設定を変えたら SteamVR を再起動してください。

GUI の起動中は、SteamVR 全体の解像度倍率を Render Scale の値に置き換え、GUI の終了時に元へ戻します。SteamVR が異常終了した場合などは戻らないことがあるので、そのときは SteamVR の設定で解像度を確認してください。

### GPU の自動チェック

GUI は起動時に、超解像の 2 つの計算方法をその GPU で実際に動かし、使うほうを決めます。

- **matrix**：行列命令（`VK_KHR_cooperative_matrix`）を使う方法。正しく動き、互換モードより遅くないときに選びます。
- **compatibility**：行列命令を使わない互換モード。画質はほぼ同じです。RX 7800 XT では、超解像の時間が matrix の約 2.1 ms に対して約 2.5 ms でした（片目 1920×1920 → 2712×2712、両目分）。

チェックは初回と、グラフィックドライバや本ソフトの更新などで条件が変わったときだけ行い、数秒で終わります。SteamVR の起動中にチェックした場合、結果が使われるのは次に SteamVR を起動したときからです。

結果は Options タブの GPU Compatibility に出ます。Check Again で再チェックでき、映像がおかしいときは SR Compute Path で方法を固定できます（SteamVR の再起動で反映）。GPU が対応していない機能は、理由を GUI に表示します。

### 対応 GPU の目安

デスクトップ向け GPU の世代ごとの見込みです。**動作を確認したのは RX 7800 XT だけ**で、ほかは各 GPU の対応機能（[Vulkan Hardware Database](https://vulkan.gpuinfo.org/) の Windows での報告など）からの推定です。実際にどちらを使うかは、上の自動チェックで決まります。

| 見込み | NVIDIA | AMD | Intel |
|---|---|---|---|
| **matrix** で動く | GeForce RTX 20 / 30 / 40 / 50 | Radeon RX 7000 / 9000 | — |
| **compatibility** で動く | GeForce GTX 16 | Radeon RX 5000 / 6000、RX Vega、Radeon VII | Arc A / B シリーズ |
| 動かない（シェーダの 16-bit float に非対応） | GeForce GTX 10 以前 | Radeon RX 400 / 500 | — |

- Radeon RX 6000 以前と Intel Arc は、ドライバが行列命令に対応と報告することがありますが、専用の回路がない、または計算の形が合わないため、compatibility になる見込みです。
- グラフィックドライバは新しいものを使ってください。古い版では、対応世代でも必要な機能が足りないことがあります。
- 動くことと、VR で十分な速さが出ることは別です。性能の低い GPU では、処理が間に合わないことがあります。

### VRChat の推奨設定

描画設定は**普段使っているもののままで、MSAA だけ無効**にしてください（Graphics 設定の Multisample Antialiasing を Disabled）。アンチエイリアスは Upscaling（VASS）が受け持つので、MSAA に使っていた GPU の負荷を減らせます。Upscaling を切って使うときは、MSAA を元に戻してください。

### 元に戻す

GUI の Options タブで **Disable** を押し、SteamVR を再起動します。一度無効にすると、**Enable Driver** を押すまで自動では有効になりません。フォルダを削除するときも、先に Disable を押してください。登録先は `%LOCALAPPDATA%\openvr\openvrpaths.vrpath` で、初回の変更前の内容が同じ場所の `openvrpaths.vrpath.af_backup` に残ります。GUI が開けないときは、この JSON の `external_drivers` から `driver_amplified_frames` の行を消してください。

## モデル

| 名前 | 役割 |
|---|---|
| SPIRE 1.7 | フレーム生成 |
| VASS 1.3 | アンチエイリアスを兼ねた超解像 |

重みの扱いは [models/README.md](models/README.md)、学習素材は [DATASETS.md](DATASETS.md) を見てください。

## 既知の問題

- 動きの速い場面や細かい繰り返し模様では、生成フレームが乱れることがあります。
- フレーム生成を使っているとき、映像が頭の動きとずれて見えること（姿勢ずれ）があります。以前修正しましたが、完全には消せていません。起きたときは、SteamVR のダッシュボードを一度開いて閉じると収まることがあります。
- フレーム生成は 2x だけです。

報告には GPU、グラフィックドライバの版、HMD、ゲーム名と、`%LOCALAPPDATA%\AmplifiedFrames` のログを添えてください。ログには PC 内のパスが含まれることがあるので、中身を見てから添付してください。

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
.\build\Release\af_interop_test.exe --fgsrlive spire_1_7 vass_1_3_tanfxaa 1920 1920 2712 2712  # フレーム生成と超解像
.\build\Release\af_srio_bench.exe --sr vass_1_3_tanfxaa --edge-load --sec 10  # 超解像
.\.venv\Scripts\python .\gui\af_app.pyw --selftest
```

## 開発について

このリポジトリは、非公開の開発用リポジトリから実行に必要な部分を書き出したものです。学習コードと実験記録は含みません。Pull Request は開発側に取り込んでから、次の書き出しで反映します。

## ライセンス

コードは [MIT](LICENSE) です。モデルの重み（`models/`）は別で、[FSL-1.1-MIT](models/LICENSE.md) です。競合する商用製品・サービスへの組み込み以外は自由に使え、各版は公開から 2 年後に MIT でも使えるようになります（[説明](models/README.md)）。第三者の成果物は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にまとめています。

HMD の姿勢を揺らして超解像の標本を増やす発想は [DLSSVRCHAT](https://github.com/patinbsb/DLSSVRCHAT) を参考にしました（コードは使っていません）。

Virtual Desktop、SteamVR、VRChat の各権利者とは関係のない、非公式のソフトウェアです。
