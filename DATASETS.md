# 学習素材 / Training data

配布元の表示を 2026-12-29 に確認しました。このリポジトリには重みだけを置き、素材そのものは含みません。

*Licenses as shown by the distributors on 2026-12-29. This repository has the weights only, not the material.*

## SPIRE 1.7（フレーム生成）

| 素材 | ライセンス | 出典 |
|---|---|---|
| GOPRO_Large_all | CC BY 4.0 | Nah et al., CVPR 2017, https://seungjunnah.github.io/Datasets/gopro.html |
| REDS | CC BY 4.0 | Nah et al., CVPRW 2019, https://seungjunnah.github.io/Datasets/reds.html |
| UVG-VCM（4 本） | CC BY 4.0 | Partanen et al. (2026), Ultra Video Group, Tampere University, https://ultravideo.fi/UVG-VCM/index.html |
| Netflix Open Content（El Fuente、Chimera、Meridian、Nocturne、Sparks） | CC BY 4.0 | Netflix, https://opencontent.netflix.com/ |
| Spring | CC BY 4.0 | Mehl et al., CVPR 2023, https://spring-benchmark.org （映像：Blender Foundation） |

加工：フレームの切り出し、色形式の変換、H.264 での再圧縮、HDR 素材のトーンマップ、切り抜き・反転。学習中に自作の繰り返し模様と文字を重ねています。

*Changes: frames cut out, color formats converted, recompressed with H.264, HDR material tone-mapped, cropped and flipped. Our own repeating patterns and text were laid over them during training.*

## VASS 1.3（アップスケール）

| 素材 | ライセンス | 出典 |
|---|---|---|
| YouTube UGC Dataset（200 本） | CC BY 4.0 | [作者一覧](ATTRIBUTION_UGC.txt)（元の一覧：https://storage.googleapis.com/ugc-dataset/ATTRIBUTION ） |
| M³VIR | MIT（配布ページの表示） | Li et al. (2025), https://huggingface.co/datasets/guluthemonster/M3VIR |
| GameIR | MIT（配布ページの表示） | https://huggingface.co/datasets/LLLebin/GameIR （CARLA で描画。CARLA の素材は CC BY） |
| Spring | CC BY 4.0 | 上と同じ |

加工：静止画の切り出し、縮小・拡大、合成した場面への貼り付け。

*Changes: stills cut out, scaled down and up, pasted into composed scenes.*

M³VIR は Unreal Engine 5 で描画されたもので、使われた 3D 素材の一覧は公開されていません。権利について問題に気付いた方は Issue で知らせてください。

*M³VIR was rendered with Unreal Engine 5, and no list of the 3D assets used is published. If you notice a rights problem, please open an issue.*
