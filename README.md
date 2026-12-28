# Image2Mecha

1 枚の原画から、関節で動くメカの 3D モデルとアニメーションを Blender で作るためのツールです。

モデリングは Opus 5.6、イメージの補完は Codex、画像解析は OpenCV が担当します。

**[Demo ブランチで 6 機の作例を見る](https://github.com/koiusa/Image2Mecha/blob/Demo/README.ja.md)**

`main` には制作ツールと Unreal 用の共通アセットが入っています。6 機のレベル・シーケンス・機体別の材質は [Demo の unreal/Content/](https://github.com/koiusa/Image2Mecha/tree/Demo/unreal/Content) にあります。原画、部品のコード、完成動画、Blender ファイルは [Demo の projects/](https://github.com/koiusa/Image2Mecha/tree/Demo/projects) にあります。まず仕上がりを見たい方は [biped の動画](https://github.com/koiusa/Image2Mecha/blob/Demo/projects/biped/out/biped.mp4) をダウンロードしてください。

## 制作に必要な環境

| 項目 | 必須要件 |
| --- | --- |
| OS・GPU | Windows（11 で確認）、レイトレーシング対応 GPU |
| 3D 制作 | Blender 5.3（5.3.1 で確認） |
| Python | 3.12 または 3.13 と [requirements.txt](requirements.txt) のライブラリ |
| 動画・ファイル取得 | FFmpeg、Git、Git LFS を PATH に追加 |

四面図を自動生成する場合は Codex へのログイン、または `--api` 用の `OPENAI_API_KEY` が必要です。原画を OpenAI に送信し、API を使う場合は利用料がかかります。

Unreal Engine 5.8（5.8.4 で確認）はリアルタイム再生や Unreal でのレンダリングに使います。Blender だけでも動画を出力できます。

## セットアップ

新しく制作する場合は、次のコマンドで `main` を取得します。

```powershell
git lfs install
git clone https://github.com/koiusa/Image2Mecha.git
cd Image2Mecha
python -m pip install -r requirements.txt
python flow.py env
```

## Demo を手元で試す

上のセットアップ後、リポジトリのルートで次を実行します。

```powershell
git switch Demo
git lfs pull
python flow.py status biped
```

`python flow.py ue biped` で Unreal のエディタを開いて再生できます。

`status` で制作の進み具合を確認できます。[biped の出力フォルダ](https://github.com/koiusa/Image2Mecha/tree/Demo/projects/biped/out) にある `biped.blend` を Blender で開くと、モデルと骨格を確認できます。

`git switch main` で制作ツールと共通アセットの構成に戻れます。原画から新しい機体を作る手順は [日本語ガイド](README.ja.md#使い方) を参照してください。
