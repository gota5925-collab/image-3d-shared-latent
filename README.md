# 画像・3Dモデル間の相互変換を実現する共有潜在空間基盤モデルの構築

画像と3次元形状（メッシュ）の両方へ復号できる共有潜在空間を学習し、画像→メッシュ・メッシュ→画像の双方向の変換を実現する研究のコードである。

- 発表：G. Matsumoto, M. Seo, "Learning a Shared and Decodable Latent Space Across Modalities," MLPR 2026（口頭発表）
- 所属：大阪工業大学大学院 ロボティクス＆デザイン工学研究科

## 概要

CLIP のような共有埋め込みは画像とテキストの比較・検索を可能にしたが、3次元形状は扱えず、埋め込みから元のデータへ復号することも前提としていない。また、既存の画像→3D の手法は画像を3Dの潜在空間へ対応付ける一方向の変換であり、逆方向を扱わない。

本研究では、モダリティごとに学習した VAE の潜在を1つの共有潜在空間へ写像し、そこから両方のモダリティへ復号できるようにする。共有潜在は一方のモダリティから得たものでも、もう一方のデコーダで復号できる。

## 手法

```mermaid
flowchart LR
    I["画像"] --> EI["画像VAE エンコーダ"] --> MI["μ_i"] --> FI["f_i"] --> S(("共有潜在 s"))
    M["メッシュ表面の点群"] --> EM["メッシュVAE エンコーダ"] --> MM["μ_m"] --> FM["f_m"] --> S
    S --> GI["g_i"] --> DI["画像VAE デコーダ"] --> IO["画像"]
    S --> GM["g_m"] --> DM["メッシュVAE デコーダ"] --> MO["占有率 → メッシュ"]
```

### 段階1：モダリティごとの VAE（学習後は凍結）

**メッシュVAE**（[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) の第1段階を改変）

- 入力は表面点2,048点。512個のクエリが点群に cross-attention し、512 × 8 の潜在を得る。
- 元の実装の点クエリ（FPS で選んだ代表点）ではなく、全形状で共通の学習可能なクエリを用いる。トークンの並び順が全形状で揃うため、段階2でトークンの位置を手がかりにできる。点クエリ版の潜在を平均して段階2を学習した予備実験では、検索の R@1 が 0.45 にとどまった。
- 点クエリ版の学習済みモデルから重みを引き継ぎ、学習可能なクエリは 8 × 8 × 8 の格子点を点の埋め込み層に通した値で初期化する。
- デコーダは self-attention 24層と、問い合わせ点からの cross-attention で占有率を予測する。
- 損失：空間全体の点の BCE ＋ 0.1 × 表面付近の点の BCE ＋ 10⁻³ × KL

**画像VAE**

- 畳み込みのエンコーダ・デコーダ。入力は白背景に合成したテクスチャ付きの画像（256 × 256）、潜在は 4096次元。
- 色を除いた形状だけを表すように、正解は一色塗りの画像とシルエットとし、視点は (sin, cos)(方位角, 仰角) を MLP で埋め込んでデコーダに与える。
- 同じ形状の2視点を入力し、別の4視点を復元する。2視点の潜在の差を小さくする項 L_inv を加え、視点によらない潜在にする。
- 損失：シルエットの BCE ＋ シルエット内の L1 ＋ 10⁻³ × KL ＋ 0.1 × L_inv

### 段階2：共有潜在空間

- f_i：画像の潜在 μ_i → 2層 MLP → LayerNorm → s（4096次元）
- f_m：メッシュの潜在 μ_m（512トークン）→ self-attention 4層 → 16個のクエリによる cross-attention で集約 → LayerNorm → s
- g_i, g_m：s → 各モダリティの潜在へ戻す2層 MLP
- 損失（すべて重み1）
  - Triplet：対応する画像とメッシュの s を近づけ、他の形状を遠ざける（双方向、マージン0.2）
  - メッシュ側：凍結したメッシュデコーダを通した占有率の BCE と、μ_m との正規化 MSE
  - 画像側：24視点の μ_i の平均との正規化 MSE
  - 復号の損失は、自分のモダリティから得た s と相手のモダリティから得た s の両方で計算する。

## 結果

ShapeNetCore v2 の検証データ 2,592形状で評価した。

**段階1**

| モデル | 指標 | 値 |
|---|---|---|
| メッシュVAE | 体積 IoU（4,096点） | 0.803 |
| 画像VAE | シルエット IoU | 0.805 |
| 画像VAE | PSNR | 28.5 dB |

**段階2**

| 経路 | 指標 | 値 |
|---|---|---|
| 画像 → メッシュ | R@1 / R@5 | 0.791 / 0.966 |
| メッシュ → 画像 | R@1 / R@5 | 0.793 / 0.966 |
| メッシュ → s → メッシュ | 体積 IoU | 0.423 |
| 画像 → s → メッシュ | 体積 IoU | 0.327 |
| 画像 → s → 画像 | シルエット IoU | 0.807 |
| メッシュ → s → 画像 | シルエット IoU | 0.832 |

R@K は、正しい対応が検証データ全体の中で上位 K 位以内に入った割合である。

![段階1の復元例](assets/figure_stage1.png)
![段階2の変換例](assets/figure_stage2.png)

### 課題

- 画像側は共有潜在を経由しても段階1とほぼ同じ精度で復元できる一方、メッシュ側は共有潜在を経由すると IoU が大きく下がる（0.803 → 0.423）。特に薄い形状が消えやすい。
- 検索の誤りの多くは2位で、似た形状どうしの取り違えである。

### 今後

- g_m を、s を条件とする拡散モデルに置き換え、形状の細部を保てるようにする。
- Chamfer 距離や法線の一致度など、評価指標を追加する。

## ファイル構成

| ファイル | 内容 |
|---|---|
| `image_vae_model.py` | 画像VAEのモデルと損失 |
| `image_vae_data.py` | 画像VAEのデータ読み込み |
| `train_image_vae.py` | 画像VAEの学習 |
| `mesh_vae_model.py` | メッシュVAEのモデル（3DShape2VecSet を改変） |
| `mesh_vae_data.py` | メッシュVAEのデータ読み込み |
| `train_mesh_vae.py` | メッシュVAEの学習 |
| `export_latents.py` | 凍結した両VAEで全形状の潜在を書き出す |
| `stage2_model.py` | 段階2のモデル（f_i, f_m, g_i, g_m）と損失 |
| `train_stage2.py` | 段階2の学習 |

## 環境

- Ubuntu 24.04（WSL2）、NVIDIA GeForce RTX 5090（32GB）
- Python 3.12

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

PyTorch は環境の CUDA に合わせて [公式サイト](https://pytorch.org/get-started/locally/) の手順で入れる。

## データの準備

ShapeNet の利用規約により、データセットと前処理済みのデータは本リポジトリに含めていない。[ShapeNet](https://shapenet.org/) から ShapeNetCore v2 を入手し、以下の前処理を行う（前処理・描画のスクリプトは本リポジトリに含めていない）。

- メッシュ：[ManifoldPlus](https://github.com/hjwdzh/ManifoldPlus) で水密化し、[-1, 1]³ に正規化する。表面点と、空間全体・表面付近の点の占有率を求める。
- 画像：Blender で形状ごとにランダムな24視点を 256 × 256 で描画する。テクスチャ付きと一色塗り（RGB 0.2, 0.4, 0.8）を同じカメラで描画する。
- 分割：学習 49,880形状、検証 2,592形状

```
data/
├── ShapeNetV2_point/<カテゴリ>/
│   ├── train.lst, val.lst
│   ├── <形状>.npz          # vol_points, vol_label, near_points, near_label
│   └── <形状>.npy          # 正規化のスケール
├── ShapeNetV2_watertight/<カテゴリ>/4_pointcloud/<形状>.npz   # points（表面点）
├── render256/<カテゴリ>/<形状>/            # テクスチャ付き画像と meta.json
└── render256_uniform/<カテゴリ>/<形状>/    # 一色塗りの画像と meta.json
```

## 学習

```bash
python train_image_vae.py
python train_mesh_vae.py --data_root data
python export_latents.py --mesh_ckpt runs/mesh_vae/checkpoint-best.pth
python train_stage2.py --mesh_ckpt runs/mesh_vae/checkpoint-best.pth
tensorboard --logdir runs
```

- 途中から再開する場合は `--resume` に `checkpoint-last.pth` を渡す（例：`python train_stage2.py --mesh_ckpt runs/mesh_vae/checkpoint-best.pth --resume runs/stage2/checkpoint-last.pth`）。
- `train_mesh_vae.py --init` に点クエリ版（3DShape2VecSet の公式実装）の学習済みモデルを渡すと、重みを引き継ぎ、学習可能なクエリを格子点の埋め込みで初期化して学習を始める。

上の結果を得たときの設定は次のとおりである。公開しているコードは勾配の蓄積を省いているため、既定のバッチサイズはこれと異なる。

| 学習 | エポック | 実効バッチサイズ |
|---|---|---|
| メッシュVAE | 200 | 128 |
| 画像VAE | 60 | 36 |
| 段階2 | 100 | 256 |

## ライセンス

- `mesh_vae_model.py`、`mesh_vae_data.py`、`train_mesh_vae.py` は 3DShape2VecSet（MIT License, Copyright 2023 Biao Zhang）を改変したものであり、[LICENSE_3DShape2VecSet](LICENSE_3DShape2VecSet) に従う。
- それ以外のコードにはライセンスを付与していない。
- 学習済みモデルとデータは公開していない。

## 参考文献

- B. Zhang, J. Tang, M. Nießner, P. Wonka, "3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models," ACM Transactions on Graphics, vol. 42, no. 4, 2023.
- A. X. Chang et al., "ShapeNet: An Information-Rich 3D Model Repository," arXiv:1512.03012, 2015.
- J. Huang, Y. Zhou, L. Guibas, "ManifoldPlus: A Robust and Scalable Watertight Manifold Surface Generation Method for Triangle Soups," arXiv:2005.11621, 2020.
- A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML, 2021.
