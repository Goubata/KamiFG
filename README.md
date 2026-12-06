# KamiFG

**GPU + NPU cooperative frame generation for Android games — Vulkan and OpenGL ES.**
Any source frame rate → the frame rate you choose, with native-like smoothness.

Zygisk module + settings app · Root (KernelSU / Magisk / APatch) + Zygisk required.

[日本語](#日本語) · [English](#english) · [License](#license)

---

## 日本語

元のフレームレートがいくつでも (変動していても)、指定したフレームレートまで補間します。
GPU と NPU に役割を分けて同時に動かし、乱れが少なく、軽く、滑らかな映像を作ります。

### しくみ (全体像)

```mermaid
flowchart LR
    G["ゲーム<br/>Vulkan / OpenGL ES"] -->|フレーム| H["KamiFG フック<br/>(Zygisk)"]
    H --> C["キャプチャ<br/>+ 輝度ピラミッド"]
    C --> ME["GPU<br/>ブロック動き探索"]
    ME -->|動きの下書き| NPU["NPU<br/>KFlowNet で補正"]
    NPU -.->|補正済みの動きを<br/>次のフレームへ還元| ME
    ME --> W["GPU 合成<br/>ピクセルごとに最良候補"]
    NPU --> W
    W --> P["ペーサー<br/>表示時刻を指定して出力"]
    P --> D["画面<br/>目標 fps / 最大 144Hz"]
```

### 1. どの fps でも目標 fps へ

出力側の時計 (例: 120fps) の各表示時刻を元のゲームの時間軸に写像し、「その瞬間の絵」を作ります。
元が 37fps でも、揺れていても、出力は常に等間隔です。

```
ゲーム   A──────────────B────────────────────C        (不規則な間隔)
出力     │  ▲    ▲    ▲ │  ▲    ▲    ▲    ▲  │        (等間隔の表示時刻)
         │ .31  .62  .93│ .18  .42  .66  .90 │        ← A→B, B→C 間の位置 t
```

### 2. GPU ⇄ NPU 閉ループ協調 (独自)

| 担当 | やること | 時間 |
|---|---|---|
| **GPU** | 時間中心の対称ブロックマッチング (fp16)、合成、表示時刻指定 | 約 1〜2ms |
| **NPU** | KamiFG 独自のモデル **KFlowNet** が GPU の動きを受け取り、境界・外れ値・細かいズレを補正。隠れる/現れる領域のマスクも推定 | 約 2.3ms |

NPU の補正結果は、次のフレームの GPU 探索の出発点として戻されます (閉ループ)。
GPU は軽い探索で正確な動きにたどり着き、NPU は GPU が苦手な所だけを直します。
NPU が間に合わないフレームは GPU だけで即座に生成するため、待ちは発生しません。

```mermaid
sequenceDiagram
    participant G as GPU
    participant N as NPU (KFlowNet)
    G->>G: フレーム n の動き探索
    G->>N: 動きの下書き + 2 フレーム
    N->>N: 補正 (約 2.3ms)
    N-->>G: 補正済みの動き
    G->>G: 合成 (補正済みの動きも候補に)
    G->>G: フレーム n+1 の探索は補正済みの動きから開始
```

**KFlowNet**: KamiFG 専用に設計・学習した独自ネットワーク (約 37 万パラメータ)。
端末上で QNN の FP16 グラフとして直接構築し、2 回目以降はキャッシュから即起動します。

### 3. ピクセルごとの候補選択

各ピクセルで次の候補を試し、前後のフレームが最もよく一致するものを採用します。
存在しない絵を作らないので、HUD や文字はくっきり、ゴーストや崩れが出にくくなります。

**3 フレーム静止ロック (独自)**: 3 枚のフレームで同じ位置・同じ色のピクセルは HUD・文字・メーターと
判断し、動く背景から描き直さずに固定します。速度計の数字やメーターの目盛りが崩れません。

```mermaid
flowchart TB
    P((ピクセル)) --> Z["動きなし<br/>(HUD・静止部分)"]
    P --> GF["GPU の動き"]
    P --> NF["NPU の動き"]
    P --> B["境界の近傍ベクトル<br/>(物体の縁)"]
    Z & GF & NF & B --> S{"前後フレームの<br/>一致度で選択"}
    S --> O["出力ピクセル"]
```

### 4. 軽さと省電力

- 静止したピクセルは高速経路 (候補探索を省略)
- 動きのない場面は生成そのものを停止
- GPU だけで十分な場面では NPU を休ませる (信頼度ゲート)
- NPU が効かないゲームでは NPU を自動停止
- 発熱を検知すると NPU / GPU の負荷を段階的に下げる

### クオリティ

| クオリティ | 内容 |
|---|---|
| 軽量 | 最小の探索。省電力重視 |
| バランス | + 物体の縁の修復 |
| 高クオリティ | + 生成フレームのシャープ再標本化 (Catmull-Rom)。実フレームと同じ鮮明さ |
| 最高クオリティ | + パッチ整合選択 (周辺パッチで候補を評価し、ちらつきを除去)。「神」プリセット |

### その他の機能

- **OpenGL ES 対応**: EGL サーフェスを AImageReader に差し替え、ゼロコピーで Vulkan に取り込んで同じエンジンで補間
- **HDR モード** (アプリごと・オン/オフ): SDR 映像を HDR (HLG / BT.2020) に変換し、起動中だけ画面を HDR 表示に。
  白の明るさ (ペーパーホワイト)・ピーク輝度・ハイライトの伸び・ガンマ・コントラスト (S 字)・彩度を調整可能。
  パネルの対応に合わせて HLG / HDR10 (PQ) を自動選択
  補間をしていない時も常に HDR。ゲーム中は HUD をタップして HDR をリアルタイム調整・保存
- **エラスティック・タイムライン** (独自): ゲームが一瞬引っかかったとき、止まった後に動きを飛ばさず、少し速めて (1.25 倍) なめらかに追いつく
- **ちらつき抑制** (任意): 実フレーム 2 枚の間で生成する全フレームに同じ動きの選択を使い、生成フレーム同士のちらつきを抑える
- **NPU ランタイムの自動選択**: 端末内蔵の QNN を優先し、アプリからの利用を拒否する機種では同梱の QAIRT で再試行
- **リフレッシュレート固定** (アプリごと): 起動中だけ画面を指定 Hz に固定し可変リフレッシュを無効化。60/120fps の頭打ちを防止
- **HUD**: 元の FPS → 補間後の FPS、倍率、生成割合、画面 Hz、NPU/GPU 時間、消費電力 (項目ごとに切替)
- **設定アプリ**: アプリごとの設定、プリセット、クイック設定タイル、モニター、セルフテスト、起動時のアップデート確認 (ワンタップ更新)。
  アプリは常駐せず、HUD は KamiFG を設定したゲームの実行中だけ表示

実測 (Snapdragon / Adreno 829、1440×3168 / 120Hz): 実フレームあたり GPU 約 1〜2ms、生成 1 枚あたり約 1〜2ms、NPU 約 2.3ms。

### 使い方
1. Releases の `KamiFG-<version>.zip` を KernelSU / Magisk / APatch でインストールして再起動 (アプリも自動でインストールされます)
2. KamiFG アプリでゲームを選び、プリセット (例: 「神」) を選んで保存
3. ゲームを起動。状態タブの「セルフテスト」で端末上の動作を確認できます

ログ: `logcat -s kamifg`

### ビルド
必要: Android SDK + NDK 27、clang/lld、glslangValidator、spirv-opt (任意)

    GLSLANG=glslangValidator SPIRV_OPT=spirv-opt ./build-all.sh   # -> dist/KamiFG-<ver>.zip / .apk

Qualcomm AI Runtime (ヘッダと HTP ランタイム) は初回ビルド時に `tools/fetch-qairt.py` が公開 SDK から
必要なファイルだけ取得します。端末に QNN ランタイムがある場合はそちらを優先します。

---

## English

Interpolates any — even fluctuating — source frame rate up to the frame rate you choose, splitting
the work between the GPU and the NPU for few artifacts, low cost and native-like smoothness.

```mermaid
flowchart LR
    G["Game<br/>Vulkan / OpenGL ES"] --> H["KamiFG hooks"]
    H --> ME["GPU block motion search"]
    ME -->|draft motion| N["NPU: KFlowNet refines"]
    N -.->|refined motion fed back| ME
    ME --> W["GPU per-pixel synthesis"]
    N --> W
    W --> P["Display-timed pacer"] --> D["Display (target fps, up to 144 Hz)"]
```

- **Any fps → target fps**: each output tick is mapped onto the source timeline and the frame for
  that instant is synthesised, so output is evenly paced whatever the source cadence.
- **Closed GPU ⇄ NPU loop**: the GPU's time-centred symmetric block search (fp16) is refined on the
  NPU by KamiFG's own model **KFlowNet** (~370k params, built on the device as an FP16 QNN graph,
  ~2.3 ms), and the refined motion seeds the GPU search of the next pair. The GPU covers instantly
  whenever the NPU is late.
- **Per-pixel candidate selection** (zero / GPU / NPU / boundary vectors) by two-frame agreement:
  crisp HUDs, no invented content. A **three-frame static-overlay lock** keeps HUD digits and gauges
  intact over fast-moving scenery. Quality: sharp Catmull-Rom resampling; Ultra: patch-consistency
  selection.
- **Efficiency**: still-pixel fast path, static-scene skip, confidence-gated NPU, thermal-aware load.
- **OpenGL ES** (zero-copy AImageReader → Vulkan), per-app **HDR mode** (SDR → HLG/BT.2020, also while nothing is generated; live tuning from the HUD),
  (HLG or HDR10/PQ by panel) with paper white, peak, highlight boost, gamma, contrast and saturation controls, per-app **refresh-rate lock** (VRR off), **HUD** with source/output fps and power, in-app updates.
- **Elastic timeline**: after a game hitch, motion eases back in (runs 1.25x until caught up) instead
  of skipping ahead.
- Optional **anti-shimmer** (one motion choice per real-frame pair); the NPU runtime falls back to the
  bundled QAIRT when a device's own QNN refuses app sessions.

Install the release zip with KernelSU/Magisk/APatch and reboot, then pick a game and a preset in
the KamiFG app. Build: `./build-all.sh`. Logs: `logcat -s kamifg`.

## License

**Source-available, not open source.** Copyright (c) 2026 Rakkashin. All rights reserved.
Using, copying, modifying or redistributing any part of this project (code, shaders, model
weights) requires prior written permission from Rakkashin. Official release builds may be
installed on your own device for personal use. See [LICENSE](LICENSE).

ソースは閲覧用に公開していますが、オープンソースではありません。コード・シェーダー・モデルの
利用、複製、改変、再配布には事前に Rakkashin の書面による許可が必要です (詳細は LICENSE)。

Author: Rakkashin
