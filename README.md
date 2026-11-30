# 大規模言語モデル講座2 2026 — 最終課題コンペティション 解法・実装

東京大学 松尾・岩澤研究室「[大規模言語モデル講座2 2026](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/large-language-model-advanced/)」最終課題コンペティションの解法・実装。

日本語Wikipediaを対象としたマルチホップ質問応答に取り組んだ。密検索と疎検索を組み合わせたハイブリッド検索（Hybrid）を基に、本文中の記事名を手がかりとする二段階検索（Two-hop）を実装した。また、検索結果に整合する教師データを用いてQwen3.5-0.8Bの追加学習を行った。

- 学習済みモデル：[Akikukeo1/llm2-2026-rag-qwen3.5-0.8b-sft](https://huggingface.co/Akikukeo1/llm2-2026-rag-qwen3.5-0.8b-sft)

## Notebookの構成

1. [`rag_dev_lab.ipynb` | 検索手法の比較・評価（v1）](rag_dev_lab.ipynb)<br>
   JEMHopQAのtrainを学習用と開発評価用に分割し、Ruri単体・Hybrid・Two-hopの検索性能と回答精度を比較する。

2. [`rag_dev_lab_v2_2.ipynb` | 生成条件の最適化・追加学習（v2.2）](rag_dev_lab_v2_2.ipynb)<br>
   v1の検索結果を引き継ぎ、生成条件の最適化と教師データの構築を行う。LoRA SFTによる回答精度の改善を検証し、マージ済みモデルを保存する。

3. [`rag_submission_sft_twohop_r1.ipynb` | 本番検索・推論](rag_submission_sft_twohop_r1.ipynb)<br>
   Two-hop検索とv2.2で学習したモデルを組み合わせ、提出ファイル `submission.json` を生成する。

## 開発手法

```mermaid
flowchart TD
    Q[Question] --> R[Ruri v3]
    Q --> B[BM25]
    R --> F[RRF]
    B --> F
    F --> C[Ruri reranker]
    C --> H[Article-title expansion]
    H --> D[Up to 10 chunks]
    C --> D
    D --> G[Qwen3.5-0.8B / SFT]
    G --> A[Answer + evidence chunk ID]
```

### 検索

意味的な類似性と語彙の一致を相互に補うため、Ruri v3 310MとBM25を併用した。各検索の上位100件をRRF（k=60）で統合し、Ruri v3 reranker 310Mで上位50件をリランクする。

質問文だけでは検索しにくい関連記事を取得するため、第一ホップで取得したチャンクの本文に含まれる記事名を手がかりに追加検索する。全記事タイトルとの高速な文字列照合にはAho–Corasick法を用いる。

第一ホップの上位5チャンクに出現する記事名を検出し、参照元の順位に応じて最大5記事を選ぶ。各記事からBM25スコア上位6チャンクを取得し、元の質問で再リランクする。第一ホップの上位5件を維持した上で第二ホップの候補を追加し、不足分は第一ホップの残りの候補で補う。重複を除いた最大10チャンクを生成モデルに渡すことで、追加検索による有用な根拠の脱落を抑える。

### 追加学習

取得した資料から正しい回答と根拠チャンクIDを選択する能力を改善するため、検索結果に整合した教師データを構築した。

JEMHopQAとJSQuADから、実際の検索結果に正解記事と正解文字列が含まれる例を機械的に抽出した。JEMHopQAでは導出情報の文字列も照合した。

学習時と推論時の入力分布の乖離を抑えるため、正解チャンクの強制挿入は行わず、実際の検索結果をそのまま用いた。条件を満たす最初のチャンクIDを根拠選択の弱教師信号とした。

候補2,067件のうち1,605件が採用条件を満たし、1,200件（JEMHopQA 88件、JSQuAD 1,112件）を学習に使用した。LLMによるデータ合成は行っていない。

質問と検索資料を損失計算の対象から除外し、回答と根拠チャンクIDを含むJSONの生成部分のみを学習した。

| 学習設定 | 値 |
| --- | --- |
| ベースモデル | Qwen3.5-0.8B |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| 学習率 / スケジューラ | 1e-4 / cosine |
| エポック数 / 実効バッチサイズ | 2 / 8 |
| 最大系列長 | 6,144トークン |
| オプティマイザ / 計算精度 | AdamW / FP16 (T4) |
| シード | 42 |

学習後はLoRAアダプターをベースモデルにマージした。推論にはgreedy decoding、最大生成128トークン、thinking無効、JSON構造化出力を用いた。

## 評価結果

JEMHopQAのtrainからシード42で抽出した120問を開発評価に用い、学習から除外した。以下は開発評価における回答EM（正規化後の完全一致率）。

| 生成条件 | Hybrid | Two-hop |
| --- | ---: | ---: |
| 初期条件 | 4.17% | 5.83% |
| プロンプト・生成設定の変更後 | 13.33% | 12.50% |
| LoRA SFT後 | 36.67% | **40.83%** |

Two-hopではSFTによってEMが28.33ポイント改善した。回答が正解し、かつ選択した根拠チャンクに正解文字列が含まれる割合も3.33%から22.50%に上昇した。一方、検索結果に正解文字列が含まれる割合はHybridの47.50%に対してTwo-hopは43.33%であり、第二ホップの候補選択には改善の余地がある。

## 今後の課題

- 第二ホップの候補選択：第一ホップと第二ホップの候補を固定の配分で採用するのではなく、関連度に応じて採用するチャンク数を調整する。
- 学習データの改善：正解を含まない検索結果も学習に取り入れ、根拠が不足している場合に回答を控える能力を改善する。
- 汎化性能の検証：開発時のモデル選択に使用していない評価データで性能を検証する。

## 実行方法

1. Google ColabでT4 GPU、ランタイムバージョン2026.07を選択する。Google Driveの空き容量は15 GB以上を推奨する。
2. 運営配布データセットへのアクセス権を取得し、Colabのシークレットに `HF_READ_TOKEN` を登録する。
3. [Notebookの構成](#notebookの構成)に記載した順に実行する。

出力ディレクトリ構成：

```text
MyDrive/
├── LLM2_dev_lab/
│   ├── 4da1916ad6d5addf9c14/
│   └── v2_c1a610d872f2f9362de1/
│       ├── merged_model/
│       ├── model_complete.json
│       └── status.json
└── LLM講座最終コンペ_work/
    └── sft_twohop_r1/
        └── submission.json
```

実行IDが変わった場合は、学習Notebook内の `PREV` の全定義箇所と、提出Notebook内の `source` を対応する実行の保存先に変更する。検索キャッシュのハッシュ値が一致しない場合は新しい作業ディレクトリを使用する。

## 使用モデル・データセット

| 用途 | 取得元 |
| --- | --- |
| 生成 | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| 密検索 | [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) |
| リランク | [cl-nagoya/ruri-v3-reranker-310m](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m) |
| 学習・開発評価 | [JEMHopQA](https://github.com/aiishii/JEMHopQA) |
| 学習 | [JSQuAD v1.3 / JGLUE](https://github.com/yahoojapan/JGLUE) |
| コーパス・インデックス | [運営配布Wikipediaデータセット](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) |

開発時のデータセットのリビジョン：

- JEMHopQA: `fed5024f4f39f02727e699cb7ccb67935a779a5a`
- JSQuAD: `6f071c09316baae89c3d083a90985b4b1cb9968c`
- 配布コーパス: `e8041a0494e1583fac9eac42699df44619cf84a3`

再現時は初期開発Notebookの `JEM_REVISION` と `CORPUS_REVISION` を上記に設定する。JSQuADのリビジョンは学習Notebookが取得時に記録する。

## 開発について

設計の検討・コード生成・デバッグにAIを利用した。
データ処理・学習・推論はGoogle Colab上で実行した。

本リポジトリは個人の参加成果であり、運営の公式リポジトリではない。
