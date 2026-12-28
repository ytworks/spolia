<!-- Japanese translation of README.md. The two files are updated in the same
     commit; for drift, diff against the last commit that touched this file. -->
# spolia

[![CI](https://github.com/ytworks/spolia/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/spolia/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)

[English](README.md) | **日本語**

**結合ポケットを全体として覆う 3〜5 個のフラグメントの「組」を見つける**ツールです。
対象はコマーシャルなフラグメントライブラリ — Enamine のものでも、手元にある任意の
SMILES/SDF セットでもかまいません。spolia は各フラグメントを AutoDock Vina で一度だけ
ドッキングし、その後セット選択を行います。選択は、符号化された探索空間が予算に収まる
場合には網羅探索し、収まらなかった場合には「収まらなかった」と明示します。出力は、
フラグメントの連結（linking）や融合（merging）の出発点として使える、相補的なフラグメント
セットのランキングです。単一の「最良ヒット」ではなく、連結済みの分子でもありません。

spolia は AI エージェントから駆動されることを前提に作られています。stdout は常に
ちょうど 1 個の JSON オブジェクトであり、終了コードは安定していて文書化されており、
各ステージは冪等かつ再開可能で、`spolia schema --json` が CLI 全体を呼び出し側に
記述します。人間が読む出力は `--text` です。

> **ステータス: v0.1.0、未リリース。** タグを打っていないため、PyPI にも ghcr.io にも
> まだ何も公開されていません — ソースからインストールしてください。安定を保証して
> いるのは CLI の契約、すなわち stdout の 1 個の JSON オブジェクト、終了コード、
> そして `spolia schema --json` です。Python API は安定しておらず、変更されます。

エージェントから spolia を駆動する場合は、[`AGENTS.md`](AGENTS.md) が契約です。この
README は手法の説明です。

## 1 回の実行で得られるもの

実測例の第 1 位は、異なる 3 領域を占め、空洞のボクセルの 64.07% を覆いました。
3 フラグメントを連結した場合の推定重原子数は 36 で、lead-like の上限 25 を超えます。
以下は `report.json` の抜粋です。

```json
{
  "score_per_fragment": 8.6325,
  "feasible": true,
  "fragments": [
    {"smiles": "O=C(O)c1ccc(Cl)cc1", "inter": -5.738, "ligand_efficiency": 0.5738, "subpocket": 0},
    {"smiles": "CC(C)(O)c1ccccc1", "inter": -5.229, "ligand_efficiency": 0.5229, "subpocket": 2},
    {"smiles": "c1ccc2ncccc2c1", "inter": -7.031, "ligand_efficiency": 0.7031, "subpocket": 3}
  ],
  "terms": {"quality_sum": 23.3974, "overlap_penalty": 0.0,
            "subpocket_coverage": 1.0, "link_coverage": 1.0, "voxel_coverage": 0.6407},
  "geometry": {"clashes": 2, "min_centroid_dist": 6.476, "subpockets": [0, 2, 3]},
  "implied_linked": {"heavy_atoms": 36, "approx_mw": 479.0, "lead_like_limit": 25,
                     "exceeds_lead_like": true}
}
```

**2026-12-28 にローカルの Linux コンテナで実測**しました。`docker/smoke.json` の
1IEP ポケットとボックス、`fixtures/library/fragments40.smi` を使い、
`exhaustiveness = 16`、`set_size = 3`、`per_subpocket = 8`、シード 42 に設定しました。

| 処理 | 結果 |
|---|---|
| 読み込みと準備 | 40 件中 10 件を除外し、異なる 30 分子を準備。受容体は 1,154 原子 |
| ドッキング | Vina の 598 ポーズを保存。失敗は 0 件 |
| 候補選別 | `max_affinity` で 93 件を除外。5 領域中 4 領域の候補 31 件と未割り当て 2 件を合わせて 33 件を選別 |
| 探索 | 異なる 2,607 通りを評価。制約違反 2,261 件、修復 0 件。多様な 30 セットを保持 |
| レポート | 上位 10 セットを JSON、Markdown、HTML で出力 |

初回のドッキングまでが 125.2 秒、キャッシュを再利用した 2 回目のレポート出力までが
2.3 秒でした。コンテナの起動時間と並行テストの負荷を含みます。これは 1 つの
ポケットでの動作確認で、予測精度は評価していません。

## インストール

**ソースから — 現在動く経路です。**

```bash
git clone https://github.com/ytworks/spolia && cd spolia
uv venv && uv pip install -e ".[chem,vina]"
spolia doctor --json
```

AutoDock Vina の PyPI ホイールは **x86_64 専用**です。arm64 Linux や Apple Silicon
では、extras から `vina` を外して下記のコンテナを使うか、conda-forge から Vina を
入れてください。conda-forge は linux/amd64、linux/arm64、macOS をカバーしています。

**コンテナ（ローカルでビルド）。**

```bash
make image        # docker build -f docker/Dockerfile -t spolia:dev .

docker run --rm --user $(id -u):$(id -g) \
  -v "$PWD/work":/work \
  -v /data/enamine:/data/library:ro \
  spolia:dev doctor --json
```

イメージは上記の理由から conda-forge の一貫した RDKit + Boost + Vina スタックを
同梱し、さらに `OMP_NUM_THREADS` などを 1 に固定しています。そうしないと N 個の
ドッキングワーカーがそれぞれ自前の BLAS プールを立ち上げてしまいます。

> **まだ何も公開していません。** リリースタグを打っていないため、PyPI パッケージも
> `ghcr.io` イメージも存在しません。
> [`.github/workflows/release.yml`](.github/workflows/release.yml) が最初の `v*`
> タグで両方を公開します — PyPI は trusted publishing で、イメージは provenance と
> SBOM 付きのマルチアーキテクチャ版を `ghcr.io/ytworks/spolia` へ。それまでは
> ソースか、イメージの自前ビルドでお願いします。

どちらの経路を取ったとしても、「環境が正しいか」を確かめる正式な手段は `doctor` です。
Vina バックエンド、ケモインフォマティクススタック、cgroup を考慮したコア数、空き
ディスク、そしてマウントしたファイルシステムで SQLite WAL が動くかを確認します。
NFS では動きません。これはドッキング実行の 9 時間目に気づくのではなく、先に知って
おく価値のある事実です。

`doctor` の指摘のうち 1 つは、ソースインストールでは**出て当然**であり、依存関係の
欠落では**ありません**。BLAS/OpenMP のスレッド数が固定されていないという理由で
終了コード 6 を返します。これは性能面のガードです。スレッド数を焼き込んである
コンテナを使うか、次を実行してください。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## クイックスタート

2 つの入力はあなたが与える必要があり、spolia はどちらも捏造しません
（[科学的な注意点](#科学的な注意点)を参照）。

1. **フラグメントライブラリ。** <https://enamine.net/fragments> からダウンロードした
   Enamine のフラグメント SD ファイル、あるいは任意の `.sdf` / `.smi` セット。spolia は
   ライブラリを自動取得しません。無人のダウンロードは HTML のログインページを
   `.sdf` という名前で保存してしまい、それは失敗するよりも悪い結果です。
2. **ドッキングボックス** — 中心と大きさ。spolia には設計上、ポケット検出もボックス
   計測もありません。捏造したボックスは、自信に満ちた無価値な結果を生みます。

```bash
spolia config init \
  --library-sdf /data/library/Enamine_Fragment_Library.sdf \
  --receptor-pdb /data/receptor/7xyz.pdb \
  --center-x 12.4 --center-y -3.1 --center-z 8.8 \
  --size-x 22 --size-y 22 --size-z 22 \
  --set-size 3 --json

spolia status --json          # result.next_commands を読む
spolia run --config spolia.toml --json
```

`spolia status` は読み取り専用で、workdir のロックを取らず、別プロセスがドッキング
途中でも動き、常に答えを返します。空のディレクトリで尋ねると `next_commands` は
空で返り、代わりに各ステージについて理由を説明します。

```json
{"stage": "receptor-prepare",
 "reason": "box_not_provided",
 "hint": "Ask the human for the docking box, then: spolia receptor prepare
          --pdb <file> --center-x <X> ... Do not infer the box from the PDB."}
```

これがループです。`status` を実行し、言われたことを実行し、繰り返す。このループは
停止します — 提案すべきものが無くなったとき、すべてのステージが `blocked[]` に、
理由と、コマンドまたは人間への質問を名指しする `hint` を伴って現れます。

これでパイプラインは動きます。次に読むべきものは:

| あなたが… | 読むもの |
|---|---|
| 手法が妥当かを判断したい | [仕組み](#仕組み) → [セットの選び方](#セットの選び方) → [この既定値の理由](#この既定値の理由) → [科学的な注意点](#科学的な注意点) |
| エージェントやスクリプトを書く | [`AGENTS.md`](AGENTS.md)、次に `spolia schema --json`。`--help` をパースしないこと。 |
| フラグを 1 つ調べたい | [`docs/cli.md`](docs/cli.md) または `spolia schema --json` |

## 仕組み

```
[fragment SDF/SMI] --import--> [SMILES manifest] --prepare--> [ligand pdbqt cache]
                                                                      |
                                                                      v
[PDB + box] --receptor prepare--> [receptor pdbqt] --+--> Stage A: dock all
                                                     |      (maps computed once)
                                                     |              |
                                                     |              v
                                                     |      [pose cache: SQLite]
                                                     |              |
                                                     +--> [sub-pockets] --+
                                                                          |
                                                                          v
                                                          Stage B: k-set selection
                                                                          |
                                                                          v
                                            JSON / Markdown / HTML / CSV / SDF /
                                                    receptor-plus-fragments PDB
```

**Stage A** は分子ごとにポーズを保存します。`dedupe_by = "none"` のときは
同一分子の各行に元の ID を保持し、準備とドッキングを 1 回にまとめます。
リガンドごとにシードを固定した Vina に計算済みマップを読み込みます。
consensus 用の Vinardo はワーカー内で再利用します。新しい座標は既定で
Zstandard 圧縮します。既存の非圧縮データも読み取れ、スキーマ v1 は
書き込み時または `spolia cache migrate` で更新されます。

**Stage B** は保存済みポーズを再利用します。選択とエクスポートには
ドッキング時と同じ設定を指定してください。

**コンセンサス採点**では、`--score-fn consensus` を指定すると、Stage A で保存する
Vina の全ポーズを座標を固定したまま Vinardo で再採点します。Stage B では両スコアが
有限であることを確認し、どちらかの分子間項が正のポーズを除外します。
`max_affinity` は Vina の値に、`min_in_pocket_frac` はポーズに適用します。
重複の除去や候補選別を始める前に、条件を満たす全ポーズのリガンド効率を加味した
品質をエンジンごとに順位付けします。最低を 0、最高を 1 とし、同点には平均順位、
対象が 1 件のときは 0.5 を割り当てます。両者の平均をセット採点まで維持します
（`quality_method = "mean_percentile_rank"`）。

この品質は対象集団内での相対値です。範囲が 0〜1 になるため、重みが同じでも
他の評価項目の影響が変わります。リガンド効率は `vina_ligand_efficiency` と
`vinardo_ligand_efficiency` に分け、`ligand_efficiency` は `null` とします。
各ポーズの両スコアが保存済みなら、既存のドッキング結果を再利用できます。

フラグメント単位の集計では、`best_inter` と `best_vina_ligand_efficiency` は
Vina の総スコアが最良のモード 0 を使います。`best_vinardo` と
`best_vinardo_ligand_efficiency` は再採点した全モードのうち Vinardo の分子間項が
最小のものを使います。両者のポーズは異なる場合があります。同一ポーズの値を
比較するには `describe --object dock` を使います。

## セットの選び方

k 個のポーズからなるセット `S` のスコア。報告されるのは `F(S)/k` です。

```
F(S) = Σ qᵢ(λ)                     pose quality, blended toward ligand efficiency
     − w_c · Σᵢ<ⱼ Φ(i,j)           soft overlap, normalized by the smaller fragment
     + w_s · C_sub(S)              distinct sub-pockets occupied
     + w_l · C_link(S)             connectivity of the bridgeability graph
     + w_m · Σᵢ<ⱼ [contacts ≥ t]   merge mode only
     + w_v · V(S)                  fraction of cavity voxels covered, default weight 0
```

**幾何判定**では、重原子間が 3〜6 Å で線分の内部を受容体が遮らない組を 1 つでも
見つけると架橋可能とします。合成可能性までは保証しません。衝突の hard モードは
許容数を超えた組を除外します。重なりの減点は soft モードに限ります。

**サブポケット**の既定経路 `receptor` では、26 方向のうち 20 方向以上が
遮られた空きボクセルを対象とします。浅いポケットでは `--min-blocked-rays` を下げ、
`spolia subpockets build` で領域を確認できます。連結した空洞を 6 近傍の経路に
沿って分割し、残した全ボクセルをいずれか 1 領域に割り当てます。各領域は
20 ボクセル以上で、同じ空洞の領域間は中心距離を 4.5 Å 以上に保ちます。
ポーズの重心が空洞内にあればそのボクセルのラベルを使い、外側なら 3 Å 以内の
最寄りの中心を使います。独立した空洞の数が `--max-pockets`（既定 8）を超えた
場合は上限を増やしてください。この場合と空洞がない場合、受容体経路の選択は
終了コード 7 を返します。

`poses` はスコアに依存するホットスポットを、`file` は指定した球を使います。
領域被覆率はセット内の異なるラベル数を k と検出領域数の小さい方で割った値です。
排他制約の可否には候補がある領域数を使います。ボクセル被覆率は受容体の空洞全体を
分母とし、重みが 0 でも計算します。空洞がないとき、別の経路では警告と `null` を
返します。重みが正の場合は空洞が必要です。
`subpockets build` が案内する次のコマンドは、キャッシュを再利用した場合も
設定したセットサイズ、経路、球ファイル、該当する格子設定を引き継ぎます。

**探索**では候補選別を一巡するごとに、先頭の領域を順送りにします。未割り当てのポーズは
各周の最後に選び、上限は領域ごとの枠の半分（切り捨て、最低 1 件）です。
分子ごとの上限は全領域と未割り当ての候補で共有します。
`--sampler auto` は組み合わせ数が `--bruteforce-budget`（既定
150,000）以内なら全探索し、各点を Optuna に記録します。制約違反を含む異なる
全点の評価が完了した場合のみ `optimality: proven` を返します。証明の範囲は
**候補リスト内**です。予算を超えると TPE を使い `not_proven` を返します。
`--compare` は主探索の設定にかかわらず、同じ試行数で TPE とランダム探索を比較します。
探索終盤の改善やランダム探索との同点についての警告も確認してください。

Python API で Optuna の試行を永続化した場合、再開時に完了済みの試行を再現し、
スコアを検証してサンプラーの状態を復元します。サンプラー、シード、初期試行数、
Optuna のバージョン、選択入力が一致する必要があります。旧形式の履歴や互換性の
ない履歴がある場合は新しい study を使います。保存済みポーズは再利用できます。

**一覧と出力**では、`dock ls` と `dock export` は現設定のライブラリとドッキング条件に
合う全シャードの結果を対象にします。`dock ls` はステータスで絞ってから総件数を数え、
指定ページを返します。既定では `best_inter` の昇順です。

`select show`、`select export`、`report build` の `--select-key` は小文字の
16 進数 16 桁の短縮 ID または `blake2b:` に続く小文字の 16 進数 32 桁の完全キーを
受け付けます。指定したキーが一致しなければエラーになります。完全キーが記録されて
いない旧形式の結果には短縮 ID を使います。キーの省略時と `describe --object set`
では現設定の結果を探し、該当する結果がなければ警告を出して最新の保存結果を使います。
実際のキーは `result.select_key` で確認できます。
`describe --object subpockets --id latest` は更新日時が最新の領域ファイルを選びます。

`report build --dry-run` は `report.manifest.json` を含む出力予定を返します。
`--no-include-poses` により出力対象がなくなる場合、プレビューと本実行は
どちらもファイルを書き込まずに終了コード 7 を返します。

## この既定値の理由

4 つの既定値が「当たり前の選択」と異なっており、それぞれ実測に基づく理由があります。
詳細と生の表は [`docs/benchmarks.md`](docs/benchmarks.md) にあります。

- **`--exhaustiveness 16`**。Vina の既定値 8 でも 32 でもありません。8 個のプローブ
  フラグメントにわたって、8 から 32 へ上げても最良スコアの改善は平均
  **0.001 kcal/mol**（最悪でも 0.006）で、計算コストは **3.9 倍**でした。探索は 8 の
  時点ですでに収束しています。16 は Rule-of-Three 空間の柔軟な側に 2 倍のマージンを
  残しつつ、測って無意味だった 32 の半分のコストで済みます。
- **`--num-modes 20 --energy-range 5.0`**。Vina の既定値 9 と 3.0 ではありません。
  既定値はエネルギーで切り捨てるため、被覆を目的とする手法がまさに見つけたい
  「別サイトのポーズ」を捨ててしまいます。
- **衝突カットオフ 3.0 Å**。4.0 ではありません。C–C 接触は 3.4 Å 付近、C–O は 3.2 Å
  付近なので、3.0 を下回るのは本物の相互貫入です。一方 4.0 Å のカットオフは、
  連結可能なフラグメント間で*欲しい* 3.4〜4.5 Å の接触を罰してしまいます。
- **ドッキングあたり `cpu = 1` を常に固定。** Vina は `cpu > 1` ではシードを固定しても
  ビット単位で再現しません。spolia は代わりにプロセス間で並列化し（こちらの方が
  高速でもあります）、すべてのシードを列挙インデックスではなく内容ハッシュから
  導出します。

## 科学的な注意点

JSON、Markdown、HTML の各レポートにも注意点を記載します。

- **プロトン化状態に注意してください。** 既定では読み込み時に中性化し、生理的 pH
  でのプロトン化状態は予測しません。指定した電荷を維持する場合は目的の化学種を
  用意し、`--no-neutralize` を指定してください。
- **セットスコアは予測された結合親和性ではありません。** Vina のスコアは別々の
  リガンドにわたって加算的ではありません。各スコアがすでに自身の脱溶媒和項と埋没
  表面積項を含んでいるため、足し合わせると二重計上になります。スコアは候補となる
  出発点を順位付けするものです。単位は kcal/mol ではなく、出力がこれを ΔG と
  ラベルすることはありません。
- **あなたはノイズフロアの内側で最適化しています。** Vina の実験値に対する誤差は
  2〜3 kcal/mol であり、重原子 8〜22 個のフラグメントのダイナミックレンジ全体は
  おおよそ −3.5 〜 −7.0 です。約 0.5 kcal/mol を下回る差は情報ではありません。
  だからこそ `select` は上位 30 セットを保持し、レポートは上位 10 件を表示するので
  あって、勝者を 1 つ指名したりはしません。
- **ドッキングはまさにこの領域で最も弱いです。** スコア関数が医薬品サイズのリガンドで
  校正されているため、MW 300 を下回ると濃縮能が劣化します。そのためリガンド効率に
  よる正規化が既定で有効で、`--score-fn consensus` による Vinardo コンセンサスも
  使えます — ただしこれはドッキングのキャッシュキーに焼き込まれる Stage A の
  オプションなので、切り替えは再選択ではなく**再ドッキング**を意味します。
- **フラグメントのセットは 1 個の医薬品らしい分子ではありません。** このスコアが
  仮定する中央値のフラグメントサイズ（重原子 16 個）では、k 個のフラグメントを
  3 原子リンカーで連結すると重原子は `16k + 3(k−1)` 個になります。k=3 で 54、
  k=5 で 92（MW 約 1220）で、lead-like の上限 25 に対する数字です。上記フィクスチャの
  第 1 位は推定重原子数 36 です。どのレポートもこれを出力します。セットは
  「相補的なサブポケットの仮説と成長ベクトルの地図」として読んでください。
- **レセプターは剛体です。** したがって「どのサブポケットが存在するか」は、あなたが
  与えたその 1 つのコンフォマーの性質です。

`--set-size` は 2〜8 を受け付けますが、有用な範囲は 3〜5 です（理由は上記のサイズの
話）。spolia は**連結も融合も行いません** — `--mode link|merge` はどのスコア項を
有効にするかだけを変え、`select export --format sdf` は各フラグメントを独立した分子
として書き出します。結合した生成物を書くことはありません。

## コマンド

パイプラインを実行・確認する 7 コマンドを示します。

| コマンド | 内容 | 必要 | 提供 |
|---|---|---|---|
| `library import` | 入力ライブラリを標準化・フィルタ・重複排除して SMILES マニフェストにする | — | `library_imported` |
| `library prepare` ⏳ | 3D コンフォマーと PDBQT ファイルを生成する | `library_imported` | `ligands_prepared` |
| `receptor prepare` | レセプター PDB とボックスをドッキング可能な PDBQT に変換する | — | `receptor_prepared` |
| `dock run` ⏳ | 準備済みの全フラグメントをボックスへドッキングする | `receptor_prepared`, `ligands_prepared` | `poses_cached` |
| `subpockets build` | サブポケット分解を構築し確認する | `receptor_prepared` | `subpockets_defined` |
| `select run` | キャッシュ済みポーズから最良の k-フラグメントセットを見つける | `poses_cached`, `subpockets_defined` | `sets_selected` |
| `report build` | 選択結果からレポート成果物を構築する | `sets_selected` | `report_built` |

⏳ は長時間かかるコマンドです。`spolia run` は **6 ステージ**を実行します。
サブポケットは選択の中で計算します。`spolia subpockets build` は任意の確認用
コマンドです。`poses` 経路では保存済みポーズも必要です。次に実行すべきコマンドは
`spolia status` で確認できます。

| グループ | 動詞 | 用途 |
|---|---|---|
| トップレベル | `status`, `doctor`, `schema`, `describe`, `version`, `run` | 状態と次のコマンド / 環境 / 機械可読な CLI 記述 / 1 レコードの全体 / バージョン / パイプライン全体 |
| `config` | `init`, `show`, `validate` | `spolia.toml` を書く / 解決後の設定をキー単位の出自付きで表示する / 副作用なしに検証する |
| `library` | `ls` | この workdir にインポート済みのライブラリ |
| `receptor` | `ls` | この workdir で準備済みのレセプター |
| `dock` | `status`, `ls`, `export` | 実行中の進捗 / フラグメントごとの結果とリガンド効率 / 上位ポーズを結合情報付き SDF で出力 |
| `select` | `ls`, `show`, `export` | 選択実行の一覧 / 1 セットの全体 / 1 セットを SDF・レセプター＋フラグメント複合体・PyMOL スクリプトで出力 |
| `cache` | `ls`, `stats`, `gc`, `clear`, `migrate` | 各ステージの中身 / サイズとポーズキャッシュが表す計算量 / 派生物の回収 / 指定ステージの消去 / 古い workdir の移行 |

複数の `ls` の結果からレコードを組み立てるのではなく、
`spolia describe --object {fragment,receptor,dock,set,run,subpockets} --id <id>`
を使ってください。

すべてのフラグ、型、既定値、`affects_cache_key` は、コードから生成される
[`docs/cli.md`](docs/cli.md) か `spolia schema --json` にあります。`--help` を
パースしないでください。

## 設定

PDB または mmCIF からファイル内の順番でモデル（1 始まり）と対象鎖を選べます。
出力する鎖 ID は PDB の 1 文字に収めます。水とその他のヘテロ残基は既定で除外し、
`keep_waters` や `keep_hetero` で残せます。代替位置は `first` で残基ごとに先頭を選び、
`none` で共通原子だけを残します。剛体の受容体、リガンドごとに 1 つの
コンフォマー、固定のセットサイズに対応します。

旧設定を使う場合は、`[library.prepare]` の `num_confs`（旧テンプレートの
`num_confs = 1` を含む）と `prune_rms`、`[receptor]` の `flex_residue`、
`[select]` の `set_size_max`、`[dock]` の `vina_bin` を削除してください。
`doctor` は `PATH` 上の Vina を確認します。`SPOLIA_VINA_BIN` の指定も不要です。
準備済みの剛体受容体とリガンドのキャッシュキーは維持されます。
試験的な `calibrate` コマンドは v0.1 の対象から外しました。既存の出力ファイルは残ります。

`dock.retries` は初回失敗後の追加試行回数です。`dock.max_failures = 0` で失敗件数の
上限を無効にしても、失敗率やエラー時の設定は有効です。`select.n_startup_trials` は
TPE の初期ランダム試行数を指定します。

`spolia config init` は、自分自身を説明する `spolia.toml` を書き出します。生成される
ものから抜粋します（コメントはツールが英語で出力するものをそのまま示します）。

```toml
# Precedence, highest first: CLI flag > SPOLIA_* env var > this file > default.
# `spolia config show --json` reports where every value came from.
schema_version = "1"

[library.import]
# Enamine fragment SD files are never fetched automatically: an unattended
# download yields an HTML login page saved as .sdf. Ask a human for the path.
input = ["/data/library/Enamine_Fragment_Library.sdf"]
rule_of_three = true

[receptor.box]
# Supplied by a human. spolia has no pocket detection and never guesses a box.
center = { x = 12.4, y = -3.1, z = 8.8 }
size = { x = 22.0, y = 22.0, z = 22.0 }

[dock]
exhaustiveness = 16       # measured: 32 buys ~0.001 kcal/mol for 3.9x cost
num_modes = 20            # not Vina's default 9: keeps alternative-site poses
energy_range = 5.0        # not Vina's default 3.0

[select]
set_size = 3
sampler = "auto"          # exhaustive when the space fits, else TPE
per_subpocket = 16        # lower to reduce the search space
min_blocked_rays = 20     # out of 26 directions, lower for shallower cavities
max_pockets = 8           # upper bound for receptor-derived regions
top_k = 30                # never a single winning set

[select.score]
le_blend = 0.5            # 0 = raw affinity, 1 = pure ligand efficiency
voxel_coverage_weight = 0.0   # reported, not optimized -- see docs
```

セクションは `project`、`library.import`、`library.prepare`、`receptor`、
`receptor.box`、`dock`、`select`、`select.score`、`select.constraints`、`report` の
10 個です。TOML と JSON のどちらでも動き、未知のキーは `did_you_mean` 付きの
ハードエラーになり、`--config -` は stdin から JSON を読みます。

`spolia schema --json` の各オプションは `affects_cache_key` を持ちます。これが true の
オプションを変更するとキャッシュ済みの作業が無効になり、`dock run` では数時間の
再ドッキングを意味することがあります。Stage B のオプション — スコアの重み、
`--set-size`、`--mode`、`--sampler`、`--compare` — はドッキングキャッシュに影響しません。

選択結果には受容体、ボックス、参照する各ドックの実行 ID と更新時刻を記録します。
再ドックでポーズが置き換わった場合や、旧形式の結果にこの記録がない場合も、
数値レポートは警告付きで参照できます。構造を出力するには、対象の設定で
`spolia select run --json` を実行し、保存済みのポーズから再選択してください。

## エージェントから spolia を駆動する

契約は [`AGENTS.md`](AGENTS.md) です。要点のみ:

- **stdout はちょうど 1 個の JSON オブジェクト**で、失敗を含むあらゆる終了コードで
  そうなります。コンパクトな 1 行、UTF-8、ANSI は決して含みません。キーは
  `schema_version`、`spolia_version`、`command`、`argv_digest`、`status`、
  `exit_code`、`run_id`、`workdir`、`started_at`、`finished_at`、`duration_s`、
  `result`、`artifacts`、`warnings`、`next` です。
- **人間向けの出力は stderr に出ます。stderr をパースしないでください。** stdout が
  TTY でないときは `--json` が暗黙に有効です。
- `envelope.exit_code` は常にプロセスの終了ステータスと一致します。終了コードは
  安定した 14 種、エラーコードは 30 種です。対話的なプロンプトは存在せず、入力を
  待つことはありません。
- `result.next` と `status` の `result.next_commands` が次の一手を教えます。自分で
  推測するのではなく、これを使ってください。
- 警告は終了コード 0 です。どのセットであれ「最良」として報告する前に、
  `warnings[]` と `result.search.optimality` を読んでください。

完全なプロトコル — ループ、終了コードの表、長時間実行のシャーディング、人間に
尋ねなければならない 2 つの入力 — は [`AGENTS.md`](AGENTS.md) にあり、機械可読な
形式は `spolia schema --json` です。

## ドキュメント

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | エージェント呼び出し側のためのプロトコル。あなたがエージェントならここから。 |
| [`docs/benchmarks.md`](docs/benchmarks.md) | 既定値の根拠となった実測値と、その再現方法。 |
| [`docs/cli.md`](docs/cli.md) | 全フラグのリファレンス。*生成物 — 手で編集しないこと。* |
| [`docs/errors.md`](docs/errors.md) | すべてのエラーコードと復帰コマンド。*生成物。* |
| [`docs/schema/cli.v1.json`](docs/schema/cli.v1.json) | 機械可読な機能記述。*生成物。* |
| [`docs/schema/envelope.v1.schema.json`](docs/schema/envelope.v1.schema.json) | stdout エンベロープの JSON Schema。 |

## 開発

```bash
make install    # uv pip install -e ".[chem,vina,dev]" を .venv へ
make check      # CI がプルリクエストで実行するもの: lint + 高速テスト
make test-all   # 実ドッキングを含む (-m vina)
make schema     # コミット済みのスキーマ・ドキュメント成果物を再生成
make fmt        # ruff の自動修正とフォーマット
make image      # このアーキテクチャ向けにコンテナをビルド
```

テストにはマーカーが付いています。`chem` は rdkit/meeko を必要とし、`vina` は実際の
ドッキングバックエンドを必要とします。CI はプルリクエストで `-m "not vina"` を実行し、
nightly ワークフローは 40 フラグメントのフィクスチャでのパイプライン全体を含め
すべてを実行します。

最初のプルリクエストの前に知っておく価値のあるルールが 2 つあります。
**`docs/` 配下の 4 つの生成物は決して手で編集しないこと** — `make schema` を実行して
ください。CI が差分で失敗します。そして **`README.md` を変更したら、同じコミットで
[`README.ja.md`](README.ja.md) も更新するか、さもなくば触らないこと**。両者の同期は
ツールではなく、このルールで保たれています。

## コントリビューションとプロジェクトの成熟度

v0.1.0 の時点では、この 2 つは同じ問いです。したがってこの節がコントリビューション
ガイドであり、`CONTRIBUTING.md` はまだありません。

実際に固定されているのはエージェント向けの契約であり、それは意志ではなくテストに
よって固定されています — エンベロープは全域的（`test_envelope_is_total.py`）、
すべてのエラー hint は本当に実行できるコマンドを名指しし
（`test_hints_are_followable.py`）、`--dry-run` に副作用はなく
（`test_dry_run_purity.py`）、内部エラーを返す経路は存在せず
（`test_no_internal_errors.py`）、`status` のループは停止し
（`test_status_loop.py`）、生成ドキュメントはコードから乖離できません
（`test_schema_drift.py` と必須の CI ゲート）。CI は Python 3.11 / 3.12 / 3.13 で実行し、`src/spolia/{cli,core,config}` に
カバレッジの下限を強制しています。mypy は advisory 実行です。

パッチを送る場合は:

- まず `make check` を実行してください。
- `docs/` 配下の生成ファイルを手で編集せず、`make schema` を実行してください。
- 新しいエラークラスには必ず一意な `code`、`exit_code`、そして実行可能なコマンドを
  名指しするか人間に尋ねるよう促す空でない `hint` が必要です。
  `tests/test_errors.py` がこれを強制します。
- `src/spolia/cli/*` にサイエンスは入れません。パースし、1 つのサービス呼び出しに
  委譲し、エンベロープをシリアライズするだけです。
- `CACHE_KEY_ALGO_VERSION` の意図的な引き上げを伴わずに `tests/test_hashing.py` の
  `GOLDEN` を変更しないでください。既存ユーザー全員のキャッシュを無効化します。
- セキュリティの問題は公開 issue ではなく、GitHub の private vulnerability
  reporting から報告してください。

論文はありません。リポジトリとコミット SHA を引用してください。

## ライセンスと、spolia が同梱しないデータ

Apache-2.0。[LICENSE](LICENSE) を参照してください。

**フラグメントライブラリは spolia に同梱されていません。** 各ベンダーの条件に従って
ダウンロードしてください。Enamine はフラグメントライブラリを
<https://enamine.net/fragments> で公開しています。Enamine は Enamine Ltd. の商標で
あり、本プロジェクトは Enamine と提携関係にも推奨関係にもありません。

同梱のフィクスチャにライセンス対象データは含まれません。`fixtures/library/` は特定の
コードパスを通すために選んだ手書きの分子であり、`fixtures/receptor/pocket.pdb` は
PDB エントリ 1IEP から切り出したポケットで、RCSB の座標を変更せずに使っています。

---

英語版が正典です。内容が食い違っている場合は [README.md](README.md) が優先します。
