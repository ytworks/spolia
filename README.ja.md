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

ランキングされたセット 1 件を、`report.json` に現れるかたちで（一部省略）:

```json
{
  "score_per_fragment": 8.0848,
  "feasible": true,
  "fragments": [
    {"smiles": "O=C(O)c1ccc(Cl)cc1",   "inter": -5.636, "ligand_efficiency": 0.5636, "subpocket": 1},
    {"smiles": "c1ccc(-c2cc[nH]n2)cc1", "inter": -5.501, "ligand_efficiency": 0.5001, "subpocket": 1},
    {"smiles": "c1ccc2ncccc2c1",        "inter": -6.905, "ligand_efficiency": 0.6905, "subpocket": 2}
  ],
  "terms": {"quality_sum": 23.0545, "overlap_penalty": 0.8,
            "subpocket_coverage": 1.0, "link_coverage": 0.5},
  "geometry": {"clashes": 2, "min_centroid_dist": 7.241, "subpockets": [1, 1, 2]},
  "implied_linked": {"heavy_atoms": 37, "approx_mw": 492.0, "lead_like_limit": 25,
                     "exceeds_lead_like": true}
}
```

このレコードが考え方のすべてです。3 個のフラグメント、それぞれがどこに座るか、
それぞれが何を寄与しているか、そして「これらを連結すると重原子 37 個の分子になる」
という明示的な警告 — k=3 ですでに lead-like を超えています。

**2026-12-10 時点の実測値**。`main` の `4f90aff`、128 コアのホストにソースから
インストールした環境で、`fixtures/library/fragments40.smi` を
`fixtures/receptor/pocket.pdb`（1,154 原子の 1IEP ポケット）へ、`set_size = 3`、
他はすべて既定値でドッキングしたものです。

| ステージ | 結果 | 時間 |
|---|---|---|
| `library import` | 40 件読み込み → **30 件採用**（10 件を除外: 重原子数の下限で 5、TPSA で 3、logP で 1、元素で 1。パース失敗 0、重複 0） | 0.1 秒 |
| `library prepare` | 30 リガンドを 3D 化し PDBQT 出力、失敗 0 | 0.5 秒 |
| `receptor prepare` | 1,154 原子 | 1.0 秒 |
| `dock run` | 30 フラグメント → **594 ポーズ**、失敗 0、30 ワーカーで 5.7 リガンド/秒（うち 2.5 秒はアフィニティマップの計算: 20 ファイル、ワーカーあたり 29 MiB 常駐） | 13 秒 |
| `subpockets build` | レセプターから **サブポケット 5 個**、うち **ショートリストのポーズを含むのは 2 個** | — |
| `select run` | 594 ポーズ → `max_affinity` で 71 件却下 → **32 件をショートリスト**。符号化された空間は **4,960 点**で網羅探索（`optimality: proven`）、4,960 試行のうち 4,913 が実行不能解、**多様性フィルタ後 19 セット**を保持 | 61 秒 |
| `report build` | 上位 10 セットを `json` + `md` + `html` で出力 | 0.3 秒 |

**全体で 76 秒、ピーク RSS 471 MiB。** 時間の配分に注目してください。30 フラグメントの
ドッキングが 13 秒、4,960 点に対する最適性の証明が 61 秒です。Stage B が安いのは
**再ドッキングと比べて**であり、絶対的に安いわけではありません。

この実行では警告が 1 つ出ます。読み飛ばさずに読む価値のある警告です。
`FEWER_SUBPOCKETS_THAN_SET_SIZE` — サブポケット 5 個のうちショートリストのポーズを
含むものが 2 個しかないのに `--set-size` が 3 であるため、排他性を強制できず、
2 個のフラグメントがサブポケット 1 を共有しています（上の `"subpockets": [1, 1, 2]`
がそれです）。小さなフィクスチャではこれは欠陥ではなく正しい挙動です。実際の
ターゲットでは、`--set-size` を下げるか、自前の領域を与えるべきというシグナルです。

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

**Stage A** は各フラグメントを一度だけドッキングし、全ポーズをキャッシュします。
ここが高コストな部分で、実行は一度だけです。**Stage B** はキャッシュ済みのポーズから
最良の k-フラグメントセットを選びます。再ドッキングは行わないため、スコアの重みや
`--set-size` を変えた再実行はポーズキャッシュに触りません — 上記フィクスチャでは
61 秒で、二度と繰り返す必要のないドッキング 13 秒に対する値です。実ライブラリでは、
この取引は「時間」に対する「分」になります。

選択は **2 つの** 独立した前提に依存します。これが直線ではなく DAG である理由です。
ポーズキャッシュと、サブポケット分解です。どちらも単独で実行・確認できるステージから
得られます。

## セットの選び方

k 個のポーズからなるセット `S` のスコア。報告されるのは `F(S)/k` です。

```
F(S) = Σ qᵢ(λ)                     pose quality, blended toward ligand efficiency
     − w_c · Σᵢ<ⱼ Φ(i,j)           overlap, normalized by the smaller fragment
     + w_s · C_sub(S)              distinct sub-pockets occupied
     + w_l · C_link(S)             connectivity of the bridgeability graph
     + w_m · Σᵢ<ⱼ [contacts ≥ t]   merge mode only
     + w_v · V(S)                  voxel union — computed and reported, weight 0
```

このうち 2 項が設計の大半を担っています。**bridgeability（架橋可能性）** は、2 つの
フラグメントが 3〜6 Å 離れているかだけでなく、最も近い重原子どうしを結ぶ直線経路が
レセプターに遮られていないかを問います。これは多くのツールが省略する遮蔽チェックで
あり、リンカーを物理的に作れるかどうかを決めるものです。**ボクセル被覆** は計算され、
報告され、しかし意図的に重み 0 が与えられています。非重複制約の下では和集合は単純和に
一致するため、これを最適化すると「最も大きいフラグメントを選ぶ」に退化し、リガンド
効率による正規化と衝突します。

サブポケットは 3 つの経路のいずれかで決まります。既定の `receptor` はボックスを
ボクセル化し、空き空間を収縮させ、連結成分を取り、幅が約 6 Å を超えるローブを
分割します — スコア関数から独立しています。`poses` は代わりにポーズのホットスポットを
クラスタリングしますが、これは**構造的に循環論法**です。ホットスポットは、まさに
最適化しようとしているそのスコア関数から来ているからです。spolia はそのことを自身の
出力に記録します。`file` はあなたが与えた球を使います。

**Optuna が唯一の最適化器です。** そのため、避けられない問いが 1 つ生まれます。
その答えが良いものだと、どうして分かるのか。方法は 2 つあり、spolia はどちらで
得られた答えなのかを常に報告します。

**符号化された空間が十分小さければ、網羅的に列挙されます。そしてそれを可能にして
いるのは符号化です。** サブポケットの割り当ては Optuna の外側で列挙され、ポーズの
選択は意図的に空間から外され、置換対称性は除去され、各領域について上位
`--per-subpocket` ポーズだけが考慮されます。上記のフィクスチャ実行では 4,960 点に
収まり、既定の `--bruteforce-budget` である 150,000 の十分内側だったため、
`--sampler auto` は Optuna の `BruteForceSampler` を選び、`optimality: proven` を
報告しました。そこで実際に働いているのは符号化と網羅探索であり、巧妙なサンプラーでは
ありません。

**収まらない場合は `optimality: not_proven` と、そう述べる警告が返ります。** この問題
形状では、計測したサイズにおいて、TPE はランダム探索と*同一の*スコアでした。
そのため `--compare` が対照としてランダム探索を実行し、サンプラーが予算に見合って
いないときに警告します。3 つめの警告は、最良セットが試行の最後の 10 分の 1 で初めて
現れたとき、つまり打ち切り時点でまだ探索が改善中だったときに出ます。3 つとも終了
コードは 0 なので、終了コードを信じるのではなく `warnings[]` を読む必要があります。

証明された最適性は、**ショートリスト内での最適性であり、ライブラリ内での最適性では
ありません**。上記フィクスチャでは、ドッキングした 594 ポーズのうち 32 ポーズが
ショートリストでした — 占有サブポケットあたり 16、1 フラグメントあたり最大 3 で、
`max_affinity` より弱い 71 件を却下した後の数です。どのレポートも、探索した
ショートリストを明記します。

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

以下は実装の限界ではなく**手法そのものの限界**であり、5 項目すべてがあらゆるレポート
形式に繰り返し出力されます。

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
  最良セットは重原子 37 個を含意します。どのレポートもこれを出力します。セットは
  「相補的なサブポケットの仮説と成長ベクトルの地図」として読んでください。
- **レセプターは剛体です。** したがって「どのサブポケットが存在するか」は、あなたが
  与えたその 1 つのコンフォマーの性質です。

`--set-size` は 2〜8 を受け付けますが、有用な範囲は 3〜5 です（理由は上記のサイズの
話）。spolia は**連結も融合も行いません** — `--mode link|merge` はどのスコア項を
有効にするかだけを変え、`select export --format sdf` は各フラグメントを独立した分子
として書き出します。結合した生成物を書くことはありません。

## コマンド

7 グループ 30 コマンドです。うち 7 つがパイプラインを前進させ、それが DAG の全体です。

| コマンド | 内容 | 必要 | 提供 |
|---|---|---|---|
| `library import` | 入力ライブラリを標準化・フィルタ・重複排除して SMILES マニフェストにする | — | `library_imported` |
| `library prepare` ⏳ | 3D コンフォマーと PDBQT ファイルを生成する | `library_imported` | `ligands_prepared` |
| `receptor prepare` | レセプター PDB とボックスをドッキング可能な PDBQT に変換する | — | `receptor_prepared` |
| `dock run` ⏳ | 準備済みの全フラグメントをボックスへドッキングする | `receptor_prepared`, `ligands_prepared` | `poses_cached` |
| `subpockets build` | サブポケット分解を構築し確認する | `receptor_prepared` | `subpockets_defined` |
| `select run` | キャッシュ済みポーズから最良の k-フラグメントセットを見つける | `poses_cached`, `subpockets_defined` | `sets_selected` |
| `report build` | 選択結果からレポート成果物を構築する | `sets_selected` | `report_built` |

⏳ = 長時間実行。バックグラウンドに回してポーリングしてください。`spolia run` は
設定ファイルからこの 7 つを連鎖させ、`spolia status` が次に何を実行すべきかを
教えます。そのため手で個別に叩くことはほとんどありません。

残りの 23 コマンドは、確認・エクスポート・調整・掃除を行います。

| グループ | 動詞 | 用途 |
|---|---|---|
| トップレベル | `status`, `doctor`, `schema`, `describe`, `version`, `run` | 状態と次のコマンド / 環境 / 機械可読な CLI 記述 / 1 レコードの全体 / バージョン / パイプライン全体 |
| `config` | `init`, `show`, `validate` | `spolia.toml` を書く / 解決後の設定をキー単位の出自付きで表示する / 副作用なしに検証する |
| `library` | `ls` | この workdir にインポート済みのライブラリ |
| `receptor` | `ls` | この workdir で準備済みのレセプター |
| `dock` | `status`, `ls`, `export` | 実行中の進捗 / フラグメントごとの結果とリガンド効率 / 上位ポーズを結合情報付き SDF で出力 |
| `select` | `ls`, `show`, `export` | 選択実行の一覧 / 1 セットの全体 / 1 セットを SDF・レセプター＋フラグメント複合体・PyMOL スクリプトで出力 |
| `cache` | `ls`, `stats`, `gc`, `clear`, `migrate` | 各ステージの中身 / サイズとポーズキャッシュが表す計算量 / 派生物の回収 / 指定ステージの消去 / 古い workdir の移行 |
| `calibrate` | `run` | 参照ポーズに対してスコアの重みを調整する（評価指標はスコアではなくポーズ再現率） |

複数の `ls` の結果からレコードを組み立てるのではなく、
`spolia describe --object {fragment,receptor,dock,set,run,subpockets} --id <id>`
を使ってください。

すべてのフラグ、型、既定値、`affects_cache_key` は、コードから生成される
[`docs/cli.md`](docs/cli.md) か `spolia schema --json` にあります。`--help` を
パースしないでください。

## 設定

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
per_subpocket = 16        # keeps the space inside --bruteforce-budget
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
`--set-size`、`--mode`、`--sampler` — は意図的にドッキングキャッシュに影響しません。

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
（`test_schema_drift.py` と必須の CI ゲート）。テスト関数 318 個、パラメトリック展開後
777 ケース、Python 3.11 / 3.12 / 3.13 で実行し、`src/spolia/{cli,core,config}` に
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
