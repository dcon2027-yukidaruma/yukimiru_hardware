# AGENTS.md

## 最初に読むもの
`README.md`, `pyproject.toml`, `params/*`, `tests/*`, `.github/workflows/hardware-ci.yml`, `docs/context.md`, `docs/cae_pipeline_spec.md`。
数式と合否基準は `docs/cae_pipeline_spec.md` が唯一の基準。このファイルと仕様書に基準の数値を書き足したり変えたりしない。

## 厳守事項
1. `params/project_spec.yaml` の `null` と `params/materials.yaml` のプレースホルダーを実数値で埋めない。
2. 模擬屋根固有の寸法・トポロジー・荷重をハードコードしない。
3. 内部計算は SI 単位（m, N, Pa, rad, kg）。物理量の名前には単位サフィックスを付ける（`length_m`, `force_n`, `moment_nm` など）。
4. 閾値の緩和、テストの削除・skip・xfail、理論値の書き換えで合格させない。
5. 期待値をソルバーの出力から作らない。仕様書の解析式と検算値を使う。

## 作業順序
1段階ずつ進める。各段階で「テストを書く → 実装 → `pytest -v` と `ruff check .` が成功 → commit」まで終えてから次へ進む。

1. `cae/models.py`（入力検証を含む）
2. 局所剛性、座標変換（仕様 1.1〜1.3）
3. 組立・求解・特異判定（1.8）。片持ち梁と軸・ねじり
4. 分布荷重、要素端力、反力（1.4, 1.5）
5. 応力（1.5 の内部最大を含む）
6. 残りのテスト（2-3 の全項目）
7. `cae/benchmark.py`（2-4）
8. CI（3章）

## 失敗したとき
- 出力されたエラーと数値を読み、原因を1文で書いてから直す。
- 同じ失敗が3回直らなければ停止し、コマンド・出力・試したことを報告する。
- 基準や数式が誤りまたは矛盾していると考えた場合も、変えずに停止し、根拠の数値を添えて報告する。

## 完了条件
次を順に実行し、すべて終了コード 0 であること。
1. `python -m pip install -e ".[dev]"`（または既存構成に準じた方法）
2. `ruff check .`
3. `pytest -v`
4. `python -m cae.benchmark --output-md artifacts/benchmark_report.md --output-json artifacts/benchmark_report.json`

さらに次を行う。
- 故障注入を1つずつ行い、それぞれ `pytest` が失敗することを確認して元に戻す。
  (a) x-z 面剛性の 6L の符号反転 (b) 要素端力の `- f_eq` を削除 (c) 応力の評価を両端だけにする
- 作業ブランチに push し、GitHub Actions の成功を確認する。権限がなければ「未確認」と書く。

## 最終報告
- 変更・作成ファイル一覧
- 実行したコマンドと実際の出力（要約や書き直しをしない）
- `benchmark_report.md` の表
- 仕様 2-3 の各項目と対応するテスト名
- 故障注入の結果
- 未実装・未確認の項目（仕様 1.9 を含む）

実行していないことを「成功」と書かない。