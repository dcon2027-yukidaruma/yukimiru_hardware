# 開発・検証オーケストレーション規約

## 1. 人のゲート（絶対遵守）
- `tests/oracle/` は人が目視確認してから `main` に入れる。Builder はその後に起動する。
- Builder は `tests/oracle/` と `scripts/` を変更しない（フックと CI で物理遮断済み）。
- Critic の出力は `artifacts/review.md` と再現テスト `artifacts/repro_*.py` の両方。再現できない指摘は採用しない。
- 完了報告は実コマンドの出力をそのまま貼る。実行していないことを成功と書かない。

## 2. レートリミット保護
- サブエージェントは**必ず1つずつ直列**で起動する（並列起動禁止）。
- サブエージェントへは読むべきファイルパスを明示し、リポジトリ全体の探索をさせない。
- `ruff`、`pytest`、変異テストはサブエージェントを切らず、親エージェントがローカルコマンドで実行する。

## 3. 実行フロー（ブランチ単位で切り替え）

### Step 1: Oracle（ブランチ: `oracle/*`）
1. `oracle` サブエージェントを起動し、`docs/cae_pipeline_spec.md` のみを根拠に `tests/oracle/` を作成させる。
2. 親エージェントが変異テストでオラクルの検出力を確認し、PR を出して人のマージを待つ。

### Step 2: Builder（ブランチ: `builder/*` または `feat/*`）
1. 最新 `main` からブランチを切り、`builder` サブエージェントを起動して `cae/` を実装・修正させる。
2. `pytest -v` と `ruff check .` が全件通るまで繰り返す。

### Step 3: Critic（読み取り専用レビュー）
1. 実装完了後、`critic` サブエージェントを起動し、`docs/cae_pipeline_spec.md` と変更対象ファイル（1〜2個）のみを渡す。
2. Critic のテキスト出力からレビューと再現テストコードを抽出し、親エージェントが `artifacts/review.md` と `artifacts/repro_*.py` に保存する。
3. 親エージェントが `pytest artifacts/repro_*.py` を実行し、**失敗（バグ再現）した項目のみ** Step 2（Builder）に差し戻す。