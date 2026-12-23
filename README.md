# DCON2027 屋外模擬屋根実験装置（Phase 1）

屋外模擬屋根実験装置の設計パラメータ、3D 梁構造解析、Phase 1 架台の検証、部品表を管理するリポジトリです。設計は進行中であり、解析結果や生成した部品表だけで実機の安全性・発注内容が確定するものではありません。

## 現在の構成

- `params/`：架台寸法・荷重、材料物性と Pydantic スキーマ。未確定値は `null` またはプレースホルダーとして管理します。
- `cae/`：3D オイラー・ベルヌーイ梁 FEM、等分布荷重・積雪荷重変換、応力・座屈・せん断・クランプ滑り・全体安定性の照査、汎用ベンチマーク。
- `phase1/`：代替案 B の架台モデル構築と、2 種類の支持条件による解析・レポート生成。
- `bom/`：部品マスタ、補完部品・購入条件、case2 の架台モデルに基づく BOM・切断リスト生成。
- `tests/`：設定、梁ソルバー、荷重・照査、Phase 1、BOM のテスト。`tests/oracle/` に独立参照を用いたオラクルテストがあります。
- `cad/`：CAD 成果物用のディレクトリ。現在は `.gitkeep` のみです。
- `docs/`：CAE 仕様、プロジェクトの背景、Google Drive 連携案内。
- `.github/workflows/hardware-ci.yml`：テスト、静的チェック、ベンチマーク、PR のパス制限。

解析式と合否基準は [CAE パイプライン仕様](docs/cae_pipeline_spec.md) を参照してください。開発時の制約は [AGENTS.md](AGENTS.md) に記載しています。

## セットアップ・検証

Python 3.10 以上を使用します。以下はリポジトリのルートで実行します。

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -v
```

オラクルテストのみを実行する場合：

```bash
python -m pytest tests/oracle -v
```

汎用 CAE ベンチマークは Markdown と JSON を出力します。

```bash
python -m cae.benchmark --output-md artifacts/benchmark_report.md --output-json artifacts/benchmark_report.json
```

## Phase 1 の解析・部品表

現在の `params/` は代替案 B（中段 P3 なし、前後 P3 による支持、2×4 垂木、ズレ止めブロック）を記述しています。`phase1/` では前端ピン・後端ローラー相当の `case1` と両端ピンの `case2` をモデル化し、反力、垂木・P3 の応力、支柱クランプの照査などを出力します。

```bash
python -m phase1.verify
python -m bom.generator
```

- Phase 1 解析：`artifacts/phase1_report.md`、`artifacts/phase1_report.json`
- BOM・切断リスト：`artifacts/bom.csv`、`artifacts/bom.md`、`artifacts/cut_list.csv`、`artifacts/cut_list.md`

BOM は `params/`、`bom/supplement.yaml` と `case2` モデルを使用します。材料の在庫長・切断代など未確定の購入条件や、暫定寸法・数量の根拠は出力を確認してください。`artifacts/` は Git 管理対象外です。上記コマンドはリポジトリ内から実行してください。現在のパッケージ設定では `bom` が配布パッケージの検出対象に含まれていません。

## 未確定事項・今後の作業

- 屋根材の物性・厚さ、風荷重などの `null` とプレースホルダーを含む設計条件は未確定です。専門家確認なしに確定値として扱わないでください。
- BOM の購入条件、ブレースの取付位置・長さなどには未確定または暫定の項目があります。発注前に図面、数量、接合方法を確認してください。
- 垂木止めクランプの 2×4 材への適合、ズレ止め方法、試組み・載荷確認が必要です。
- Phase 1 モデル・照査結果の妥当性確認と CAE コアの監査を継続します。すべての荷重ケースや実機の安全性を検証済みとは扱いません。
- 入力から荷重ケース生成、全部材・接合部の集約判定、限界積雪深の逆算までの汎用 E2E パイプラインや、計測・推論システムとの統合は今後の課題です。

## CI と成果物

CI は `main`、`develop`、`feat/**`、`oracle/**`、`builder/**`、`critic/**` への push、`main`・`develop` 宛ての PR、手動実行を対象とします。`ruff`、全テスト、ベンチマーク、YAML・CSV の確認を行い、ベンチマークのレポートを成果物として保存します。CAD/CAE バイナリや FreeCAD/OpenFOAM の検証はプレースホルダーです。

PR のロール別パス制限では、`oracle/*` は `tests/oracle/`・`scripts/`・`docs/` のみ変更可能で、`critic/*` は追跡ファイルの変更を禁止します。`builder/*` は `cae/`・`phase1/`・`params/` を変更できますが、`tests/oracle/` と `scripts/` は変更できません。それ以外のブランチの保護対象は従来どおりです。これらは PR のブランチ名・パスによる制限であり、人のレビューや GitHub のブランチ保護に代わるものではありません。[開発オーケストレーション規約](.clinerules/00-orchestration.md) に従い、オラクルの人手確認と main へのマージ後に Builder を起動します。

大容量の CAD/CAE バイナリは Git ではなく Google Drive で管理する方針です。詳細は [Google Drive 連携案内](docs/drive_bridge.md) を参照してください。
