# DCON2027 屋外模擬屋根実験装置（Phase1）

DCON2027 に向けた「屋外模擬屋根実験装置」のハードウェア設計・検証用モノレポです。

現時点では **Phase1 の骨格（ディレクトリ構成・設定ファイル雛形・CI パイプライン・Google Drive 連携案内）** を構築しており、
具体的な寸法・荷重数値、CAD/CAE の詳細ロジックは後続 Issue で確定・実装します。

## ディレクトリ構成

```text
.
├── README.md
├── pyproject.toml              # Python パッケージ設定・依存関係
├── params/                     # 設計パラメータ（YAML + Pydantic スキーマ）
│   ├── project_spec.yaml       # プロジェクト・構造・荷重・公差の仮設定
│   ├── materials.yaml          # 材料マスタ（仮）
│   └── schema.py               # YAML 検証スキーマ
├── cad/                        # CAD ファイル格納用（現時点は空）
│   └── .gitkeep
├── cae/                        # CAE ファイル格納用（現時点は空）
│   └── .gitkeep
├── bom/                        # 部品表
│   └── parts_master.csv
├── tests/                      # 自動テスト
│   └── test_config.py
├── docs/                       # ドキュメント
│   └── drive_bridge.md         # Google Drive 連携案内
└── .github/workflows/
    └── hardware-ci.yml         # CI パイプライン
```

## クイックスタート

```bash
# 依存インストール
python -m pip install -e .

# 設定ファイルのスキーマ検証 + テスト実行
pytest -q
```

## 設計パラメータについて

- `params/project_spec.yaml` : 構造寸法・荷重・公差などの設計条件を管理します。
  現時点では数値を `null` とし、後続 Issue で確定させます。
- `params/materials.yaml` : 使用材料の物性値マスタです。
  現時点では仮のプレースホルダー材種を置いています。
- `params/schema.py` : 上記 YAML を読み込み Pydantic v2 で検証します。

## CI / 検証

GitHub Actions で以下を実行します。

- `pytest` による自動テスト
- YAML のスキーマ検証
- BOM CSV の読み込み確認

## Google Drive 連携

CAD/CAE 成果物の重いバイナリは Git 管理せず、Google Drive と連携することを想定しています。
詳細は [`docs/drive_bridge.md`](docs/drive_bridge.md) を参照してください。

## ステータス

- Phase: 1（構成・雛形作成）
- Status: draft
