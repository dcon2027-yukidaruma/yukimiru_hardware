# Google Drive 連携案内

CAD/CAE の大容量バイナリファイル（ `.step`, `.fcstd`, `.cas`, `.mesh` など）は
Git リポジトリではなく **Google Drive** で管理し、
本リポジトリではそのメタ情報・リンク・バージョン追跡のみを行う方針です。

## 推奨フォルダ構成

```text
DCON2027_Hardware_Phase1/
├── 00_管理/
│   └── 部品表_マスタ.xlsx
├── 01_CAD/
│   ├── 01_全体アセンブリ/
│   ├── 02_ベースフレーム/
│   └── 03_屋根部材/
├── 02_CAE/
│   ├── 01_メッシュ/
│   ├── 02_解析設定/
│   └── 03_結果/
└── 03_実験データ/
    ├── 写真/
    └── 計測ログ/
```

## 環境変数

リポジトリ内では `GDRIVE_FOLDER_ID` としてトップフォルダの ID を環境変数に設定することを推奨します。

```bash
export GDRIVE_FOLDER_ID="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

## 連携手順（案）

### 1. フォルダ作成・権限設定

- Google Drive で上記構成のフォルダを作成します。
- チームメンバー・顧問に閲覧・編集権限を付与します。
- サービスアカウントを利用する場合は、当該フォルダをサービスアカウントと共有します。

### 2. クライアントツール

以下のいずれかを利用してください。

- **rclone**: コマンドラインからの双方向同期が可能です。
- **Google Drive for Desktop**: Windows/macOS でエクスプローラー/Finder 経由で操作できます。
- **gdrive CLI** 等のサードパーティツール

### 3. 同期コマンド例（rclone）

```bash
# ローカルの cad/ ディレクトリを Drive の CAD フォルダにミラー
rclone sync ./cad gdrive:DCON2027_Hardware_Phase1/01_CAD/ --progress

# Drive の CAE 結果をローカルにダウンロード
rclone sync gdrive:DCON2027_Hardware_Phase1/02_CAE/03_結果/ ./cae_results/ --progress
```

## リポジトリ側での記録方法

CAD/CAE ファイルを追加・更新した際は、以下をリポジトリ内に記録してください。

1. `bom/parts_master.csv` の `cad_file` カラムに Drive 上のファイル名または相対パスを記入
2. 必要に応じてコミットメッセージに `Drive: <file_id>` または `Drive: <folder_path>` を明記

## CI 連携（将来対応）

- Drive から最新の CAD ファイルをダウンロードし、形状簡易チェックを行うジョブ
- CAE 結果ファイルのハッシュ値を記録し、変更検知を行うジョブ

これらは Phase2 以降で実装予定です。
