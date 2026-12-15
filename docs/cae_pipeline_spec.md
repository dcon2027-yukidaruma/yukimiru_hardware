# 汎用1D梁ソルバー＋ベンチマーク実装、およびCI/CDパイプライン仕様

本リポジトリ（DCON2027 屋外模擬屋根実験装置 Phase1）において、建築・構造の専門家からの最終パラメータ確定を待つ間に、**実数値に依存しない汎用CAEソルバー基盤、解析解ベンチマーク、およびCI/CDパイプライン**を先行実装する。

## 1. 技術仕様

### 1.1 座標系・自由度・符号規約

- **局所座標系**: 部材軸を $x$ とし、節点 $i$（始点）から節点 $j$（終点）へ向かう方向を $+x$ とする。$y$、$z$ は右ねじ座標系をなす主軸とする。
- **節点自由度（12自由度/要素）**: 局所並進 $u_x, u_y, u_z$ と局所回転 $\theta_x, \theta_y, \theta_z$ の並び。局所変位ベクトルを
  $$
  \mathbf{u}_e = [u_{xi}, u_{yi}, u_{zi}, \theta_{xi}, \theta_{yi}, \theta_{zi},
                   u_{xj}, u_{yj}, u_{zj}, \theta_{xj}, \theta_{yj}, \theta_{zj}]^T
  $$
  とする。
- **回転符号規約（右手系）**:
  - $x$-$y$ 面内曲げでは $\theta_z = +\frac{du_y}{dx}$ とする。
  - $x$-$z$ 面内曲げでは $\theta_y = -\frac{du_z}{dx}$ とする（$z$ 軸を $+x$ から $+y$ へ回転する向きと整合）。

### 1.2 局所座標系 $12 \times 12$ 剛性マトリクス $k_e$

$k_e$ は軸変形、ねじり、$x$-$y$ 面曲げ、$x$-$z$ 面曲げの4つの独立部分を重ね合わせて構成する。$A$ は断面積、$J$ はねじり定数、$I_y, I_z$ は断面2次モーメント、$L$ は部材長、$E$ はヤング率、$G$ はせん断弾性係数とする。

軸剛性（自由度 $u_{xi}, u_{xj}$）:
$$
\frac{EA}{L}
\begin{bmatrix}
 1 & -1 \\
-1 &  1
\end{bmatrix}
$$

ねじり剛性（自由度 $\theta_{xi}, \theta_{xj}$）:
$$
\frac{GJ}{L}
\begin{bmatrix}
 1 & -1 \\
-1 &  1
\end{bmatrix}
$$

$x$-$y$ 面曲げ剛性（自由度 $u_{yi}, \theta_{zi}, u_{yj}, \theta_{zj}$）:
$$
\frac{EI_z}{L^3}
\begin{bmatrix}
 12 &  6L & -12 &  6L \\
 6L & 4L^2 & -6L & 2L^2 \\
-12 & -6L &  12 & -6L \\
 6L & 2L^2 & -6L & 4L^2
\end{bmatrix}
$$

$x$-$z$ 面曲げ剛性（自由度 $u_{zi}, \theta_{yi}, u_{zj}, \theta_{yj}$、ただし $\theta_y = -\frac{du_z}{dx}$）:
$$
\frac{EI_y}{L^3}
\begin{bmatrix}
 12 & -6L & -12 & -6L \\
-6L & 4L^2 &  6L & 2L^2 \\
-12 &  6L &  12 &  6L \\
-6L & 2L^2 &  6L & 4L^2
\end{bmatrix}
$$

### 1.3 座標変換行列 $T$ と鉛直部材の特異点回避

$3 \times 3$ 局所→全体回転行列を $\lambda$ とし、節点ごとに $\lambda$ を4回並べた $12 \times 12$ 行列を $T$ とする（並進・回転共にベクトルとして変換）。

$\lambda$ の構成:
1. $e_x = (\mathbf{X}_j - \mathbf{X}_i)/L$ を求める。
2. 基準ベクトル $r$ を選ぶ。通常は全体 $Z$ 軸 $r=(0,0,1)$。
3. $|e_x \cdot Z| > 1 - 10^{-6}$（ほぼ鉛直）の場合、$r=(1,0,0)$（全体 $X$ 軸）に切り替える。
4. $a = r - (r \cdot e_x)e_x$ を正規化して $e_y = a/\|a\|$ とする。
5. $e_z = e_x \times e_y$ とする。
6. 断面ロール角 `roll_rad` が指定されている場合、$e_y$、$e_z$ を $e_x$ 周りに `roll_rad` だけ回転する。
7. $$\lambda = \begin{bmatrix} e_x^T \\ e_y^T \\ e_z^T \end{bmatrix}$$

### 1.4 等価節点荷重ベクトル（固定端力）

要素上の等分布荷重を $\mathbf{q} = [q_x, q_y, q_z]^T$（部材軸方向・局所 $y$・局所 $z$ 方向、単位 N/m）とする。等価節点荷重は形状関数からの積分で与えられる（直接剛性法で $K\mathbf{u}=\mathbf{F}_{\text{nodal}}+\mathbf{F}_{\text{eq}}$ の右辺に加える）。

$x$ 方向等分布荷重 $q_x$:
$$
\mathbf{f}_{x,\text{eq}} = \frac{q_x L}{2}[1, 1]^T \quad (u_{xi}, u_{xj})
$$

$x$-$y$ 面等分布荷重 $q_y$（自由度 $u_{yi}, \theta_{zi}, u_{yj}, \theta_{zj}$）:
$$
\mathbf{f}_{y,\text{eq}} =
\begin{bmatrix}
\frac{q_y L}{2} \\
\frac{q_y L^2}{12} \\
\frac{q_y L}{2} \\
-\frac{q_y L^2}{12}
\end{bmatrix}
$$

$x$-$z$ 面等分布荷重 $q_z$（自由度 $u_{zi}, \theta_{yi}, u_{zj}, \theta_{yj}$、ただし $\theta_y = -\frac{du_z}{dx}$）:
$$
\mathbf{f}_{z,\text{eq}} =
\begin{bmatrix}
\frac{q_z L}{2} \\
-\frac{q_z L^2}{12} \\
\frac{q_z L}{2} \\
\frac{q_z L^2}{12}
\end{bmatrix}
$$

ねじり等分布モーメント $m_x$（単位 N·m/m）の場合:
$$
\mathbf{f}_{x,\text{torsion,eq}} = \frac{m_x L}{2}[1, 1]^T \quad (\theta_{xi}, \theta_{xj})
$$

分布荷重が全体座標系で与えられる場合、まず $\mathbf{q}_{\text{local}} = \lambda \mathbf{q}_{\text{global}}$ に変換し、上記局所等価荷重を求めた後 $T^T$ で全体座標系に戻して集成する。

### 1.5 断面力・反力・応力

- 要素端力（局所座標、節点から要素に作用する向きを正）: $f_{\text{int}} = k_e u_e - f_{\text{eq}}$。出力と解析解比較はこの符号規約で行う。
- 支点反力: $R = K u - F_{\text{nodal}} - F_{\text{eq}}$。

`Section` モデルは以下を持つ。

- `shape`: `"circular"`（単管を含む） または `"rectangular"`
- `area_m2`, `moment_of_inertia_y_m4`, `moment_of_inertia_z_m4`, `torsional_constant_m4`
- `section_modulus_y_m3` または `extreme_fiber_z_m`（$W_y = I_y / c_z$）
- `section_modulus_z_m3` または `extreme_fiber_y_m`（$W_z = I_z / c_y$）
- 円形断面は $W_y = W_z = Z$ でなければ入力エラーとする。

法線応力:

- 円形: $\sigma(x) = |N|/A + \sqrt{M_y^2 + M_z^2}/Z$
- 矩形: $\sigma(x) = |N|/A + |M_y|/W_y + |M_z|/W_z$

最大値は両端だけでなく要素内部も含めて求める（等分布荷重があると $N(x)$ は1次、$M(x)$ は2次になる）。

- 矩形: 8通りの符号の組 $\pm N/A \pm M_y/W_y \pm M_z/W_z$（各々 $x$ の2次式）について、両端と頂点を評価する。
- 円形（$q_x = 0$）: 両端と、$d(M_y^2+M_z^2)/dx = 0$（3次方程式）の $[0, L]$ 内の実根を評価する。
- 円形（$q_x \ne 0$）: 1001点で探索した後、最大点の近傍を有界最適化する。

せん断応力・ねじり応力・座屈は今回の範囲外とし、レポートに明記する。

### 1.6 単位系とデータスキーマ

- 内部計算はすべて SI 基本単位系（m, N, Pa, rad, kg）で行う。
- 入力・出力の Pydantic モデルは `cae/models.py` に定義する。
- 合否基準は 1.7 に定める。

### 1.7 合否基準（本書で唯一の基準。すべて Hard Fail）

- 解析解比較: 相対誤差 $\le 10^{-10}$。対象は分割数 $N = 1, 2, 8$（中央の値を比較するケースは $N = 2, 8$）。性能用の大規模モデルには適用しない。
- 理論値が 0 の成分: $|計算値| / 代表値 \le 10^{-10}$。代表値は、力は最大外力、モーメントは最大外力 $\times L_{\text{char}}$（外力がモーメントのみなら最大外モーメント）、変位・回転は同じケースの最大値。
- 剛性対称性: $\|K - K^T\|_\infty / \|K\|_\infty < 10^{-12}$
- 線形残差（後退誤差、縮約系）: $\|Ku-f\|_\infty / (\|K\|_\infty \|u\|_\infty + \|f\|_\infty) < 10^{-12}$
- 力の釣り合い: $\|\sum F_{\text{ext}} + \sum R_F\|_2 / \max(\sum\|F_{\text{ext}}\|_2, 1) < 10^{-10}$
- モーメントの釣り合い（原点まわり）: $\|\sum(M_{\text{ext}} + r \times F_{\text{ext}}) + \sum(R_M + r \times R_F)\|_2 / \max(\sum\|F_{\text{ext}}\|_2 L_{\text{char}} + \sum\|M_{\text{ext}}\|_2, 1) < 10^{-10}$
- 分布荷重は合力と作用位置を $F_{\text{ext}}$, $r$ に含める。$L_{\text{char}}$ はモデル外接箱の対角長。原点はモデル外接箱の中心に平行移動して評価する。
- 条件数 $\kappa_2(K_{\text{ff}})$ は記録のみ（合否なし）。

### 1.8 特異（拘束不足）判定

線形ソルバーが例外を出すことに頼らない。$D = \mathrm{diag}(K_{\text{ff}})$ に 0 以下の成分があるか、$D^{-1/2} K_{\text{ff}} D^{-1/2}$ の最小固有値が $10^{-13}$ 未満なら専用の例外を送出する。この閾値は1D片持ち梁の試算に基づく暫定値で、不足があれば根拠の数値を添えて報告する。

### 1.9 今回実装済みの拡張機能

以下の機能は本実装に含まれている。

#### 1.9.1 要素端の解放（ピン接合）

`BeamElement` は `release_start_my`, `release_start_mz`, `release_end_my`, `release_end_mz` で局部曲げモーメント $M_y, M_z$ の解放を指定できる。解放自由度は静的縮約で除去し、縮約後の要素剛性マトリクスを全体系に集成する。

解放方向に回転剛性がゼロとなる節点は、節点の $3\times3$ 回転ブロックの固有値で検出する。ゼロ方向に外力モーメントが作用する場合は `UnconstrainedRotationError`（`SingularStiffnessError` の派生）を送出する。外力モーメントがなければ当該節点の自由回転自由度を拘束して特異を回避する。

#### 1.9.2 積雪荷重の水平投影換算

`cae/loads.py` の `snow_load_to_distributed` は、水平投影面上の積雪荷重 $q_0$ [N/m²]、部材の水平投影負担幅 $b$ [m]、屋根勾配 $\theta$ [rad] に対し、全体座標系の鉛直下向き等分布荷重

$$
q_z = -q_0 \, b \, \cos\theta
$$

を `DistributedLoad(coordinate_system="global")` として返す。部材の向き（$i\to j$）、`roll`、鉛直近傍のいずれでも、この鉛直成分は変わらない。

#### 1.9.3 破壊モード照査関数

`cae/checks.py` に以下の照査関数を実装する。

- `check_member_stress`: 曲げ・軸合成法線応力と許容応力度の比。
- `check_euler_buckling`: オイラー座屈（圧縮部材のみ）。
- `check_rectangular_shear`: 矩形断面の最大せん断応力 $\tau_{\max}=1.5V/A$。
- `check_clamp_slip`: 接合節点に作用する部材端部力の3成分合力を滑り荷重として評価する。
- `check_global_stability`: 水平滑動、転倒、アンカー引き抜きを静力学ベースで計算する。
  - 滑動: 水平外力に対し、基礎に押し付ける鉛直反力の合計を $\mu$ 倍した摩擦耐力で抵抗。
  - 転倒: 各支点を回転軸候補とし、外力の転倒モーメントと他の支点の鉛直反力による安定モーメントを比較。最小安全率を採用する。
  - 引き抜き: 支点反力の下向き成分をアンカー引き抜き力として評価する。

座屈、2次解析、ねじり・せん断応力の詳細照査は引き続き範囲外とする。


## 2. 汎用1D空間梁ソルバーとベンチマークの実装（`cae/` & `tests/`）

### 2-1. 依存関係の更新（`pyproject.toml`）
- 必要に応じて `numpy`, `scipy`, `pytest`（および型・コード品質チェック用に `ruff` 等、既存構成に合う軽量ツール）を `pyproject.toml` に追加する。重い3D CAD依存（`build123d` 等）はまだ入れないこと。

### 2-2. 汎用1D空間梁ソルバー（`cae/`）
モジュールを責務ごとに分割して実装する（例: `cae/models.py`, `cae/solver.py`, `cae/benchmark.py`）。
- **データモデル（Pydantic v2）**: `Node`, `Material`, `Section`, `BeamElement`, `BoundaryCondition`, `NodalLoad`, `DistributedLoad`, `FrameModel`, `AnalysisResult`。
- **直接剛性法ソルバー**:
  - 3Dオイラー・ベルヌーイ梁の $12 \times 12$ 局所剛性マトリクス（軸剛性 $EA/L$、ねじり剛性 $GJ/L$、2軸曲げ剛性 $EI_y, EI_z$）および座標変換行列 $T$ を構築。
  - 鉛直部材（全体Z軸と平行な部材）でも座標変換が破綻しない基準ベクトル選択ロジックを実装。
  - 要素上の等分布荷重を固定端力による等価節点荷重へ変換する機能を実装。
  - 境界条件適用後の縮約剛性マトリクス $K_{\text{ff}} \mathbf{u}_{\text{f}} = \mathbf{f}_{\text{f}}$ を解き、特異行列（拘束不足・メカニズム状態）の場合は明確な例外を送出。
  - 全節点変位、支点反力、各要素両端の局所断面力（軸力 $N$、せん断力 $V_y, V_z$、ねじりモーメント $T$、曲げモーメント $M_y, M_z$）および最大曲げ・軸合成応力を算出。

### 2-3. 解析解ベンチマーク＆不変条件テスト（`tests/test_beam_solver.py`）
以下を `pytest` で実装し、1.7 の基準で検証する。
1. **片持ち梁・先端集中荷重**（X軸方向および任意3D回転配置）: $\delta = \frac{PL^3}{3EI}$、$\theta = \frac{PL^2}{2EI}$、$M = PL$。
2. **片持ち梁・等分布荷重**: $\delta = \frac{wL^4}{8EI}$、$M = \frac{wL^2}{2}$。
3. **単純支持梁**: 中央たわみ $\frac{PL^3}{48EI}$ / $\frac{5wL^4}{384EI}$、中央曲げモーメント $\frac{PL}{4}$ / $\frac{wL^2}{8}$。
   - 等分布荷重を **1要素** で解いた場合も、端モーメントが 0 で、最大応力が $\frac{wL^2}{8W}$ になること。
4. **軸力・ねじり**: $\Delta L = \frac{NL}{EA}$、$\phi = \frac{TL}{GJ}$。
5. **合成応力**: 軸力＋2軸曲げを、円形・矩形の両断面で検証する。
6. **取り違え検出**: $I_y \ne I_z$ で両曲げ面、非ゼロ roll、負方向荷重、節点 i/j の反転、鉛直部材と鉛直近傍部材。
   - 鉛直近傍では局所軸が急変するため、期待値は 1.3 の規則から各配置ごとに導く。
7. **門型ラーメン（傾斜梁を含む）**: 対称性、正定値性、力とモーメントの釣り合い、左右対称性。
8. **拘束不足**: ピン支持で回転が自由な梁（長さ 0.3 m / 1.7 m / 2.0 m）と無拘束モデルが例外になること。

### 2-3-1. 検算値（テストにこの数値を直接書く）
$E = 205\times10^9$ Pa、$I = 10^{-7}$ m⁴、$L = 2$ m、$P = 1000$ N、$w = 1000$ N/m。

| ケース | 量 | 値（大きさ） |
|---|---|---|
| 片持ち・先端荷重 | たわみ | 0.13008130081300814 m |
| 片持ち・先端荷重 | たわみ角 | 0.0975609756097561 rad |
| 片持ち・先端荷重 | 固定端モーメント | 2000 N·m |
| 片持ち・等分布 | たわみ | 0.0975609756097561 m |
| 単純支持・等分布 | 中央たわみ | 0.010162601626016261 m |
| 単純支持・等分布 | 中央モーメント | 500 N·m |
| 円形, $M_y=300$, $M_z=400$, $N=0$ | 応力 | $500/Z$ |

### 2-4. ベンチマーク実行＆レポート出力（`cae/benchmark.py`）
- `python -m cae.benchmark --output-md artifacts/benchmark_report.md --output-json artifacts/benchmark_report.json` で実行可能にする。
- 各ケースの「理論値・計算値・相対誤差・残差・条件数・PASS/FAIL」を Markdown と JSON に出力し、1件でも 1.7 を超えたら非ゼロ終了する。
- 10 / 100 / 500 要素の3D格子フレームで、ウォームアップ3回＋本計測30回を行い、実行時間の中央値・p95 (ms) を記録する。ピークメモリ (KB) は `tracemalloc` を使い、時間計測とは別の実行で測る。性能値は記録のみで合否にしない。
- `artifacts/` は `.gitignore` に追加する。

## 3. CI/CDパイプラインの設計・実装（`.github/workflows/hardware-ci.yml`）

既存の `.github/workflows/hardware-ci.yml` を拡張し、以下を実行するワークフローを実装すること。
- **トリガー**: `push`（mainおよび作業ブランチ）、`pull_request`、`workflow_dispatch`。
- **ジョブ構成**:
  1. `lint-and-config`: Python環境セットアップ（pipキャッシュ有効）、コードスタイルチェック（`ruff` 等）、既存設定・BOMテスト（`tests/test_config.py`）。
  2. `cae-verify-and-benchmark`: `pytest` による全テスト実行、`python -m cae.benchmark` の実行、生成されたMarkdownレポートを `$GITHUB_STEP_SUMMARY` に出力してActions画面上で誤差表と実行時間を即座に確認できるようにする。あわせてJSON/MDをWorkflow Artifactとしてアップロードする。サマリー出力とアップロードは `if: always()` とする。
  3. **次フェーズ拡張フック**: `params/project_spec.yaml` の数値が確定した際に安全率チェックジョブを差し込めるよう、ワークフロー内に拡張ポイントをコメントで明記する。