# MouseTrap

**병목을 찾고, 개선 효과를 검증합니다.**

[English](./README.md) | 한국어

컴파일러가 벡터화하지 못한 루프를 하나 발견했다면,

이 루프부터 고치는 게 맞을까?

어셈블리 코드를 보면 컴파일러가 어떤 명령어를 생성했는지 알 수 있습니다. 하지만 이 루프가 한 번 실행되는 동안 다른 단계에서 얼마나 오래 기다리는지, 전체 처리 시간에서 이 연산이 차지하는 비중은 어느 정도인지까지 알기는 어렵습니다.

먼저 실행 시간이 어디에 쓰이는지 살펴볼 필요가 있습니다.

MouseTrap은 컴파일 결과와 실행 중에 수집한 측정값을 한 보고서에서 비교할 수 있도록 만든 성능 분석 도구입니다. C/C++, CUDA, Python으로 작성한 코드를 대상으로 하며, 터미널에서 직접 실행하거나 MCP를 통해 코딩 에이전트와 함께 사용할 수 있습니다.

<p align="center">
  <img src="./assets/mousetrap-overview.svg" alt="PyTorch Decoder.forward에서 L6 x.clone() 안전 차단(BLOCK_DEFENSIVE_COPY)과 L9 .item() GPU-CPU 동기화(PY_IMPLICIT_GPU_SYNC)를 구분하고 mousetrap_check로 검증하는 MouseTrap 개요" width="100%">
</p>

---

## 에이전트 폐루프 데모 (MCP · PyTorch)

PyTorch `Decoder.forward` 루프에서 MouseTrap은 **지우면 안 되는 방어적 복사**(`L6 x.clone()` — `BLOCK_DEFENSIVE_COPY`, 후속 `mul_()`로부터 호출자 입력 `x` 보호)와 **고쳐야 할 실제 병목**(`L9 .item()` — `PY_IMPLICIT_GPU_SYNC`, `PY_GRAPH_BREAK`)을 분리합니다. 에이전트가 `x.clone()`을 성급히 삭제하면 `mousetrap_check`가 `SEMANTIC_DRIFT (exit 2)`로 차단하고, `L6`을 유지한 채 `L9`만 분기 없는 `torch.where`로 바꾸면 `maxAbsDiff = 0`, `inputImmutability = OK (exit 0)`으로 통과합니다.

<p align="center">
  <img src="./assets/mousetrap-demo.gif" alt="MouseTrap MCP 에이전트 폐루프 데모(PyTorch Decoder.forward): L6 BLOCK_DEFENSIVE_COPY 보호, 위험한 수정 SEMANTIC_DRIFT(exit 2) 차단, L9 PY_IMPLICIT_GPU_SYNC 안전 수정 exit 0 검증 통과" width="100%">
</p>

### 실제 CLI 실행 및 실측 속도 (`총 788 ms`)

리눅스 환경(Node.js 22, Python 3.12, 외부 npm 의존성 없음)에서 좌측 코드 수정 과정과 우측 실제 `mousetrap` CLI·`mousetrap_probe.verify_equivalence()` 출력을 함께 캡처한 화면입니다. 기준선 정적 분석(`262 ms`), 위험 수정 차단(`134 ms`, `exit 2`), 안전 수정 동치성 통과(`139 ms`, `exit 0`), 수정 후 `STATIC_CLEAN` 재스캔(`252 ms`)까지 총 **788 ms**가 소요됩니다.

<p align="center">
  <img src="./assets/mousetrap-cli-live.gif" alt="좌측 코드 수정과 우측 MouseTrap 실제 CLI 실행 병기 캡처: 기준선 분석 262ms, INPUT_MUTATION_VIOLATION 차단 134ms(exit 2), 동치성 통과 139ms(exit 0), STATIC_CLEAN 재스캔 252ms (총 788ms)" width="100%">
</p>

---

## 두 단계 중 어디에 시간이 더 걸렸을까?

[첫 번째 예제](./examples/pipeline_bench.cpp)에는 서로 다른 두 작업이 들어 있습니다. 첫 번째 작업은 누적값을 계산해 출력에 반영한 뒤, 별도의 구조체 배열을 순회하며 각 원소에서 필요한 값을 읽습니다. 두 번째 작업은 입력값에 계수를 곱하고 상수를 더하는 연산만 수행합니다.

Clang 18로 컴파일한 x86-64 환경의 기록을 보면, 첫 번째 작업에는 반복당 457.06 µs가 걸렸습니다. 누적 연산에 약 51%, 구조체 배열을 순회하는 데 나머지 49%를 썼습니다.

벡터화가 막힌 곳은 첫 번째 단계였지만, 두 번째 단계에도 그만큼 시간이 들었습니다.

두 번째 작업의 실행 시간은 62.83 µs였습니다. 두 시간의 비율은 약 7.27배입니다. 계산식이 달라졌고 처리 단계도 하나 빠졌으므로 이 수치에서 벡터화만의 효과를 분리할 수는 없습니다. 또한 이 예제의 작업 집합(1.5 MB)은 L2/LLC 캐시 안에 들어갈 수 있어, 보고서에도 실사용 크기에서 다시 확인하라는 `CACHE_RESIDENT_WORKING_SET` 경고가 함께 표시됩니다.

그렇다면 같은 결과를 유지하면서 구현만 바꿨을 때는 어떨까?

[동등 작업 비교 예제](./examples/equivalent_traversal.cpp)에서는 행 우선 2차원 배열에서 열 우선 순회(`traverse_col_major`)와 행 우선 순회(`traverse_row_major`)가 완전히 같은 식(`dst[i] = src[i] * gain[i] + 0.5f`)을 계산하도록 고정했습니다. Clang 18(Intel Xeon x86-64, L3 45 MiB) 환경에서 두 실행 순서를 교대(`ab` / `ba`)하며 각 10회 독립 측정한 결과는 다음과 같습니다.

- **출력 동치성 검증**: `verify_equivalence` (`rtol=0, atol=0`, 입력 불변성 검사 포함)에서 작은 경계 입력(`7 × 13`)과 측정 크기 모두 `maxAbsDiff = 0`으로 통과했습니다. 한 원소에 의도적으로 오차를 주입한 대조 실험(`--inject-drift`)에서는 `mousetrap check`와 `mousetrap diff` 모두 `SEMANTIC_DRIFT`를 보고하고 종료 코드 `2`로 실패했습니다.
- **소형 작업 집합 (`256 × 521`, 1.53 MiB, 캐시 상주)**: 실행별 평균 시간의 중앙값은 열 우선 `420.33 µs`, 행 우선 `72.06 µs`였습니다(실행별 비율 중앙값 `5.81배`, `CACHE_RESIDENT_WORKING_SET` 경고 표시).
- **대형 작업 집합 (`2048 × 4103`, 96.16 MiB > L3 45 MiB)**: 실행별 평균 시간의 중앙값은 열 우선 `388.92 ms`, 행 우선 `8.89 ms`였습니다(실행별 비율 중앙값 `44.28배`, 캐시 상주 경고 해소).

생성된 어셈블리를 확인해 보니 Clang 18은 `traverse_col_major`에 `cols == 1` 런타임 가드를 붙여 다열 입력(`cols > 1`)에서는 스칼라 스트라이드 폴백으로 분기시켰습니다. 따라서 이 차이는 메모리 접근 국소성과 실제 SIMD 실행 여부가 함께 바뀐 결과이며, 하드웨어 카운터 없이 한 가지 원인으로 환원할 수 없습니다. 전체 원자료와 재현 절차는 [`docs/equivalent-workload.md`](./docs/equivalent-workload.md)(영문)에 정리했습니다.

---

## 빠른 시작

MouseTrap 자체는 **Node.js 18+** 내장 기능만으로 동작하므로 별도의 npm 패키지 설치(`npm install`)가 필요하지 않습니다. 다만 분석 대상에 따라 아래 외부 도구를 사용자가 준비해야 합니다.

- **C/C++ 라이브 컴파일·실행**: `clang++`, `g++`, 또는 MSVC `cl.exe`
- **CUDA 커널 컴파일**: NVIDIA `nvcc` / `ptxas` (이미 추출한 `.ptx` 파일만 분석할 때는 불필요)
- **Python 분석**: Python 3 (`--profile-cpu`는 표준 라이브러리 `cProfile`만 사용)
- **외부 프로파일러 연동**: 사전에 추출한 `ncu`/`nsys` CSV, PyTorch Kineto JSON, Scalene JSON, `py-spy` Speedscope JSON

```bash
git clone https://github.com/MouseCastle/mousetrap.git
cd mousetrap

# 1. 두 진단 작업을 비교하고 단일 HTML 보고서 생성
node src/cli.mjs analyze examples/pipeline_bench.cpp \
  --out build/ir.json \
  --export-html build/report.html

# 2. 같은 계산을 수행하는 2차원 순회 A/B 비교 + verify_equivalence() 검증
node src/cli.mjs analyze examples/equivalent_traversal.cpp
```

생성된 `build/report.html`을 브라우저에서 열면 컴파일러 진단, 단계별 소요 시간, `agentPlan` v2를 한 화면에서 확인할 수 있습니다. 저장소 테스트 전체(`52 + 8 + 36 = 96`건)를 돌리려면 `npm test`를 실행합니다.

---

## 다른 입력 분석

분석 대상에 따라 명령을 달리 실행합니다. 별도 GPU·프로파일러 출력 파일이 필요한 예제는 사전 조건을 함께 적었습니다.

```bash
# C++ 컴파일 전용 정적 분석 (실행 없이 벡터화 차단 줄·구조체 false sharing 점검)
node src/cli.mjs analyze examples/pipeline_bench.cpp --static

# CUDA 커널 또는 독립 PTX 분석 (.cu는 nvcc 필요, .ptx는 파일만으로 실행 가능)
node src/cli.mjs analyze examples/kernels_cuda.cu --arch sm_86 --block-dim 256

# Nsight Compute / Systems CSV 분석 (사전 추출한 CSV 파일 필요)
node src/cli.mjs analyze ncu_export.csv --ncu-source-csv ncu_source.csv --export-html build/ncu.html
node src/cli.mjs analyze nsys_stats.csv --export-html build/nsys.html

# Python: 정적 AST + LUT 분석(Python 3만으로 실행) 또는 --profile-cpu(예제 스크립트의 numpy 등 의존성 필요)
node src/cli.mjs analyze examples/python_pipeline_bench.py --static --lut templates/lut/pytorch.lut.json
node src/cli.mjs analyze examples/python_pipeline_bench.py --profile-cpu --lut templates/lut/pytorch.lut.json

# 기존에 빌드한 실행 파일(--bin)과 기준 IR(--baseline) 비교 및 게이트 검증
node src/cli.mjs diff build/base.json build/head.json
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
```

---

## 어디까지 알 수 있는가

MouseTrap은 한 단계의 분석 결과만으로 병목을 단정하지 않고, 확인된 근거와 추가로 필요한 증거를 구분합니다.

- **정적 C++ / CUDA / PTX (`--static`, `nvcc`, `.ptx`)**  
  컴파일러 벡터화 진단과 차단된 소스 줄, `ptxas` 레지스터·스필·정적 공유 메모리, 아키텍처 점유율, 보수적 PTX 스트라이드 추적, 호스트-디바이스 동기화·할당 패턴을 확인합니다. 실제 실행 시간 비중, 동적 공유 메모리 크기(미지정 시), 실제 글로벌 메모리 coalescing 섹터 수, L1/L2 적중률, 워프 스톨은 실행 중 측정이 필요합니다.

- **Nsight Compute (`ncu`)**  
  SM·Tensor·DRAM 처리율, L1/L2 적중률, 요청당 글로벌 로드 섹터 수, 공유 메모리 뱅크 충돌, 실측 점유율, 주요 워프 스톨 원인, `--page source` 줄 단위 귀속을 확인합니다. 호스트 측 런치 공백, 스트림 간 동기화 대기, CUDA Graph 재구축, PCIe/NVLink 중첩 여부는 타임라인 분석이 필요합니다.

- **Nsight Systems (`nsys`)**  
  CPU가 CUDA API 호출(런치·동기화·전송)에 쓴 시간 분포를 확인합니다. 초기 `cudaMalloc`과 지연 로딩 스파이크를 분리하고, CUDA Graph 재생 구간을 보호하며, 중첩 여부가 증명되지 않으면 동기화 병목으로 단정하지 않고 `GPU_VERIFY_OVERLAP`을 표시합니다. CPU가 API 호출을 기다리는 동안 GPU에서 다른 연산이 함께 돌았는지는 같은 구간의 스트림 타임라인(`cuda_gpu_trace`)을 확인해야 합니다.

- **Python 정적 분석 및 LUT (`.py --static`, `--lut`)**  
  라이브러리에 종속되지 않는 AST 분석과 엄격히 검증된 선언형 JSON LUT(`mousetrap-lut/1`), 그리고 인플레이스 수정 안전 차단(`BLOCK_DEFENSIVE_COPY`, `BLOCK_LIVE_OUT_ALIAS`)을 제공합니다. 정적 분석만으로는 실제 실행 시간 비중을 알 수 없으므로 항상 `causeConfirmed: false` (`VERIFY_CAUSE`)로 남깁니다.

- **Python + 프로파일러**  
  실행 시간 비중 `5%` 이상인 핫 라인을 확인하고 `5%` 미만 콜드 구간을 걸러 냅니다. PEP 669 네이티브 호출 귀속, `importlib` 초기화 희석 제외, 텐서 스트라이드 검사, Kineto 동기화·복사 연관을 지원합니다. 네이티브 커널 내부의 마이크로아키텍처 병목은 `ncu`나 PTX 단계로 넘겨 확인해야 합니다.

- **런타임 출력 동치성 게이트 (`mousetrap_probe.h` / `.py` + `diff` / `check`)**  
  입력 버퍼 불변성, 출력 길이·타입·형태 계약, `rtol`/`atol`/`topk` 수치 일치, 반복 실행 동시성 흔들림을 검사합니다. 이 보장은 선언한 계약과 호출자가 넣은 테스트 입력 범위에만 적용됩니다.

---

## 결과 검증

MouseTrap은 해석을 흐리는 네 가지 개념을 서로 섞지 않습니다.

- **지연 시간과 처리량**: 반복당 실행 시간이 줄었다고 전체 처리량이나 실사용 지연 목표가 자동으로 달성되지는 않습니다.
- **메모리 할당과 복사**: 의도적인 프레임 스냅샷 보존 복사(`RETENTION_SNAPSHOT_PROTECTED`)를 불필요한 중복 복사로 오탐하지 않도록 분리합니다.
- **비동기 호출과 실제 연산 중첩**: 비동기 API를 호출했다는 사실만으로 CPU/GPU 연산과 데이터 전송이 실제로 겹쳐 실행됐다고 단정하지 않습니다.
- **정적 후보와 확인된 원인**: 정적 스캔 결과는 어디까지나 후보이며, 실제 핫패스 여부는 프로파일링으로 확인해야 합니다.

`mousetrap check`는 다음 종료 코드로 게이트 결과를 반환합니다.

- `0`: 통과
- `1`: `NO_USABLE_EVIDENCE`, 불완전한 프로파일러 스키마(`VERIFY_SCHEMA`), 또는 안전 차단(`safetyBlocks`)
- `2`: `SEMANTIC_DRIFT`(출력 동치성 실패) 또는 기준 대비 성능·벡터화 회귀
- `3`: 허용치를 넘은 고심각도 호스트-디바이스 아키텍처 결함

최종 최적화 목표를 정하고 변경을 채택할지 결정하는 주체는 MouseTrap이 아니라 호출자(엔지니어 또는 상위 에이전트)입니다.

---

## MCP와 Agent Skill

무의존성 stdio MCP 서버를 실행합니다.

```bash
node src/cli.mjs mcp
```

MCP 클라이언트 설정에 추가할 때 `/path/to/mousetrap`은 실제 저장소 경로로 바꿔 넣습니다.

```json
{
  "mcpServers": {
    "mousetrap": {
      "command": "node",
      "args": ["/path/to/mousetrap/src/cli.mjs", "mcp"]
    }
  }
}
```

- **`mousetrap_analyze`** — C++, CUDA/PTX, Nsight CSV, Python/프로파일러 트레이스, 다중 파일 프로젝트를 분석해 Markdown 보고서와 `agentPlan` v2를 반환합니다.
- **`mousetrap_static_scan`** — 워크로드를 실행하지 않고 C++/CUDA/PTX/Python 정적 분석을 수행합니다.
- **`mousetrap_diff`** — 저장된 두 IR 스냅샷을 비교해 실행 시간 비율, 병목 이동, 벡터화·퓨전 회귀, `SEMANTIC_DRIFT`를 확인합니다.
- **`mousetrap_check`** — Roofline, 호스트-디바이스 결함, 성능 회귀, 출력 동치성 게이트를 검증합니다(`exit 0/1/2/3`).

대상 프로젝트에 기본 Agent Skill(`.agents/skills/mousetrap-workflow/SKILL.md`)을 설치하려면 아래 명령을 실행합니다.

```bash
node src/cli.mjs init-agent /path/to/project --domain cpp-cuda --with-bench
```

---

## 더 읽어 보기

아래 심화 문서는 영문으로 제공됩니다.

- [**동등 작업 A/B 비교 재현 문서 (`docs/equivalent-workload.md`)**](./docs/equivalent-workload.md) (영문) — 비교 계약, Clang 18 어셈블리 확인, 드리프트 주입 음성 대조군, 20회 교대 측정 원자료
- [**분석 레퍼런스 · 툴체인 · Probe 가이드 (`docs/analysis-reference.md`)**](./docs/analysis-reference.md) (영문) — 플랫폼별 툴체인 표, Nsight/PTX/Python 세부 정규화, `agentPlan` v2 상태표, `mousetrap_probe.h` 코드 예시, 확장 CLI
- [**선언형 Python LUT 가이드 (`docs/LUT_GUIDE.md`)**](./docs/LUT_GUIDE.md) (영문) — 프로젝트별 `.mousetrap.lut.json`(`mousetrap-lut/1`) 작성 및 검증 방법
- [**변경 이력 (`CHANGELOG.md`)**](./CHANGELOG.md) (영문) — 버전별 수정 내역 (`v0.9.5` 이하)

---

## 관련 프로젝트

- [**MouseLens**](https://github.com/MouseCastle/mouselens) — C/C++, CUDA, Python 코드가 SIMD 레인, 캐시 접근, GPU 워프, 프로파일러 오버레이에 어떻게 대응하는지 에디터에서 바로 보여 주는 시각화 렌즈 (VS Code / Cursor + CLI)
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — 낯선 코드베이스에서 Tree-sitter AST로 필요한 구현과 변경 영향을 찾는 경량 탐색 도구 (CLI + MCP)
- [**MousePad**](https://github.com/MouseCastle/mousepad) — 다양한 주제의 설명서, 연결형 학습 자료, SVG 다이어그램, 오프라인 Canvas 시뮬레이션을 작성하는 지식 저작 툴셋

## 라이선스

MIT — [LICENSE](./LICENSE)를 참고하세요.
