# MouseTrap

**하위 프로파일러 위 상윗단에서 병목·안전성·트레이드오프를 진단하는 결정론적 검증 시스템.**

[English](./README.md) | 한국어

`nsys`·`ncu`·`VTune`·`perf`·Kineto 같은 하위 프로파일러나 벤더 종속 단일 기기 커널 튜너 **위 상윗단에서 동작하는 Zero-LLM · 무의존성 결정론적 검증 엔진**(CLI + MCP)입니다. 벤더 중립 경계로 프로파일·트레이스·IR(`MLIR`/`HLO`)을 수집해 **CPU·GPU·NPU·TPU·커스텀 FPGA/ASIC 및 멀티스레드·IPC 파이프라인** 전반의 병목과 안전 계약을 진단하며, 현재 **C/C++, CUDA/PTX, Python**을 지원하고 공통 IR/트레이스 기반으로 타 언어로 확장할 수 있습니다. 메모리 안전성·동치성·순서 계약·트레이드오프·검증 이력을 기계적으로 고정해 엔지니어가 설계와 서비스 의사결정에 집중할 수 있게 합니다.

<p align="center">
  <img src="./assets/mousetrap-architecture-ko.svg" alt="MouseTrap v0.11 상윗단 아키텍처: 하위 프로파일러·트레이스·MLIR/HLO IR을 벤더 중립 경계로 수집해 크로스레이어 진단, 안전·순서 게이트, 트레이드오프 원장, 증거 이력을 엔지니어와 에이전트·CI 게이트에 제공" width="100%">
</p>

*하위 프로파일러와 단일 기기 커널 튜너 위 상윗단에서, 원시 트레이스와 IR을 검증된 안전 게이트·트레이드오프·증거 이력으로 정리해 엔지니어와 에이전트·CI 루프에 전달합니다.*

<details>
<summary>실제 CLI &amp; MCP 폐루프 데모 (PyTorch)</summary>

<p align="center">
  <img src="./assets/mousetrap-cli-live.gif" alt="PyTorch Decoder.forward 실제 CLI 실행 캡처: L6 x.clone() 보호, 위험 수정 exit 2 차단, 안전 수정 exit 0 통과, 총 788ms" width="100%">
</p>

*PyTorch `Decoder.forward` 실제 CLI 캡처(`총 788 ms`): `L6 x.clone()` 보호, 위험한 복사 제거 수정 차단(`exit 2`), 안전한 분기 없는 `L9` 수정 통과(`exit 0`), 사후 재스캔 클린 확인.*

<p align="center">
  <img src="./assets/mousetrap-demo.gif" alt="PyTorch Decoder.forward MCP 폐루프 데모" width="100%">
</p>

</details>

---

## 빠른 시작

**Node.js 18+**만으로 동작합니다(외부 npm 의존성 없음). 로컬 컴파일러(`clang++`/`g++`/`cl.exe`/`nvcc`), Python 3, 또는 추출된 프로파일러 리포트(`ncu`/`nsys`/Kineto/`cProfile`)를 그대로 연동합니다.

```bash
git clone https://github.com/MouseCastle/mousetrap.git && cd mousetrap
node src/cli.mjs analyze examples/equivalent_traversal.cpp --out build/ir.json --export-html build/report.html
node src/cli.mjs diff build/base.json build/head.json
node src/cli.mjs check ./src --bin ./build/bench_smoke --baseline .mousetrap/baseline.json
npm test   # 146개 테스트 (코어, 증거 파이프라인, 실전 워크로드 회귀, 가속기 경계면, 시스템 조화, 증거 원장)
```

CUDA/PTX, Nsight CSV, Python LUT, CMake 확장 CLI 레시피는 [`docs/analysis-reference.md`](./docs/analysis-reference.md)를 참고하세요.

### MCP 서버 및 Agent Skill 연동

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

- **`mousetrap_analyze`** — C++, CUDA/PTX, Nsight, Python 프로파일러 증거를 결합해 안전 차단과 판단 보류가 포함된 실행 계획을 생성합니다.
- **`mousetrap_static_scan`** — 코드를 실행하지 않고 컴파일러/PTX 사실과 위험한 수정 차단 지점을 정적으로 점검합니다.
- **`mousetrap_diff`** — 두 IR 스냅샷을 비교해 실행 시간 비율, 병목 이동, 의미 드리프트, 검증 계약 약화를 탐지합니다.
- **`mousetrap_check`** — 성능 회귀, 안전 차단, 수치 드리프트, 계약 약화를 게이트로 검증합니다(`exit 0/1/2/3`).
- **`mousetrap_ledger_status`** — 시간축 시스템 증거 원장(`mousetrap-ledger/1`)을 읽기 전용으로 조회합니다(유효 불변식, 기각 이력, SHA-256 신선도, 비교 가능성).

프로젝트에 기본 Agent Skill 설치: `node src/cli.mjs init-agent /path/to/project --domain cpp-cuda --with-bench`.

---

## 실존 오픈소스 서비스 4종 검증 결과

수정하지 않은 업스트림 오픈소스 4종을 **Linux RTX 4070 (`sm_89`)** 및 **macOS Apple Silicon M4 (`arm64`)**에서 검증했습니다:

<p align="center">
  <img src="./assets/mousetrap-real-oss-benchmarks.svg" alt="openai/whisper, ultralytics YOLO11n, google-deepmind/mujoco, ggml-org/llama.cpp 4종 오픈소스 벤치마크 결과" width="100%">
</p>

<details>
<summary>6축 검증 스코어카드 (6-Axis Scorecard)</summary>

<p align="center">
  <img src="./assets/mousetrap-real-oss-scorecard.svg" alt="4종 오픈소스 서비스 6축 검증 스코어카드" width="100%">
</p>

</details>

| 서비스 | 트레이스 → 계획 | 안전 차단 / 게이트 | 실측 결과 |
| :--- | :--- | :--- | :--- |
| **`openai/whisper`** (RTX 4070) | `264.7 MB → 7.51 KB` | 라이브-아웃 복사 보호; 드리프트/계약 약화 시 `exit 2` | 동기화 `-93.7%`, `p50 -2.6% / p99 -2.9%`, `pytest 26/26`, 드리프트 `0%` |
| **`ultralytics` YOLO11n** (RTX 4070) | `424.3 MB → 1.69 KB` | 아카이브 프레임 복사 보호(삭제 시 `exit 2`) | 동기화 `-35.4%`, `+6.1% FPS` (`A-B-B-A`), 손상 `0/200` |
| **`google-deepmind/mujoco`** (M4) | 무수정 PEP 669 (`0` LUT) | 단순 버퍼 재사용 차단(`exit 1`, `99%` 손상 예방) | `p50 -14.4% / p99 -21.9%` (`A-B-B-A`), `4,000/4,000`프레임 드리프트 `0%` |
| **`ggml-org/llama.cpp`** (RTX 4070) | `14.89 KB → 0.84 KB` | 정상 HEAD 정직한 기권(오탐 `0`, 드리프트 시 `exit 2`) | `368.33 tok/s`, `ctest 5/5`, 수정 파일 `0`개 |

전체 검증 절차, 세부 수치, `v0.9.6`–`v0.9.7` 필드 버그 수정 내역: [**`docs/real-oss-verification.md`**](./docs/real-oss-verification.md)(영문).

---

## 다른 도구와의 역할 구분

| 분류 | 대표 도구 | 주된 역할 | MouseTrap과의 차이 |
| :--- | :--- | :--- | :--- |
| **보안 / 정적 규칙** | Semgrep MCP, CodeQL | AppSec 및 일반 코드 규칙 | 프로파일러 융합, PTX/어셈블리 연관, 메모리 앨리어싱 성능 게이팅 제공 |
| **프로파일러 요약기** | PerfDigest-MCP, Tachyon | 하드웨어 프로파일러 요약 | 차단형 안전 가드, 무수정 런타임 덮어쓰기 감지, 계약 우회 방지 게이트 포함 |
| **자율 커널 합성기** | KernelBlaster, KernelAgent | 단일 커널 생성 및 오토튜닝 | 다계층 호스트↔디바이스 파이프라인용 경량 결정적 안전 게이트 |
| **MouseTrap** | `mousetrap` (CLI + MCP) | **성능 안전 · 증거 게이트** | 크로스레이어 진단, 위험 수정 차단, 동치성 게이팅, 정직한 판단 보류 통합 |

---

## 계층별 증명 범위

| 계층 | 확인하는 사실 | 차단하는 위험 | 추가로 필요한 근거 |
| :--- | :--- | :--- | :--- |
| **정적 분석 (C++ / CUDA / PTX / Python)** | 벡터화 진단, PTX 스필·점유율·스트라이드, 동기화/할당 안티패턴, LUT 매칭 | 방어적 복사, 라이브-아웃 앨리어싱, 정적 루프 슬롯 덮어쓰기 | 실제 실행 시간 비중 및 하드웨어 카운터 |
| **프로파일러 (`ncu` / `nsys` / Kineto / `cProfile`)** | 실측 핫 라인(`>= 5%`), SM/DRAM/뱅크 스톨, 런치·동기화·복사 병목 | 콜드 구간 노이즈(`< 5%`), 초기 할당·CUDA Graph 재생 오탐 | 중첩 확인용 스트림 타임라인, 네이티브 커널용 `ncu`/PTX |
| **가속기 경계면 (`--accel-trace` / `--accel-ir`)** | GPU/NPU/TPU/LPU Chrome Trace 및 MLIR/HLO 8-Lane 분석(Matrix/SFU/DMA/폴백/재컴파일/SRAM 스필) | 초기 컴파일 희석(`steadyWallUs`), 중첩 드레인 동기화 오탐(`syncIdleUs`), 컴파일 전용 오탐 | 하드웨어 고유 카운터 및 E2E `A-B-B-A`/VRAM 검증 |
| **시스템 조화 & 증거 원장 (`--system-trace` / `ledger`)** | 멀티스레드·IPC 꼬리 지연 증폭, 비핵심 간섭, 순서 마진, 종료 근접, SHA-256 신선도 | 선언된 `sloContract`·`orderingContracts` 위반, 계약 약화(`exit 2`), 기각 경로 재시도 | 초저비용 외부 트레이스(eBPF/ftrace/ring) 및 근접 경계용 TSan/Jitter |
| **무수정 런타임 스니퍼 (PEP 669)** | 사용자 코드 수정 없이 비연속 뷰 및 실시간 포인터·버퍼 재사용 감지 | 런타임 포인터 불안정 및 루프 슬롯 덮어쓰기(`exit 1`) | 네이티브 커널 마이크로아키텍처(`ncu`/PTX) |
| **동치성 게이트 (`diff` / `check`)** | 입력 변조, 수치·스키마 드리프트, 동시성 흔들림, 시간·벡터화 회귀 | 의미 드리프트 및 검증 계약 약화(`exit 2`) | 호출자가 선언한 계약과 대표 테스트 입력 |

근거가 부족하거나 모호할 때는 추측하지 않고 `VERIFY_CAUSE` 또는 `VERIFY_SCHEMA`로 정직하게 판단을 보류합니다.

---

## 더 읽어 보기 및 관련 프로젝트

- **심화 문서 (영문)**: [`docs/system-harmony.md`](./docs/system-harmony.md) · [`docs/accelerator-boundary.md`](./docs/accelerator-boundary.md) · [`docs/real-oss-verification.md`](./docs/real-oss-verification.md) · [`docs/equivalent-workload.md`](./docs/equivalent-workload.md) · [`docs/analysis-reference.md`](./docs/analysis-reference.md) · [`docs/LUT_GUIDE.md`](./docs/LUT_GUIDE.md) · [`CHANGELOG.md`](./CHANGELOG.md)
- [**MouseLens**](https://github.com/MouseCastle/mouselens) — VS Code / Cursor 및 CLI에서 SIMD·캐시·GPU 워프·프로파일러를 인라인 시각화합니다.
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Tree-sitter AST 기반 경량 코드 탐색 및 변경 검증 도구 (CLI + MCP).
- [**MousePad**](https://github.com/MouseCastle/mousepad) — 설명서, 연결형 학습 자료, SVG 다이어그램, 오프라인 인터랙티브 HTML 저작 툴셋.

MIT 라이선스 — [LICENSE](./LICENSE) 참고.
