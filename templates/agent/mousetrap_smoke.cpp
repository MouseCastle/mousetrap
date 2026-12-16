// Minimal MouseTrap Roofline + Semantic Equivalence Smoke Benchmark
// Build with `-I<mousetrap>/include` and run:
//   mousetrap analyze ./src --bin ./build/mousetrap_smoke --out .mousetrap/baseline.json
#include "mousetrap_probe.h"
#include <cassert>
#include <vector>

static std::vector<float> reference_step(const std::vector<float>& in) {
  std::vector<float> out(in.size());
  for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * 1.5f + 0.25f;
  return out;
}

static std::vector<float> candidate_step(const std::vector<float>& in) {
  return reference_step(in); // Replace with optimized implementation
}

int main() {
  const size_t N = 1 << 16;
  std::vector<std::vector<float>> cases = { std::vector<float>(N, 1.0f) };

  auto eq = mousetrap::verify_equivalence(reference_step, candidate_step, cases, 1e-5, 1e-6, true);
  assert(eq.pass && "Candidate drifted from reference oracle");

  mousetrap::Run run("SmokeBaseline", /*warmup=*/2, /*measure=*/10, N);
  auto& s_h2d  = run.stage("PCIe - StageIn",   "stage_in",       "Main").set_domain("pcie-bar");
  auto& s_comp = run.stage("DRAM - Compute",   "candidate_step", "Main").set_domain("host-dram");
  auto& s_vram = run.stage("VRAM - DeviceOp",  "device_op",      "Main").set_domain("device-vram");

  std::vector<float> out;
  for (int it = 0; it < 12; ++it) {
    const bool active = it >= 2;
    if (it == 2) run.mark_measure_start();
    { auto sc = s_h2d.work_scope(active, N * sizeof(float)); }
    { auto sc = s_comp.work_scope(active, N * sizeof(float) * 2); out = candidate_step(cases[0]); }
    { auto sc = s_vram.work_scope(active, N * sizeof(float)); }
  }
  run.attach_equivalence(eq);
  run.finish(!out.empty());
  mousetrap::emit_json();
  return 0;
}
