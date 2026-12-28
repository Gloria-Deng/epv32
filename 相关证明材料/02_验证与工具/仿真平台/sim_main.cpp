// sim_main.cpp -- Verilator 仿真的 C++ 测试台主程序：装载镜像、驱动时钟、记录退休/总线轨迹与 UART 输出。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include "Vepv32_trace_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

double sc_time_stamp() { return 0.0; }

static std::string envs(const char* k, const char* dflt) {
  const char* v = std::getenv(k);
  return v ? std::string(v) : std::string(dflt);
}
static uint64_t envu(const char* k, uint64_t dflt) {
  const char* v = std::getenv(k);
  if (!v) return dflt;
  return strtoull(v, nullptr, 0);
}

struct Word { uint32_t idx, data; };

static std::vector<Word> load_img(const std::string& path, uint32_t base) {
  std::vector<Word> v;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "IMAGE_OPEN_FAIL %s\n", path.c_str()); std::exit(2); }
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n <= 0) { std::fclose(f); return v; }
  std::vector<unsigned char> buf((n + 3) & ~3L, 0);
  if (std::fread(buf.data(), 1, (size_t)n, f) != (size_t)n) {
    std::fprintf(stderr, "IMAGE_READ_FAIL %s\n", path.c_str()); std::exit(2);
  }
  std::fclose(f);
  uint32_t w0 = base >> 2;
  for (size_t i = 0; i + 4 <= buf.size(); i += 4) {
    uint32_t d = (uint32_t)buf[i] | ((uint32_t)buf[i+1] << 8)
               | ((uint32_t)buf[i+2] << 16) | ((uint32_t)buf[i+3] << 24);
    v.push_back({w0 + (uint32_t)(i >> 2), d});
  }
  return v;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  const std::string img        = envs("EPV_IMAGE", "");
  const uint64_t    img_base   = envu("EPV_BASE", 0x80000000);
  const uint64_t    maxcyc     = envu("EPV_MAXCYC", 2000000);
  const uint64_t    tohost     = envu("EPV_TOHOST", 0);
  const std::string trace_out  = envs("EPV_TRACE", "");
  const std::string result_out = envs("EPV_RESULT", "results/sim/last.json");
  const bool verbose           = envu("EPV_VERBOSE", 0) != 0;

  Vepv32_trace_top* top = new Vepv32_trace_top;

  VerilatedVcdC* tfp = nullptr;
  if (envu("EPV_WAVE", 0)) {
    Verilated::traceEverOn(true);
    tfp = new VerilatedVcdC;
    top->trace(tfp, 99);
    const std::string wf = envs("EPV_WAVE_FILE", "results/wave/epv.vcd");
    tfp->open(wf.c_str());
    std::fprintf(stderr, "[tb] wave -> %s\n", wf.c_str());
  }

  top->clk = 0; top->rst_n = 0;
  top->bld_en = 0; top->bld_addr = 0; top->bld_wdata = 0;
  top->i_uart_rx = 1;

  std::vector<Word> words = load_img(img, (uint32_t)img_base);
  if (words.empty()) {
    std::fprintf(stderr, "EMPTY_IMAGE (EPV_IMAGE 未设置或文件为空)\n");
    std::exit(2);
  }

  for (size_t i = 0; i < words.size(); ++i) {
    top->clk = 0; top->eval();
    top->bld_en     = 1;
    top->bld_addr   = (uint32_t)(words[i].idx << 2);
    top->bld_wdata  = words[i].data;
    top->clk = 1; top->eval();
  }
  top->bld_en = 0;
  if (verbose) std::fprintf(stderr, "[tb] loaded %zu words\n", words.size());

  for (int i = 0; i < 2; ++i) { top->clk = 0; top->eval(); top->clk = 1; top->eval(); }
  top->rst_n = 1;

  FILE* tr = nullptr;
  if (!trace_out.empty()) {
    tr = std::fopen(trace_out.c_str(), "wb");
    if (!tr) { std::fprintf(stderr, "TRACE_OPEN_FAIL %s\n", trace_out.c_str()); std::exit(2); }
  }

  std::string uart;
  uint64_t cyc = 0, retired = 0, stalls = 0;
  uint32_t commit_val = 0; bool commit_seen = false;
  uint32_t trap_cnt_d = 0;
  std::string stop = "MAXCYC";

  while (cyc < maxcyc) {
    top->clk = 0; top->eval();
    if (tfp) tfp->dump((int)(2*cyc));
    top->clk = 1; top->eval();
    if (tfp) tfp->dump((int)(2*cyc)+1);
    ++cyc;

    if (top->o_tr_valid) {
      ++retired;
      if (tr) {

        if (top->o_tr_regwr && top->o_tr_rd != 0)
          std::fprintf(tr, "R %08x %u %08x\n", top->o_tr_pc, (unsigned)top->o_tr_rd,
                       top->o_tr_wdata);
        if (top->o_tr_memwr)
          std::fprintf(tr, "S %08x %08x %u\n", top->o_tr_addr, top->o_tr_mdata,
                       (unsigned)top->o_tr_mbe);
      }
    } else ++stalls;

    if (tr && top->o_epv_done) {
      if (top->o_epv_vwr) {
        // Verilator 把 >64bit 端口摊成 VlWide<4> (word[k] = bits[32k+31:32k])
        const VlWide<4>& v = top->o_epv_vres;
        std::fprintf(tr, "E %08x 1 %u %08x %08x %08x %08x 0 %08x\n",
                     top->o_epv_pc, (unsigned)top->o_epv_vd,
                     v[3], v[2], v[1], v[0],
                     top->o_epv_vcfg);
      }
      else if (top->o_epv_vcfg_wr)
        std::fprintf(tr, "E %08x 0 0 00000000 00000000 00000000 00000000 1 %08x\n",
                     top->o_epv_pc, top->o_epv_vcfg);
      else
        std::fprintf(tr, "E %08x 0 0 00000000 00000000 00000000 00000000 0 %08x\n",
                     top->o_epv_pc, top->o_epv_vcfg);
    }

    if (tr && top->o_epv_bwe)
      std::fprintf(tr, "B %08x %08x %u\n", top->o_epv_baddr, top->o_epv_bwdata, 15u);

    if (tr && top->o_dbg_trap_cnt != trap_cnt_d) {
      std::fprintf(tr, "T %08x %08x %08x %08x\n", top->o_dbg_mepc,
                   top->o_dbg_mcause, top->o_dbg_mtval, top->o_trap_target);
      trap_cnt_d = top->o_dbg_trap_cnt;
    }

    if (top->o_tr_valid && top->o_tr_memwr && top->o_tr_addr == 0x90000000u) {
      char c = (char)(top->o_tr_mdata & 0xFF);
      uart.push_back(c);
    }

    if (top->o_commit) { commit_seen = true; commit_val = top->o_commit_val; }

    if (commit_seen) { stop = "COMMIT"; break; }

    if (tohost) {

      if (top->o_tr_valid && top->o_tr_memwr &&
          (top->o_tr_addr & ~3u) == (tohost & ~3u)) { stop = "TOHOST"; break; }
    }
  }

  if (tr) std::fclose(tr);
  if (tfp) { tfp->flush(); tfp->close(); delete tfp; tfp = nullptr; }

  {
    std::string dir = result_out;
    size_t p = dir.find_last_of("/\\");
    FILE* f = std::fopen(result_out.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "RESULT_OPEN_FAIL %s\n", result_out.c_str()); std::exit(2); }
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"cycles\": %llu,\n", (unsigned long long)cyc);
    std::fprintf(f, "  \"retired\": %llu,\n", (unsigned long long)retired);
    std::fprintf(f, "  \"nonretire_cycles\": %llu,\n", (unsigned long long)stalls);
    std::fprintf(f, "  \"stop_reason\": \"%s\",\n", stop.c_str());
    std::fprintf(f, "  \"commit_seen\": %s,\n", commit_seen ? "true" : "false");
    std::fprintf(f, "  \"commit_val\": %llu,\n", (unsigned long long)commit_val);
    std::fprintf(f, "  \"tohost_addr\": %llu,\n", (unsigned long long)tohost);
    std::fprintf(f, "  \"image_words\": %zu,\n", words.size());
    std::fprintf(f, "  \"dbg_trap_cnt\": %u,\n", (unsigned)top->o_dbg_trap_cnt);
    std::fprintf(f, "  \"dbg_mepc\": \"0x%08x\",\n", (unsigned)top->o_dbg_mepc);
    std::fprintf(f, "  \"dbg_mtval\": \"0x%08x\",\n", (unsigned)top->o_dbg_mtval);
    std::fprintf(f, "  \"dbg_mcause\": \"0x%08x\",\n", (unsigned)top->o_dbg_mcause);
    std::fprintf(f, "  \"dbg_last_inst\": \"0x%08x\",\n", (unsigned)top->o_dbg_last_inst);
    std::string esc;
    for (char c : uart) {
      if (c == '"' || c == '\\') { esc.push_back('\\'); esc.push_back(c); }
      else if ((unsigned char)c < 0x20 || (unsigned char)c >= 0x7f) {
        char b[8]; std::snprintf(b, sizeof b, "\\u%04x", (unsigned)(unsigned char)c); esc += b;
      } else esc.push_back(c);
    }
    std::fprintf(f, "  \"uart\": \"%s\"\n}\n", esc.c_str());
    std::fclose(f);
  }

  if (verbose) {
    std::fprintf(stderr, "[tb] cyc=%llu retired=%llu stop=%s\n",
                 (unsigned long long)cyc, (unsigned long long)retired, stop.c_str());
    std::fprintf(stderr, "[tb] uart=%s\n", uart.c_str());
  }
#if VM_COVERAGE

  {
    const std::string cov = envs("EPV_COV", "");
    if (!cov.empty()) {
      Verilated::mkdir("logs");
      Verilated::defaultContextp()->coveragep()->write(cov);
      std::fprintf(stderr, "[tb] COV_WRITE %s exists=%d\n", cov.c_str(),
                   (int)(std::fopen(cov.c_str(), "rb") != nullptr));
    }
  }
#endif

  delete top;
  return 0;
}
