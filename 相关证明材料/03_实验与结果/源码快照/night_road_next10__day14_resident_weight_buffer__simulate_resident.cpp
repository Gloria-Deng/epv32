#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include "Vepv32_pynq_top.h"
#include "Vepv32_pynq_top___024root.h"

double sc_time_stamp() { return 0; }
class Board {
public:
    explicit Board(unsigned mode) {
        tick();
        board_.axi_reset_n = 1;
        board_.host_control = 0x80000000u | (mode << 16);
        tick();
    }
    void write(unsigned address, uint32_t value) {
        board_.host_input_enable = 1; board_.host_input_we = 15;
        board_.host_input_addr = address; board_.host_input_data = value; tick();
        board_.host_input_enable = 0; board_.host_input_we = 0;
    }
    uint32_t read(unsigned address) {
        board_.host_input_enable = 1; board_.host_input_addr = address; tick();
        board_.host_input_enable = 0; return board_.host_input_read;
    }
    void debug() const {
        std::cerr << " pc=" << std::hex << board_.rootp->epv32_pynq_top__DOT__u_core__DOT__pc_q
                  << " tag_in=" << board_.rootp->epv32_pynq_top__DOT__continuous_image__DOT__tag_in
                  << " tag_out=" << board_.rootp->epv32_pynq_top__DOT__continuous_image__DOT__tag_out << '\n';
    }
    void state(const std::string& name) const {
        auto* root = board_.rootp;
        std::cerr << "STATE " << name << " ranges=" << std::hex
                  << root->epv32_pynq_top__DOT__WBUF0_BASE << "-" << root->epv32_pynq_top__DOT__WBUF0_END << ","
                  << root->epv32_pynq_top__DOT__WBUF1_BASE << "-" << root->epv32_pynq_top__DOT__WBUF1_END << ","
                  << root->epv32_pynq_top__DOT__WBUF2_BASE << "-" << root->epv32_pynq_top__DOT__WBUF2_END
                  << " pc=" << root->epv32_pynq_top__DOT__u_core__DOT__pc_q
                  << " extra8=" << unsigned(root->epv32_pynq_top__DOT__continuous_image__DOT__result[13]);
#ifdef EPV_WBUF36_ENABLE
        std::cerr << std::dec << " WBUF hits=" << root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__u_wbuf36__DOT__hits
                  << " misses=" << root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__u_wbuf36__DOT__misses
                  << " fills=" << root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__u_wbuf36__DOT__fills
                  << " groups=" << root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__u_wbuf36__DOT__group_changes;
#endif
        std::cerr << '\n';
    }
private:
    Vepv32_pynq_top board_;
    bool trace_done = false;
    unsigned trace_count = 0;
    void tick() {
        board_.clk = 0; board_.eval(); board_.clk = 1; board_.eval();
#ifdef EPV_WBUF36_ENABLE
        auto* root = board_.rootp;
        if (!trace_done && root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__wbuf_request) {
            std::cerr << "TRACE " << std::hex << root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__base
                      << std::dec << " in_range=" << unsigned(root->epv32_pynq_top__DOT__u_core__DOT__G_EPV__DOT__u_epv__DOT__wbuf_in_range) << '\n';
            if (++trace_count == 24) trace_done = true;
        }
#endif
    }
};
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const std::string name = argv[1];
    const unsigned mode = std::stoul(argv[2]);
    const bool adaptive = std::stoul(argv[3]) != 0;
    std::ifstream input(argv[4]);
    if (!input) return 2;
    std::array<uint32_t, 128> pixels{};
    for (auto& word : pixels) { std::string text; input >> std::hex >> text; word = std::stoul(text, nullptr, 16); }
    Board board(mode);
    for (unsigned i = 0; i < pixels.size(); ++i) board.write(i * 4, pixels[i]);
    const uint32_t tag = 1u | (adaptive ? 0x80000000u : 0u);
    board.write(0x200, tag);
    unsigned cycles = 0;
    while (board.read(0x204) != tag) {
        if (++cycles > 200000) {
            std::cerr << "timeout " << name;
            board.debug();
            return 1;
        }
    }
    std::array<uint32_t, 14> result{};
    for (unsigned i = 0; i < 6; ++i) result[i] = board.read(0x208 + i * 4);
    for (unsigned i = 0; i < 8; ++i) result[i + 6] = board.read(0x228 + i * 4);
    std::cout << name << ',' << result[0] << ',' << result[1] << ',' << result[2];
    for (unsigned i = 0; i < 10; ++i) std::cout << ',' << int(int8_t(result[3 + i / 4] >> (8 * (i % 4))));
    std::cout << ',' << result[6] << ',' << result[7] << ',' << result[8];
    for (unsigned i = 0; i < 10; ++i) std::cout << ',' << int(int16_t(result[9 + i / 2] >> (16 * (i % 2))));
    std::cout << '\n';
    board.state(name);
    return 0;
}
