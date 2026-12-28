#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>

#include "Vepv32_pynq_top.h"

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
        board_.host_input_enable = 1;
        board_.host_input_we = 15;
        board_.host_input_addr = address;
        board_.host_input_data = value;
        tick();
        board_.host_input_enable = 0;
        board_.host_input_we = 0;
    }

    uint32_t read(unsigned address) {
        board_.host_input_enable = 1;
        board_.host_input_addr = address;
        tick();
        board_.host_input_enable = 0;
        return board_.host_input_read;
    }

private:
    Vepv32_pynq_top board_;

    void tick() {
        board_.clk = 0;
        board_.eval();
        board_.clk = 1;
        board_.eval();
    }
};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: image_sim SIZE single|balanced INPUT\n";
        return 2;
    }
    const unsigned size = std::stoul(argv[1]);
    if (size != 10 && size != 12) return 2;
    const bool balanced = std::string(argv[2]) == "balanced";
    Board board(balanced ? 26 : 27);
    std::ifstream input(argv[3], std::ios::binary);
    std::array<unsigned char, 432> pixels;
    const auto bytes = 3 * size * size;
    for (unsigned image = 0; input.read(reinterpret_cast<char*>(pixels.data()), bytes); ++image) {
        for (unsigned offset = 0; offset < bytes; offset += 4) {
            uint32_t word = 0;
            for (unsigned k = 0; k < 4; ++k) word |= uint32_t(pixels[offset + k]) << (8 * k);
            board.write(offset, word);
        }
        const uint32_t tag = (image + 1) | (balanced ? 0x80000000u : 0u);
        board.write(0x200, tag);
        unsigned cycles = 0;
        while (board.read(0x204) != tag) {
            if (++cycles > 120000) {
                std::cerr << "No response for image " << image << '\n';
                return 1;
            }
        }
        const auto status = board.read(0x228);
        std::cout << image << ',' << (status & 255) << ',' << ((status >> 8) & 255)
                  << ',' << board.read(0x208) << ',' << board.read(0x20c)
                  << ',' << board.read(0x210) << ',' << board.read(0x230);
        for (unsigned address = 0x234; address < 0x248; address += 4) {
            const auto pair = board.read(address);
            std::cout << ',' << int16_t(pair & 65535) << ',' << int16_t(pair >> 16);
        }
        std::cout << '\n';
    }
    return !input.eof() || input.gcount() != 0;
}
