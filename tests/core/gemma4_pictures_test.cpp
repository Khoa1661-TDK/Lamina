// tests/core/gemma4_pictures_test.cpp - a Gemma 4 prompt chunk's pictures (lamina/gemma4/pictures.hpp): the chunk
// ends before a picture it would split, and each row's picture row and the last cell it sees.  CPU only.
#include "lamina/gemma4/pictures.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += ok ? 0 : 1;
    };
    // a prompt of 30 cells: a picture of 6 rows at cells 10-15, one of 4 at 20-23
    lamina::program::ImageCells ir;
    ir.cell_row.assign(30, -1);
    for (int i = 0; i < 6; ++i) ir.cell_row[(size_t) (10 + i)] = i;
    for (int i = 0; i < 4; ++i) ir.cell_row[(size_t) (20 + i)] = 6 + i;
    ir.pictures = {{10, 6, 1}, {20, 4, 2}};
    using lamina::gemma4::picture_chunk_rows;
    check(picture_chunk_rows(ir, 0, 12) == 10, "a chunk ends before the picture it would split");
    check(picture_chunk_rows(ir, 0, 16) == 16, "a chunk that ends with a picture");
    check(picture_chunk_rows(ir, 10, 8) == 8, "a chunk that starts with a picture");
    check(picture_chunk_rows(ir, 16, 6) == 4, "the second picture");
    check(picture_chunk_rows(ir, 24, 6) == 6, "past the pictures");
    lamina::program::ImageCells text;
    text.cell_row.assign(30, -1);
    check(picture_chunk_rows(text, 0, 12) == 12, "no picture");

    std::vector<int32_t> rows(6), sees(6);
    check(lamina::gemma4::picture_rows(ir, 8, 6, rows.data(), sees.data()), "rows 8-13 take a picture's");
    check(rows == std::vector<int32_t>{-1, -1, 0, 1, 2, 3}, "their picture rows");
    check(sees == std::vector<int32_t>{8, 9, 15, 15, 15, 15}, "a picture row sees its picture's last cell");
    check(!lamina::gemma4::picture_rows(ir, 24, 6, rows.data(), sees.data()), "rows 24-29: text alone");
    check(sees == std::vector<int32_t>{24, 25, 26, 27, 28, 29}, "a text row sees itself");
    std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed ? 1 : 0;
}
