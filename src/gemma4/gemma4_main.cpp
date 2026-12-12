// src/gemma4/gemma4_main.cpp - lamina-gemma4: Gemma 4's engine path on its own (the same entry point `lamina-engine`
// switches to for a gemma4 model).
#include "lamina/gemma4/engine.hpp"

int main(int argc, char** argv) { return lamina::gemma4::run(argc, argv); }
