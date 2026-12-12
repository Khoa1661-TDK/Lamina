// include/lamina/gemma4/engine.hpp - the Gemma 4 (GGUF architecture gemma4) engine path as a library: `lamina-engine`
// hands a gemma4 model to it at the top of main (the family switch), and lamina-gemma4 is a thin wrapper around the
// same entry point.  See src/gemma4/gemma4_serve.cpp (and gemma4_engine.hpp, the engine).
#pragma once

namespace lamina::gemma4 {

/// The engine's command line (lamina-engine's flag names where they mean the same thing: --native / --model,
/// --max-context, --serve, --tokens, --n, --force, --dump-full-logits, --drafter, --drafts-per-step).  Returns the
/// process exit code.
int run(int argc, char** argv);

/// run()'s parse of the command line alone: 0, else the exit code with the reason on stderr.
int check_args(int argc, char** argv);

}   // namespace lamina::gemma4
