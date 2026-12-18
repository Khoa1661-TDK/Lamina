// include/lamina/nemochonk/engine.hpp - Mistral 5 / NemoChonk Nano (GGUF architecture `nemochonk`) engine path.
#pragma once

namespace lamina::nemochonk {

/// Engine entry point (compatible with lamina-engine --serve and standalone CLI generate mode).
int run(int argc, char** argv);

/// Argument validation without loading weights. Returns 0 on valid args, else exit code.
int check_args(int argc, char** argv);

}   // namespace lamina::nemochonk
