// include/lamina/core/fatal.hpp - a run's end on an error, its message already printed (run_owned.hpp's run_owned
// and check_owned return its code).
#pragma once

namespace lamina::core {

/// The run's end on an error (LAMINA_CK's, a missing tensor's ...): its message is printed, run_owned returns `code`
struct Fatal {
    int code;
};

}   // namespace lamina::core
