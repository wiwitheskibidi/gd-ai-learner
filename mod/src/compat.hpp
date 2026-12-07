// Small shims so the same code builds for both targets:
//   Android: Geode 5.11.2 / GD 2.2081 (std::filesystem paths, std::chrono timeouts)
//   PC:      Geode 6.1.0  / GD 2.2091 (asp::fs::Path paths, asp::Duration timeouts)
#pragma once

#include <Geode/Geode.hpp>
#include <chrono>
#include <filesystem>
#include <string>

#if GEODE_COMP_GD_VERSION >= 22091

inline std::filesystem::path toStdPath(asp::fs::Path const& p) {
    auto s = p.string();   // UTF-8
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

inline auto timeoutSecs(int secs) {
    return asp::Duration::fromSecs(secs);
}

#else

inline std::filesystem::path toStdPath(std::filesystem::path const& p) {
    return p;
}

inline auto timeoutSecs(int secs) {
    return std::chrono::seconds(secs);
}

#endif
