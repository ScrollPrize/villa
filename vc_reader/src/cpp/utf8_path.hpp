// Locations travel through the reader as UTF-8 std::string: that is what Python,
// JSON and URLs hand it, and what std::filesystem::path gives and takes on Linux,
// macOS and MinGW. Microsoft's standard library instead reads a narrow string given
// to a path, and writes path::string(), in the process's active code page, so on a
// Windows system whose code page is not UTF-8 a name outside ASCII would become
// another file's name (or fail to convert). Go between the two with these, never
// with path's narrow constructor, operator/ on a std::string, or path::string().
#pragma once

#include <exception>
#include <filesystem>
#include <string>
#include <string_view>

namespace vcr {

inline std::filesystem::path utf8Path(std::string_view text)
{
#ifdef _WIN32
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
#else
    return std::filesystem::path(text);
#endif
}

inline std::string utf8String(const std::filesystem::path& path)
{
#ifdef _WIN32
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
#else
    return path.string();
#endif
}

// With '/' separators on every platform.
inline std::string utf8GenericString(const std::filesystem::path& path)
{
#ifdef _WIN32
    const auto text = path.generic_u8string();
    return std::string(text.begin(), text.end());
#else
    return path.generic_string();
#endif
}

// The text of an exception, for a reader that expects UTF-8 (Python, JSON, logs).
// Microsoft's filesystem_error::what() spells its paths in the active code page, so
// the message is rebuilt from the error code and the paths. An error text that is not
// plain ASCII (a localized system message) is replaced by the category and number.
inline std::string utf8What(const std::exception& error)
{
#ifdef _WIN32
    if (const auto* failed = dynamic_cast<const std::filesystem::filesystem_error*>(&error)) {
        std::string text = failed->code().message();
        for (const unsigned char c : text)
            if (c >= 0x80) {
                text = std::string(failed->code().category().name()) + " error " + std::to_string(failed->code().value());
                break;
            }
        while (!text.empty() && (text.back() == '.' || text.back() == ' ' || text.back() == '\r' || text.back() == '\n')) text.pop_back();
        if (!failed->path1().empty()) text += ": \"" + utf8String(failed->path1()) + '"';
        if (!failed->path2().empty()) text += ", \"" + utf8String(failed->path2()) + '"';
        return text;
    }
#endif
    return error.what();
}

}  // namespace vcr
