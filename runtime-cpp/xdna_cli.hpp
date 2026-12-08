// SPDX-License-Identifier: MIT
//
// xdna_cli.hpp — strict command-line number parsing for the runtime-cpp tools.
// std::stoi accepted "12abc" as 12 and threw an uncaught exception on "abc",
// which aborted the program instead of printing usage.

#pragma once

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace xdna::cli {

//* Parse the whole of `v` as a T. Throws std::invalid_argument naming `opt` on
//* an empty value, junk, trailing characters, a sign on an unsigned type, or overflow.
template <class T>
T number(std::string_view opt, std::string_view v) {
	T x{};
	const char* b = v.data();
	const char* e = b + v.size();
	const auto [p, ec] = std::from_chars(b, e, x);
	if (v.empty() || ec != std::errc{} || p != e)
		throw std::invalid_argument("invalid value for " + std::string(opt) + ": '" + std::string(v) + "'");
	return x;
}

//* "8192,4" -> {8192, 4}
inline std::vector<size_t> sizes(std::string_view opt, std::string_view s) {
	std::vector<size_t> out;
	for (;;) {
		const size_t comma = s.find(',');
		out.push_back(number<size_t>(opt, s.substr(0, comma)));
		if (comma == std::string_view::npos) return out;
		s.remove_prefix(comma + 1);
	}
}

} // namespace xdna::cli
