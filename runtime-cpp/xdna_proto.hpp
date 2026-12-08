// SPDX-License-Identifier: MIT
//
// xdna_proto.hpp — xdna_daemon's Unix-socket protocol, kept free of XRT so it
// can be tested with a fake runner (runtime-cpp/tests/proto_test.cpp).
//
//   request : u32 magic 'XDNQ' | u32 n_inputs | u64 size[n_inputs] | payloads...
//   response: u32 magic 'XDNR' | i32 status (0 ok, else -errno) | u64 out_size | payload
//   On error, out_size is the length of a UTF-8 error message instead.
//
// serve_client() works with any Runner that has
//   size_t num_inputs();
//   std::span<uint8_t> input(size_t i);                         // sized to the expected bytes
//   std::span<const uint8_t> run(std::chrono::milliseconds);    // may throw
// e.g. xdna::XdnaRunner.

#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace xdna::proto {

constexpr uint32_t kReqMagic = 0x514e4458; // "XDNQ"
constexpr uint32_t kRspMagic = 0x524e4458; // "XDNR"
constexpr uint32_t kMaxInputs = 16;

//* Bound how long a single read or write on fd may block. A client that stalls
//* mid-request then fails with EAGAIN instead of holding the (single) serving
//* thread forever.
inline bool set_io_timeout(int fd, std::chrono::milliseconds t) {
	timeval tv{};
	tv.tv_sec = static_cast<time_t>(t.count() / 1000);
	tv.tv_usec = static_cast<suseconds_t>((t.count() % 1000) * 1000);
	return ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) == 0 &&
	       ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv) == 0;
}

//* Read exactly n bytes. False on EOF, error, I/O timeout, or a signal once
//* `stop` is set (retrying EINTR unconditionally made SIGTERM a no-op while a
//* client was connected).
inline bool read_full(int fd, void* buf, size_t n, const std::atomic<bool>& stop) {
	auto* p = static_cast<uint8_t*>(buf);
	while (n) {
		const ssize_t r = ::read(fd, p, n);
		if (r == 0) return false;
		if (r < 0) {
			if (errno == EINTR && !stop) continue;
			return false;
		}
		p += r;
		n -= static_cast<size_t>(r);
	}
	return true;
}

inline bool write_full(int fd, const void* buf, size_t n, const std::atomic<bool>& stop) {
	auto* p = static_cast<const uint8_t*>(buf);
	while (n) {
		const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
		if (w < 0) {
			if (errno == EINTR && !stop) continue;
			return false;
		}
		p += w;
		n -= static_cast<size_t>(w);
	}
	return true;
}

//* Wait until fd is readable (a request is starting, or the peer closed).
//* Polls in short slices so `stop` is noticed even when the signal that set it
//* was delivered to another thread. False once `stop` is set or on error.
inline bool wait_readable(int fd, const std::atomic<bool>& stop, int slice_ms = 200) {
	while (!stop) {
		pollfd p{fd, POLLIN, 0};
		const int r = ::poll(&p, 1, slice_ms);
		if (r > 0) return true;
		if (r < 0 && errno != EINTR) return false;
	}
	return false;
}

inline bool respond(int fd, int32_t status, std::span<const uint8_t> payload, const std::atomic<bool>& stop) {
	uint8_t hdr[16];
	const uint64_t n = payload.size();
	std::memcpy(hdr, &kRspMagic, 4);
	std::memcpy(hdr + 4, &status, 4);
	std::memcpy(hdr + 8, &n, 8);
	return write_full(fd, hdr, sizeof hdr, stop) &&
	       (payload.empty() || write_full(fd, payload.data(), payload.size(), stop));
}

inline bool respond_error(int fd, int32_t status, const std::string& msg, const std::atomic<bool>& stop) {
	return respond(fd, status, {reinterpret_cast<const uint8_t*>(msg.data()), msg.size()}, stop);
}

//* Serve one connection until the client closes it or `stop` is set. Returns
//* false on a protocol error or a stalled/broken connection.
template <class Runner>
bool serve_client(int fd, Runner& r, std::chrono::milliseconds run_timeout, const std::atomic<bool>& stop) {
	for (;;) {
		if (!wait_readable(fd, stop)) return true; // shutting down
		uint32_t magic = 0, n_in = 0;
		if (!read_full(fd, &magic, 4, stop)) return true; // clean close
		if (magic != kReqMagic || !read_full(fd, &n_in, 4, stop) || n_in > kMaxInputs) {
			respond_error(fd, -EPROTO, "bad request header", stop);
			return false;
		}
		std::vector<uint64_t> sizes(n_in);
		if (n_in && !read_full(fd, sizes.data(), n_in * sizeof(uint64_t), stop)) return false;
		if (n_in != r.num_inputs()) {
			respond_error(fd, -EINVAL, "expected " + std::to_string(r.num_inputs()) + " inputs", stop);
			return false;
		}
		for (uint32_t i = 0; i < n_in; ++i) {
			auto dst = r.input(i);
			if (sizes[i] != dst.size()) {
				respond_error(fd, -EINVAL, "input " + std::to_string(i) + " must be " + std::to_string(dst.size()) + " bytes",
				              stop);
				return false;
			}
			// Read straight into the runner's input buffer (pinned BO): no intermediate copy.
			if (!read_full(fd, dst.data(), dst.size(), stop)) return false;
		}
		try {
			auto out = r.run(run_timeout);
			if (!respond(fd, 0, out, stop)) return false;
		} catch (const std::exception& e) {
			if (!respond_error(fd, -EIO, e.what(), stop)) return false;
		}
	}
}

} // namespace xdna::proto
