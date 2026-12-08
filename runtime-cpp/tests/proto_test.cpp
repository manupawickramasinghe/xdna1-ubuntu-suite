// SPDX-License-Identifier: MIT
//
// Tests for xdna_proto.hpp (xdna_daemon's socket protocol) and xdna_cli.hpp.
// A fake runner over a socketpair stands in for the NPU: no XRT needed.
//
//   ctest --test-dir build --output-on-failure

#include "xdna_cli.hpp"
#include "xdna_proto.hpp"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

#include <pthread.h>

namespace {

using namespace std::chrono_literals;
namespace proto = xdna::proto;

int g_failures = 0;
#define CHECK(cond)                                                                       \
	do {                                                                                  \
		if (!(cond)) {                                                                    \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
			++g_failures;                                                                 \
		}                                                                                 \
	} while (0)

//* Output = every input reversed, concatenated. Throws while `fail` is set.
struct FakeRunner {
	std::vector<std::vector<uint8_t>> in;
	std::vector<uint8_t> out;
	std::atomic<bool> fail{false};
	explicit FakeRunner(std::vector<size_t> sizes) {
		for (size_t s : sizes) in.emplace_back(s);
	}
	size_t num_inputs() const { return in.size(); }
	std::span<uint8_t> input(size_t i) { return in.at(i); }
	std::span<const uint8_t> run(std::chrono::milliseconds) {
		if (fail) throw std::runtime_error("NPU run timed out after 1 ms");
		out.clear();
		for (const auto& b : in) out.insert(out.end(), b.rbegin(), b.rend());
		return out;
	}
};

struct SocketPair {
	int client = -1, server = -1;
	SocketPair() {
		int fds[2];
		if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds) != 0) throw std::runtime_error("socketpair");
		client = fds[0];
		server = fds[1];
	}
	~SocketPair() {
		if (client >= 0) ::close(client);
		if (server >= 0) ::close(server);
	}
	void close_client() {
		::close(client);
		client = -1;
	}
};

const std::atomic<bool> kNoStop{false};

template <class T>
void put(std::vector<uint8_t>& b, T v) {
	const auto* p = reinterpret_cast<const uint8_t*>(&v);
	b.insert(b.end(), p, p + sizeof v);
}

std::vector<uint8_t> request(const std::vector<std::vector<uint8_t>>& ins, uint32_t magic = proto::kReqMagic) {
	std::vector<uint8_t> b;
	put(b, magic);
	put(b, static_cast<uint32_t>(ins.size()));
	for (const auto& i : ins) put(b, static_cast<uint64_t>(i.size()));
	for (const auto& i : ins) b.insert(b.end(), i.begin(), i.end());
	return b;
}

struct Response {
	bool ok = false;
	uint32_t magic = 0;
	int32_t status = 0;
	std::vector<uint8_t> payload;
	std::string text() const { return {payload.begin(), payload.end()}; }
};

Response read_response(int fd) {
	Response r;
	uint8_t hdr[16];
	if (!proto::read_full(fd, hdr, sizeof hdr, kNoStop)) return r;
	uint64_t n = 0;
	std::memcpy(&r.magic, hdr, 4);
	std::memcpy(&r.status, hdr + 4, 4);
	std::memcpy(&n, hdr + 8, 8);
	r.payload.resize(n);
	r.ok = proto::read_full(fd, r.payload.data(), n, kNoStop);
	return r;
}

bool send_bytes(int fd, const std::vector<uint8_t>& b) { return proto::write_full(fd, b.data(), b.size(), kNoStop); }

//* serve_client on the server end, on its own thread.
struct Server {
	std::promise<bool> done;
	std::future<bool> result = done.get_future();
	std::thread t;
	Server(int fd, FakeRunner& r, const std::atomic<bool>& stop) {
		t = std::thread([this, fd, &r, &stop] { done.set_value(proto::serve_client(fd, r, 100ms, stop)); });
	}
	//* True if serve_client returned within `within`.
	bool finished(std::chrono::milliseconds within) { return result.wait_for(within) == std::future_status::ready; }
	~Server() {
		if (t.joinable()) t.join();
	}
};

void test_round_trip_and_persistent_connection() {
	FakeRunner r({4, 2});
	SocketPair sp;
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	for (uint8_t k = 0; k < 3; ++k) {
		CHECK(send_bytes(sp.client, request({{1, 2, 3, k}, {8, 9}})));
		auto rsp = read_response(sp.client);
		CHECK(rsp.ok && rsp.magic == proto::kRspMagic && rsp.status == 0);
		CHECK((rsp.payload == std::vector<uint8_t>{k, 3, 2, 1, 9, 8}));
	}
	sp.close_client();
	CHECK(s.finished(2s) && s.result.get()); // clean close
}

void test_wrong_input_count() {
	FakeRunner r({4, 2});
	SocketPair sp;
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	CHECK(send_bytes(sp.client, request({{1, 2, 3, 4}})));
	auto rsp = read_response(sp.client);
	CHECK(rsp.ok && rsp.status == -EINVAL && rsp.text() == "expected 2 inputs");
	CHECK(s.finished(2s) && !s.result.get());
}

void test_wrong_input_size() {
	FakeRunner r({4});
	SocketPair sp;
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	CHECK(send_bytes(sp.client, request({{1, 2, 3, 4, 5}})));
	auto rsp = read_response(sp.client);
	CHECK(rsp.ok && rsp.status == -EINVAL && rsp.text() == "input 0 must be 4 bytes");
	CHECK(s.finished(2s) && !s.result.get());
}

void test_bad_magic_and_too_many_inputs() {
	for (bool too_many : {false, true}) {
		FakeRunner r({1});
		SocketPair sp;
		std::atomic<bool> stop{false};
		Server s(sp.server, r, stop);
		std::vector<uint8_t> req;
		if (too_many) {
			put(req, proto::kReqMagic);
			put(req, proto::kMaxInputs + 1);
		} else {
			req = request({{7}}, 0xdeadbeef);
		}
		CHECK(send_bytes(sp.client, req));
		auto rsp = read_response(sp.client);
		CHECK(rsp.ok && rsp.status == -EPROTO);
		CHECK(s.finished(2s) && !s.result.get());
	}
}

void test_run_error_keeps_connection() {
	FakeRunner r({2});
	r.fail = true;
	SocketPair sp;
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	CHECK(send_bytes(sp.client, request({{1, 2}})));
	auto rsp = read_response(sp.client);
	CHECK(rsp.ok && rsp.status == -EIO && rsp.text().find("timed out") != std::string::npos);
	r.fail = false; // serve_client is now blocked waiting for the next request
	CHECK(send_bytes(sp.client, request({{1, 2}})));
	rsp = read_response(sp.client);
	CHECK(rsp.ok && rsp.status == 0 && (rsp.payload == std::vector<uint8_t>{2, 1}));
	sp.close_client();
	CHECK(s.finished(2s));
}

std::atomic<bool> g_sig_stop{false};

//* The bug: SIGTERM/SIGINT (no SA_RESTART) interrupted read() with EINTR, and
//* read_full retried forever, so the daemon ignored the signal while a client
//* was connected but idle.
void test_signal_stops_idle_client() {
	struct sigaction sa{};
	sa.sa_handler = [](int) { g_sig_stop = true; };
	sigaction(SIGUSR1, &sa, nullptr);

	FakeRunner r({4});
	SocketPair sp;
	Server s(sp.server, r, g_sig_stop);
	std::this_thread::sleep_for(100ms); // let it block waiting for a request
	pthread_kill(s.t.native_handle(), SIGUSR1);
	const bool stopped = s.finished(2s);
	CHECK(stopped);
	if (!stopped) ::shutdown(sp.server, SHUT_RDWR); // unblock it so the test can finish
}

void test_stop_flag_without_signal() {
	FakeRunner r({4});
	SocketPair sp;
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	std::this_thread::sleep_for(100ms);
	stop = true; // e.g. the signal went to another thread
	const bool stopped = s.finished(2s);
	CHECK(stopped);
	if (!stopped) ::shutdown(sp.server, SHUT_RDWR);
}

//* A client that starts a request and stalls must not hold the server forever.
void test_stalled_request_times_out() {
	FakeRunner r({4});
	SocketPair sp;
	CHECK(proto::set_io_timeout(sp.server, 200ms));
	std::atomic<bool> stop{false};
	Server s(sp.server, r, stop);
	std::vector<uint8_t> partial;
	put(partial, proto::kReqMagic); // header cut short
	CHECK(send_bytes(sp.client, partial));
	const bool gave_up = s.finished(2s);
	CHECK(gave_up && !s.result.get());
	if (!gave_up) ::shutdown(sp.server, SHUT_RDWR);
}

template <class F>
bool throws(F&& f) {
	try {
		f();
	} catch (const std::invalid_argument&) {
		return true;
	}
	return false;
}

void test_cli_numbers() {
	using xdna::cli::number;
	CHECK(number<int>("--duty", "50") == 50);
	CHECK(number<int>("--out-pos", "-1") == -1);
	CHECK(number<double>("--minutes", "0.5") == 0.5);
	CHECK(number<size_t>("--out", "8192") == 8192);
	CHECK(throws([] { number<int>("--duty", "abc"); }));
	CHECK(throws([] { number<int>("--duty", "12abc"); }));
	CHECK(throws([] { number<int>("--duty", ""); }));
	CHECK(throws([] { number<size_t>("--out", "-5"); }));
	CHECK(throws([] { number<int>("--seconds", "99999999999"); }));
	CHECK((xdna::cli::sizes("--in", "8192,4") == std::vector<size_t>{8192, 4}));
	CHECK((xdna::cli::sizes("--in", "16") == std::vector<size_t>{16}));
	CHECK(throws([] { xdna::cli::sizes("--in", "8192,"); }));
	CHECK(throws([] { xdna::cli::sizes("--in", "4k,4"); }));
	try {
		number<int>("--duty", "abc");
	} catch (const std::invalid_argument& e) {
		CHECK(std::string(e.what()) == "invalid value for --duty: 'abc'");
	}
}

} // namespace

int main() {
	test_round_trip_and_persistent_connection();
	test_wrong_input_count();
	test_wrong_input_size();
	test_bad_magic_and_too_many_inputs();
	test_run_error_keeps_connection();
	test_signal_stops_idle_client();
	test_stop_flag_without_signal();
	test_stalled_request_times_out();
	test_cli_numbers();
	if (g_failures) {
		std::fprintf(stderr, "%d check(s) failed\n", g_failures);
		return 1;
	}
	std::puts("proto_test: all checks passed");
	return 0;
}
