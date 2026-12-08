// SPDX-License-Identifier: MIT
//
// xdna_daemon — keep one NPU kernel loaded and serve inferences over a Unix
// socket, or generate a controllable NPU load with --benchmark-loop.
//
// Serve:
//   xdna_daemon --xclbin final.xclbin --insts insts.bin --in 4096,4 --out 4096
//               [--kernel MLIR_AIE] [--socket PATH] [--io-timeout-ms 10000]
//
// Load generator (watch it in btop / xdna_stat):
//   xdna_daemon --xclbin ... --insts ... --in ... --out ... --benchmark-loop
//               [--duty 50] [--period-ms 200] [--seconds 0]
//
// Wire protocol: see xdna_proto.hpp (one request/response at a time per connection).
//
// Hardware context creation (xclbin load + partition setup) costs tens of ms.
// Holding it in a daemon makes each request cost only BO sync + dispatch.

#include "xdna_cli.hpp"
#include "xdna_proto.hpp"
#include "xdna_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <thread>

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

std::atomic<bool> g_stop{false};

using clk = std::chrono::steady_clock;

struct Options {
	xdna::RunnerConfig rc;
	std::string socket_path;
	bool benchmark = false;
	int duty = 100;          // percent of each period spent dispatching
	int period_ms = 200;
	int seconds = 0;         // 0 = until Ctrl-C
	int timeout_ms = 1000;
	int io_timeout_ms = 10000; // per read/write on a client socket, once a request has started
};

[[noreturn]] void usage(const char* argv0, int code) {
	std::fprintf(code ? stderr : stdout,
	             "usage: %s --xclbin FILE --insts FILE --in BYTES[,BYTES...] --out BYTES\n"
	             "          [--kernel NAME] [--out-pos N] [--device N] [--timeout-ms N]\n"
	             "          [--socket PATH [--io-timeout-ms N] | --benchmark-loop [--duty 1-100] [--period-ms N] [--seconds N]]\n",
	             argv0);
	std::exit(code);
}

std::string default_socket() {
	if (geteuid() == 0) return "/run/xdna_infer.sock";
	if (const char* x = std::getenv("XDG_RUNTIME_DIR")) return std::string(x) + "/xdna_infer.sock";
	return "/tmp/xdna_infer-" + std::to_string(getuid()) + ".sock";
}

Options parse(int argc, char** argv) {
	using xdna::cli::number;
	Options o;
	for (int i = 1; i < argc; ++i) {
		std::string a = argv[i];
		auto next = [&]() -> std::string {
			if (i + 1 >= argc) usage(argv[0], 2);
			return argv[++i];
		};
		try {
			if (a == "--xclbin") o.rc.xclbin_path = next();
			else if (a == "--insts") o.rc.insts_path = next();
			else if (a == "--kernel") o.rc.kernel_name = next();
			else if (a == "--in") o.rc.input_bytes = xdna::cli::sizes(a, next());
			else if (a == "--out") o.rc.output_bytes = number<size_t>(a, next());
			else if (a == "--out-pos") o.rc.out_pos = number<int>(a, next());
			else if (a == "--device") o.rc.device_index = number<unsigned>(a, next());
			else if (a == "--socket") o.socket_path = next();
			else if (a == "--benchmark-loop") o.benchmark = true;
			else if (a == "--duty") o.duty = number<int>(a, next());
			else if (a == "--period-ms") o.period_ms = number<int>(a, next());
			else if (a == "--seconds") o.seconds = number<int>(a, next());
			else if (a == "--timeout-ms") o.timeout_ms = number<int>(a, next());
			else if (a == "--io-timeout-ms") o.io_timeout_ms = number<int>(a, next());
			else if (a == "-h" || a == "--help") usage(argv[0], 0);
			else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0], 2); }
		} catch (const std::invalid_argument& e) {
			std::fprintf(stderr, "%s\n", e.what());
			usage(argv[0], 2);
		}
	}
	if (o.rc.xclbin_path.empty() || o.rc.insts_path.empty() || o.rc.output_bytes == 0) usage(argv[0], 2);
	if (o.duty < 1 || o.duty > 100 || o.period_ms < 1 || o.timeout_ms < 1 || o.io_timeout_ms < 1) usage(argv[0], 2);
	if (o.socket_path.empty()) o.socket_path = default_socket();
	return o;
}

// ---------------------------------------------------------------------------
int benchmark(xdna::XdnaRunner& r, const Options& o) {
	// Fill inputs with a ramp so outputs are non-trivial.
	for (size_t i = 0; i < r.num_inputs(); ++i) {
		auto in = r.input(i);
		for (size_t b = 0; b < in.size(); ++b) in[b] = static_cast<uint8_t>(b);
	}
	std::printf("benchmark: kernel %s, duty %d%% of %d ms periods%s\n", r.config().kernel_name.c_str(), o.duty,
	            o.period_ms, o.seconds ? (", " + std::to_string(o.seconds) + " s").c_str() : ", Ctrl-C to stop");

	const auto period = std::chrono::milliseconds(o.period_ms);
	const auto busy = period * o.duty / 100;
	const auto t_end = o.seconds ? clk::now() + std::chrono::seconds(o.seconds) : clk::time_point::max();
	auto t_report = clk::now() + std::chrono::seconds(1);
	uint64_t runs = 0, total_runs = 0;
	std::vector<double> lat_us;

	while (!g_stop && clk::now() < t_end) {
		const auto p0 = clk::now();
		while (!g_stop && clk::now() - p0 < busy) {
			const auto t0 = clk::now();
			r.run(std::chrono::milliseconds(o.timeout_ms));
			lat_us.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
			++runs;
		}
		const auto rest = period - (clk::now() - p0);
		if (rest > clk::duration::zero()) std::this_thread::sleep_for(rest);

		if (clk::now() >= t_report) {
			std::sort(lat_us.begin(), lat_us.end());
			const double avg = lat_us.empty() ? 0 : std::accumulate(lat_us.begin(), lat_us.end(), 0.0) / lat_us.size();
			const double p99 = lat_us.empty() ? 0 : lat_us[std::min(lat_us.size() - 1, lat_us.size() * 99 / 100)];
			std::printf("  %6llu runs/s  avg %8.1f us  p99 %8.1f us\n", static_cast<unsigned long long>(runs), avg, p99);
			std::fflush(stdout);
			total_runs += runs;
			runs = 0;
			lat_us.clear();
			t_report += std::chrono::seconds(1);
		}
	}
	std::printf("benchmark: %llu runs total\n", static_cast<unsigned long long>(total_runs + runs));
	return 0;
}

// ---------------------------------------------------------------------------
int serve(xdna::XdnaRunner& r, const Options& o) {
	const int ls = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (ls < 0) { perror("socket"); return 1; }
	sockaddr_un addr{};
	addr.sun_family = AF_UNIX;
	if (o.socket_path.size() >= sizeof addr.sun_path) { std::fprintf(stderr, "socket path too long\n"); return 1; }
	std::strncpy(addr.sun_path, o.socket_path.c_str(), sizeof addr.sun_path - 1);
	::unlink(o.socket_path.c_str());
	if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0) { perror("bind"); return 1; }
	::chmod(o.socket_path.c_str(), 0660);
	if (::listen(ls, 8) < 0) { perror("listen"); return 1; }
	std::printf("xdna_daemon: kernel %s, %zu input(s), %zu-byte output, listening on %s\n",
	            r.config().kernel_name.c_str(), r.num_inputs(), r.config().output_bytes, o.socket_path.c_str());
	std::fflush(stdout);

	while (!g_stop) {
		pollfd p{ls, POLLIN, 0};
		const int pr = ::poll(&p, 1, 500);
		if (pr <= 0) continue;
		const int c = ::accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
		if (c < 0) continue;
		xdna::proto::set_io_timeout(c, std::chrono::milliseconds(o.io_timeout_ms));
		// The NPU context is a single serial resource; handle clients one at a time.
		// serve_client returns on client close, a stalled request (io timeout) or g_stop.
		xdna::proto::serve_client(c, r, std::chrono::milliseconds(o.timeout_ms), g_stop);
		::close(c);
	}
	::close(ls);
	::unlink(o.socket_path.c_str());
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	Options o = parse(argc, argv);
	struct sigaction sa{};
	sa.sa_handler = [](int) { g_stop = true; };
	sigaction(SIGINT, &sa, nullptr);
	sigaction(SIGTERM, &sa, nullptr);

	try {
		const auto t0 = clk::now();
		xdna::XdnaRunner runner(o.rc);
		std::printf("xdna_daemon: context ready in %.1f ms\n",
		            std::chrono::duration<double, std::milli>(clk::now() - t0).count());
		return o.benchmark ? benchmark(runner, o) : serve(runner, o);
	} catch (const std::exception& e) {
		std::fprintf(stderr, "xdna_daemon: %s\n", e.what());
		return 1;
	}
}
