//! npu-face: face-embedding CNNs with conv/FC matmuls on the AMD XDNA NPU.
//!
//!   npu-face selftest --model arcface.onnx      NPU vs exact-f32 CPU on random inputs
//!   npu-face bench    --model arcface.onnx      latency per embedding
//!   npu-face serve    --model arcface.onnx [--listen 127.0.0.1:5800] [--stats 127.0.0.1:5801]
//!
//! `serve` also answers `GET /stats` (JSON) on the --stats address: NPU busy %
//! since the previous request, embeddings/s, mean latency, plus driver
//! telemetry (H-clock, NPU buffer memory, column occupancy). Frigate's System
//! page polls it.
//!
//! Wire protocol (little-endian), one request at a time per connection:
//!   request : u32 magic "XFQ1" | u32 n | u32 c | u32 h | u32 w | f32[n*c*h*w]
//!   response: u32 magic "XFR1" | i32 status | u32 n | u32 dim | f32[n*dim]
//!             (status != 0: dim = byte length of a UTF-8 error message instead)
//! c, h, w must be the model's input shape (3x112x112 for ArcFace); 1 <= n <= 64.

mod model;
mod npu;
#[allow(dead_code)]
mod telemetry;
#[cfg(test)]
mod testutil;

use anyhow::{bail, Context, Result};
use model::{Model, Tensor};
use npu::{CpuMatmul, Matmul, NpuMatmul};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const REQ_MAGIC: u32 = u32::from_le_bytes(*b"XFQ1");
const RSP_MAGIC: u32 = u32::from_le_bytes(*b"XFR1");

/// Face crop shape when the model doesn't declare one (ArcFace and SFace: 3x112x112).
const DEFAULT_CHW: [usize; 3] = [3, 112, 112];
/// Most faces in one request.
const MAX_BATCH: usize = 64;

// Status codes sent to clients (negative errno).
const EIO: i32 = -5;
const EBUSY: i32 = -16;
const EINVAL: i32 = -22;
const EPROTO: i32 = -71;

struct Opts {
    cmd: String,
    model: String,
    kernels: String,
    listen: String,
    stats: String,
    iters: usize,
}

fn parse() -> Result<Opts> {
    let exe_dir = std::env::current_exe()?.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let kdir = std::env::var("NPU_FACE_KERNELS").unwrap_or_else(|_| {
        for cand in [exe_dir.join("kernels"), exe_dir.join("../../kernels"), "kernels".into()] {
            if cand.is_dir() && std::fs::read_dir(&cand).map(|mut d| d.any(|e| e.map(|e| e.file_name().to_string_lossy().ends_with(".xclbin")).unwrap_or(false))).unwrap_or(false) {
                return cand.to_string_lossy().into_owned();
            }
        }
        "kernels".into()
    });
    let mut o = Opts {
        cmd: String::new(),
        model: String::new(),
        kernels: kdir,
        listen: "127.0.0.1:5800".into(),
        stats: "127.0.0.1:5801".into(),
        iters: 20,
    };
    let mut args = std::env::args().skip(1);
    o.cmd = args.next().unwrap_or_default();
    while let Some(a) = args.next() {
        let mut v = || args.next().context("missing value");
        match a.as_str() {
            "--model" => o.model = v()?,
            "--kernels" => o.kernels = v()?,
            "--listen" => o.listen = v()?,
            "--stats" => o.stats = v()?,
            "--iters" => o.iters = v()?.parse()?,
            _ => bail!("unknown option {a}"),
        }
    }
    if o.model.is_empty() || !["selftest", "bench", "serve"].contains(&o.cmd.as_str()) {
        bail!("usage: npu-face <selftest|bench|serve> --model FILE.onnx [--listen ADDR] [--kernels DIR]");
    }
    Ok(o)
}

/// The C, H, W the model takes: its declared input when fixed, else 3x112x112.
fn input_chw(m: &Model) -> [usize; 3] {
    match m.input_dims.as_slice() {
        [_, Some(c), Some(h), Some(w)] => [*c, *h, *w],
        _ => DEFAULT_CHW,
    }
}

fn random_input(seed: u64, [c, h, w]: [usize; 3]) -> Tensor {
    // xorshift; values like a normalised face image in [-1, 1]
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let data = (0..c * h * w)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 * 2.0 - 1.0
        })
        .collect();
    Tensor::new(vec![1, c, h, w], data)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

fn open_npu(o: &Opts) -> Result<NpuMatmul> {
    let npu = NpuMatmul::open_dir(&o.kernels).context("opening NPU matmul kernels")?;
    eprintln!("npu-face: kernels {}", npu.describe());
    Ok(npu)
}

/// Run one input with every NPU layer recomputed on the CPU (bf16 numerics).
/// Whole-network cosine alone can hide corrupted layers, so check each one.
fn validate_layers(m: &mut Model, mm: &mut dyn Matmul) -> Result<()> {
    m.validate = true;
    let r = m.run(mm, random_input(11, input_chw(m)));
    m.validate = false;
    r?;
    if let Some((cos, rel, name)) = m.worst_layer.take() {
        eprintln!("npu-face: per-layer check: worst cosine {cos:.6}, worst max_err/max_ref {rel:.2e} ({name})");
        check_layer(cos, rel, &name)?;
    }
    Ok(())
}

fn check_layer(cos: f64, rel: f32, name: &str) -> Result<()> {
    if cos < 0.9999 || rel > 1e-2 {
        bail!("NPU per-layer validation failed at {name}: cosine {cos:.6}, max_err/max_ref {rel:.2e}");
    }
    Ok(())
}

/// Full re-validation interval while serving (another process using the NPU
/// can corrupt results; see kernels-unsafe/README.md).
const REVALIDATE: Duration = Duration::from_secs(600);

fn selftest(o: &Opts) -> Result<()> {
    let mut npu = open_npu(o)?;
    let mut cpu = CpuMatmul { bf16_inputs: false };
    let mut m_npu = Model::load(&o.model)?;
    let chw = input_chw(&m_npu);
    validate_layers(&mut m_npu, &mut npu)?;
    let mut m_cpu = Model::load(&o.model)?;
    let mut worst = 1f32;
    for i in 0..o.iters as u64 {
        let x = random_input(i + 1, chw);
        let a = m_npu.run(&mut npu, x.clone())?;
        let b = m_cpu.run(&mut cpu, x)?;
        let c = cosine(&a.data, &b.data);
        worst = worst.min(c);
    }
    let dim = m_npu.run(&mut npu, random_input(99, chw))?.data.len();
    println!(
        "selftest: {} inputs, NPU vs f32 CPU embedding cosine min {:.5}, {} NPU ops/embedding, dim {}",
        o.iters, worst, m_npu.npu_ops, dim
    );
    // bf16-emulated CPU: isolates NPU faults from bf16 rounding of the model itself
    let mut emu = CpuMatmul { bf16_inputs: true };
    let mut m_emu = Model::load(&o.model)?;
    let (mut w_emu, mut w_ne) = (1f32, 1f32);
    for i in 0..o.iters as u64 {
        let x = random_input(i + 1, chw);
        let a = m_npu.run(&mut npu, x.clone())?;
        let e = m_emu.run(&mut emu, x.clone())?;
        let b = m_cpu.run(&mut cpu, x)?;
        w_emu = w_emu.min(cosine(&e.data, &b.data));
        w_ne = w_ne.min(cosine(&a.data, &e.data));
    }
    println!("selftest: bf16-emulated CPU vs f32 CPU cosine min {w_emu:.5}; NPU vs bf16-emulated CPU min {w_ne:.5}");
    if w_ne < 0.999 {
        bail!("selftest FAILED: NPU disagrees with the bf16 CPU emulation ({w_ne:.5})");
    }
    if worst < 0.99 {
        bail!("selftest FAILED: cosine {worst:.5} < 0.99");
    }
    println!("selftest: PASS");
    Ok(())
}

fn bench(o: &Opts) -> Result<()> {
    let mut npu = open_npu(o)?;
    let mut m = Model::load(&o.model)?;
    let chw = input_chw(&m);
    m.run(&mut npu, random_input(1, chw))?; // warm-up
    let (c0, s0) = npu.stats();
    (npu.t_wait, npu.t_fill, npu.t_acc) = (0.0, 0.0, 0.0);
    let mut ts = Vec::new();
    for i in 0..o.iters as u64 {
        let t = Instant::now();
        m.run(&mut npu, random_input(i, chw))?;
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let (c1, s1) = npu.stats();
    let it = o.iters as f64;
    eprintln!(
        "  tile loop per embedding: wait {:.1} ms, fill A {:.1} ms, accumulate {:.1} ms",
        npu.t_wait * 1e3 / it,
        npu.t_fill * 1e3 / it,
        npu.t_acc * 1e3 / it
    );
    if !m.profile.is_empty() {
        let mut v: Vec<_> = m.profile.iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
        let total: f64 = v.iter().map(|x| x.1).sum();
        for (op, t) in v {
            eprintln!("  {op:20} {:7.1} ms/embedding ({:.0}%)", t * 1e3 / (o.iters + 1) as f64, t / total * 100.0);
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let calls = (c1 - c0) as f64 / o.iters as f64;
    println!(
        "bench: p50 {:.1} ms  p90 {:.1} ms per embedding; {:.0} NPU tile calls/embedding, {:.1} ms NPU time/embedding",
        ts[ts.len() / 2],
        ts[ts.len() * 9 / 10],
        calls,
        (s1 - s0) * 1e3 / o.iters as f64
    );
    Ok(())
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn respond(w: &mut impl Write, status: i32, n: u32, dim: u32, payload: &[u8]) -> std::io::Result<()> {
    let mut hdr = Vec::with_capacity(16);
    hdr.extend_from_slice(&RSP_MAGIC.to_le_bytes());
    hdr.extend_from_slice(&status.to_le_bytes());
    hdr.extend_from_slice(&n.to_le_bytes());
    hdr.extend_from_slice(&dim.to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(payload)
}

fn respond_err(w: &mut impl Write, status: i32, msg: &str) -> std::io::Result<()> {
    respond(w, status, 0, msg.len() as u32, msg.as_bytes())
}

/// Validate a request header (n, c, h, w) before anything is allocated.
/// The shape must be exactly the model's input: the weights are packed for it,
/// and any other shape crashed the service or returned a wrong embedding.
/// Comparing (rather than multiplying) the dims also can't overflow.
fn check_request([n, c, h, w]: [u32; 4], chw: [usize; 3]) -> Result<usize, String> {
    let n = n as usize;
    if n == 0 || n > MAX_BATCH {
        return Err(format!("batch size {n} is outside 1..={MAX_BATCH}"));
    }
    if [c as usize, h as usize, w as usize] != chw {
        return Err(format!("input shape {c}x{h}x{w} doesn't match the model's {}x{}x{}", chw[0], chw[1], chw[2]));
    }
    Ok(n)
}

#[derive(Default)]
struct ServiceStats {
    /// cumulative seconds the NPU pipeline was running tiles
    busy: f64,
    embeddings: u64,
    latency_sum: f64,
    started: Option<Instant>,
}

/// Exit so systemd restarts the service, which re-validates every NPU layer.
fn fatal(msg: &str) -> ! {
    eprintln!("npu-face: {msg}");
    std::process::exit(1)
}

/// A poisoned lock means a thread panicked mid-request. Restart rather than
/// stay up refusing every request.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|_| fatal("a request thread panicked; exiting"))
}

/// Timeouts and limits for `serve` (tests shorten them).
#[derive(Clone, Copy)]
struct ServeLimits {
    /// How long a connected client may sit idle between requests before it's
    /// dropped (Frigate's NpuServiceRunner reconnects on its next request).
    idle: Duration,
    /// Once a request has started, every read and write must make progress
    /// within this, so a stalled client can't hold its thread forever.
    io: Duration,
    /// Concurrent connections; more are refused with EBUSY.
    max_clients: usize,
}

const SERVE_LIMITS: ServeLimits = ServeLimits { idle: Duration::from_secs(300), io: Duration::from_secs(10), max_clients: 16 };
const STATS_IO_TIMEOUT: Duration = Duration::from_secs(2);

enum Outcome {
    Embedded { dim: usize, out: Vec<u8> },
    /// this request failed; keep serving
    Failed(String),
    /// an NPU self-check failed: report it, then exit and re-validate on restart
    Fatal(String),
}

/// The model and its matmul backend. The NPU context is serial, so requests
/// take turns through a Mutex<Worker>.
struct Worker {
    model: Model,
    mm: Box<dyn Matmul>,
    last_validated: Instant,
    spot_idx: usize,
}

impl Worker {
    fn new(model: Model, mm: Box<dyn Matmul>) -> Self {
        Worker { model, mm, last_validated: Instant::now(), spot_idx: 0 }
    }

    /// Embed `n` inputs of shape `chw` laid out back to back in `data`.
    fn embed(&mut self, n: usize, chw: [usize; 3], data: &[f32], st: &Mutex<ServiceStats>) -> Outcome {
        let per: usize = chw.iter().product();
        let mut out = Vec::new();
        let mut dim = 0;
        for i in 0..n {
            if self.last_validated.elapsed() >= REVALIDATE {
                if let Err(e) = validate_layers(&mut self.model, self.mm.as_mut()) {
                    return Outcome::Fatal(format!("NPU self-check failed, restarting: {e}"));
                }
                self.last_validated = Instant::now();
            }
            // spot-check one rotating NPU layer per embedding
            if self.model.npu_convs > 0 {
                self.model.spot = Some(self.spot_idx % self.model.npu_convs);
                self.spot_idx += 1;
            }
            let x = Tensor::new(vec![1, chw[0], chw[1], chw[2]], data[i * per..(i + 1) * per].to_vec());
            let (t0, busy0) = (Instant::now(), self.mm.stats().1);
            let r = self.model.run(self.mm.as_mut(), x);
            self.model.spot = None;
            if let Some((cos, rel, name)) = self.model.worst_layer.take() {
                if let Err(e) = check_layer(cos, rel, &name) {
                    return Outcome::Fatal(format!("NPU spot-check failed, restarting: {e}"));
                }
            }
            {
                let mut s = lock(st);
                s.busy += self.mm.stats().1 - busy0;
                s.embeddings += 1;
                s.latency_sum += t0.elapsed().as_secs_f64();
            }
            match r {
                Ok(y) => {
                    dim = y.data.len();
                    out.extend(y.data.iter().flat_map(|v| v.to_le_bytes()));
                }
                Err(e) => return Outcome::Failed(e.to_string()),
            }
        }
        Outcome::Embedded { dim, out }
    }
}

/// Serve one connection until it closes, idles out, stalls, or sends a bad request.
fn handle_client(mut s: TcpStream, worker: &Mutex<Worker>, chw: [usize; 3], st: &Mutex<ServiceStats>, lim: ServeLimits) {
    s.set_nodelay(true).ok();
    s.set_write_timeout(Some(lim.io)).ok();
    loop {
        s.set_read_timeout(Some(lim.idle)).ok();
        let Ok(magic) = read_u32(&mut s) else { return };
        s.set_read_timeout(Some(lim.io)).ok();
        if magic != REQ_MAGIC {
            let _ = respond_err(&mut s, EPROTO, "bad magic");
            return;
        }
        let mut dims = [0u32; 4];
        for d in &mut dims {
            let Ok(v) = read_u32(&mut s) else { return };
            *d = v;
        }
        let n = match check_request(dims, chw) {
            Ok(n) => n,
            Err(msg) => {
                let _ = respond_err(&mut s, EINVAL, &msg);
                return;
            }
        };
        let mut buf = vec![0u8; n * chw.iter().product::<usize>() * 4];
        if s.read_exact(&mut buf).is_err() {
            return;
        }
        let data: Vec<f32> = buf.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        // The lock is held only while embedding, not while reading or writing.
        let outcome = lock(worker).embed(n, chw, &data, st);
        let sent = match outcome {
            Outcome::Embedded { dim, out } => respond(&mut s, 0, n as u32, dim as u32, &out),
            Outcome::Failed(msg) => respond_err(&mut s, EIO, &msg),
            Outcome::Fatal(msg) => {
                let _ = respond_err(&mut s, EIO, &msg);
                fatal(&msg)
            }
        };
        if sent.is_err() {
            return;
        }
    }
}

/// Accept connections forever, each on its own thread.
fn run_server(listener: TcpListener, worker: Arc<Mutex<Worker>>, chw: [usize; 3], st: Arc<Mutex<ServiceStats>>, lim: ServeLimits) {
    struct Slot(Arc<AtomicUsize>);
    impl Drop for Slot {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let active = Arc::new(AtomicUsize::new(0));
    for conn in listener.incoming() {
        let Ok(mut s) = conn else { continue };
        if active.fetch_add(1, Ordering::SeqCst) >= lim.max_clients {
            active.fetch_sub(1, Ordering::SeqCst);
            s.set_write_timeout(Some(lim.io)).ok();
            let _ = respond_err(&mut s, EBUSY, "too many clients");
            continue;
        }
        let slot = Slot(active.clone());
        let (worker, st) = (worker.clone(), st.clone());
        std::thread::spawn(move || {
            let _slot = slot;
            handle_client(s, &worker, chw, &st, lim);
        });
    }
}

/// Minimal HTTP/1.0 `GET /stats` responder on its own thread, so stats never
/// wait behind a face request (and vice versa).
fn spawn_stats_server(addr: String, st: Arc<Mutex<ServiceStats>>, model: String) -> Result<()> {
    let listener = TcpListener::bind(&addr).with_context(|| format!("binding stats {addr}"))?;
    std::thread::spawn(move || {
        let mut dev = telemetry::discover().into_iter().next().and_then(|i| telemetry::Device::open(i).ok());
        let mut last: Option<(Instant, f64, u64)> = None;
        for conn in listener.incoming() {
            let Ok(mut c) = conn else { continue };
            // One poller at a time: a silent connection must not block the rest.
            c.set_read_timeout(Some(STATS_IO_TIMEOUT)).ok();
            c.set_write_timeout(Some(STATS_IO_TIMEOUT)).ok();
            let mut buf = [0u8; 1024];
            let n = c.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if !req.starts_with("GET /stats") {
                let _ = c.write_all(b"HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                continue;
            }
            let now = Instant::now();
            let (busy, emb, lat_sum, uptime) = {
                let s = lock(&st);
                (s.busy, s.embeddings, s.latency_sum, s.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0))
            };
            let (busy_pct, eps) = match last {
                Some((t, b, e)) => {
                    let dt = now.duration_since(t).as_secs_f64().max(1e-3);
                    (((busy - b) / dt * 100.0).clamp(0.0, 100.0), (emb - e) as f64 / dt)
                }
                None => ((busy / uptime.max(1e-3) * 100.0).clamp(0.0, 100.0), emb as f64 / uptime.max(1e-3)),
            };
            last = Some((now, busy, emb));
            let t = dev.as_mut().map(|d| d.sample(false));
            let (clk, mem, cols, pm) = t
                .map(|t| (t.h_mhz, t.mem_used, t.util_pct, t.runtime_status))
                .unwrap_or((0, 0, 0.0, "unknown".into()));
            let body = format!(
                "{{\"npu\":{:.1},\"embeddings_per_s\":{:.3},\"embeddings\":{},\"mean_latency_ms\":{:.1},\"h_clock_mhz\":{},\"bo_mem_mib\":{:.1},\"column_occupancy\":{:.0},\"runtime_pm\":\"{}\",\"model\":\"{}\"}}",
                busy_pct,
                eps,
                emb,
                if emb > 0 { lat_sum / emb as f64 * 1e3 } else { 0.0 },
                clk,
                mem as f64 / 1048576.0,
                cols,
                pm,
                model.replace('"', "'")
            );
            let _ = c.write_all(
                format!("HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body).as_bytes(),
            );
        }
    });
    Ok(())
}

fn serve(o: &Opts) -> Result<()> {
    let mut npu = open_npu(o)?;
    let mut m = Model::load(&o.model)?;
    let chw = input_chw(&m);
    // Refuse to serve if the NPU disagrees with a CPU run using the same bf16
    // numerics (an exact-f32 comparison would also flag the model's own bf16 rounding).
    let mut cpu = CpuMatmul { bf16_inputs: true };
    let mut m_cpu = Model::load(&o.model)?;
    let x = random_input(7, chw);
    let c = cosine(&m.run(&mut npu, x.clone())?.data, &m_cpu.run(&mut cpu, x)?.data);
    drop(m_cpu);
    if c < 0.999 {
        bail!("startup check failed: NPU vs CPU cosine {c:.5}");
    }
    validate_layers(&mut m, &mut npu)?;
    let st = Arc::new(Mutex::new(ServiceStats { started: Some(Instant::now()), ..Default::default() }));
    spawn_stats_server(o.stats.clone(), st.clone(), o.model.clone())?;
    let listener = TcpListener::bind(&o.listen).with_context(|| format!("binding {}", o.listen))?;
    eprintln!(
        "npu-face: serving {} ({}x{}x{} input) on {} (stats on {}; startup check cosine {c:.5}, {} NPU ops/embedding)",
        o.model, chw[0], chw[1], chw[2], o.listen, o.stats, m.npu_ops
    );
    let worker = Arc::new(Mutex::new(Worker::new(m, Box::new(npu))));
    run_server(listener, worker, chw, st, SERVE_LIMITS);
    Ok(())
}

fn main() -> Result<()> {
    let o = parse()?;
    match o.cmd.as_str() {
        "selftest" => selftest(&o),
        "bench" => bench(&o),
        _ => serve(&o),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tiny_model;

    const CHW: [usize; 3] = [2, 4, 4];

    #[test]
    fn check_request_accepts_only_the_model_shape() {
        assert_eq!(check_request([1, 3, 112, 112], DEFAULT_CHW), Ok(1));
        assert_eq!(check_request([64, 3, 112, 112], DEFAULT_CHW), Ok(64));
        for bad in [[0, 3, 112, 112], [65, 3, 112, 112], [1, 1, 112, 112], [1, 3, 128, 128], [1, 3, 112, 111]] {
            assert!(check_request(bad, DEFAULT_CHW).is_err(), "{bad:?}");
        }
        // c*h*w wraps to 0 in a release build; the old `c*h*w > 3*512*512` check passed it
        let wraps = [1, 1 << 22, 1 << 21, 1 << 21];
        assert_eq!((wraps[1] as usize).wrapping_mul(wraps[2] as usize).wrapping_mul(wraps[3] as usize), 0);
        assert!(check_request(wraps, DEFAULT_CHW).is_err());
    }

    #[test]
    fn input_shape_comes_from_the_model() {
        assert_eq!(input_chw(&Model::from_bytes(&tiny_model(true)).unwrap()), CHW);
        // undeclared shape: Frigate's ArcFace default
        assert_eq!(input_chw(&Model::from_bytes(&tiny_model(false)).unwrap()), DEFAULT_CHW);
    }

    // ---- end-to-end over TCP, with the CPU backend standing in for the NPU ----

    fn start(lim: ServeLimits) -> std::net::SocketAddr {
        let model = Model::from_bytes(&tiny_model(true)).unwrap();
        let worker = Arc::new(Mutex::new(Worker::new(model, Box::new(CpuMatmul { bf16_inputs: false }))));
        let st = Arc::new(Mutex::new(ServiceStats { started: Some(Instant::now()), ..Default::default() }));
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || run_server(l, worker, CHW, st, lim));
        addr
    }

    const FAST: ServeLimits = ServeLimits { idle: Duration::from_secs(5), io: Duration::from_millis(300), max_clients: 4 };

    fn connect(addr: std::net::SocketAddr) -> TcpStream {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s
    }

    fn send(s: &mut TcpStream, magic: u32, dims: [u32; 4], data: &[f32]) {
        let mut b = magic.to_le_bytes().to_vec();
        for d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        for v in data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        s.write_all(&b).unwrap();
    }

    /// (status, n, dim, payload)
    fn recv(s: &mut TcpStream) -> (i32, u32, u32, Vec<u8>) {
        let mut h = [0u8; 16];
        s.read_exact(&mut h).unwrap();
        assert_eq!(u32::from_le_bytes(h[0..4].try_into().unwrap()), RSP_MAGIC);
        let status = i32::from_le_bytes(h[4..8].try_into().unwrap());
        let (n, dim) = (u32::from_le_bytes(h[8..12].try_into().unwrap()), u32::from_le_bytes(h[12..16].try_into().unwrap()));
        let len = if status == 0 { n * dim * 4 } else { dim } as usize;
        let mut p = vec![0u8; len];
        s.read_exact(&mut p).unwrap();
        (status, n, dim, p)
    }

    fn face(seed: u64) -> Vec<f32> {
        random_input(seed, CHW).data
    }

    fn assert_serves(addr: std::net::SocketAddr) {
        let mut c = connect(addr);
        send(&mut c, REQ_MAGIC, [1, 2, 4, 4], &face(1));
        assert_eq!(recv(&mut c).0, 0);
    }

    #[test]
    fn round_trip_matches_a_direct_run() {
        let addr = start(FAST);
        let mut m = Model::from_bytes(&tiny_model(true)).unwrap();
        let mut cpu = CpuMatmul { bf16_inputs: false };
        let (a, b) = (face(1), face(2));
        let want: Vec<f32> = [&a, &b]
            .iter()
            .flat_map(|x| m.run(&mut cpu, Tensor::new(vec![1, 2, 4, 4], x.to_vec())).unwrap().data)
            .collect();
        let mut c = connect(addr);
        for _ in 0..2 {
            // same connection, twice
            send(&mut c, REQ_MAGIC, [2, 2, 4, 4], &[a.clone(), b.clone()].concat());
            let (status, n, dim, p) = recv(&mut c);
            assert_eq!((status, n, dim), (0, 2, 3));
            let got: Vec<f32> = p.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn bad_requests_get_an_error_and_the_service_survives() {
        let addr = start(FAST);
        let cases: [([u32; 4], &str); 5] = [
            ([1, 1, 4, 4], "doesn't match"),             // wrong channels: used to panic
            ([1, 2, 5, 5], "doesn't match"),             // wrong size: used to return a wrong embedding
            ([1, 1 << 22, 1 << 21, 1 << 21], "doesn't match"), // c*h*w overflow
            ([0, 2, 4, 4], "batch size"),
            ([65, 2, 4, 4], "batch size"),
        ];
        for (dims, msg) in cases {
            let mut c = connect(addr);
            send(&mut c, REQ_MAGIC, dims, &[]);
            let (status, _, _, p) = recv(&mut c);
            assert_eq!(status, EINVAL, "{dims:?}");
            assert!(String::from_utf8_lossy(&p).contains(msg), "{dims:?}: {}", String::from_utf8_lossy(&p));
        }
        // only the magic: unread bytes at close would turn the server's FIN into a RST
        let mut c = connect(addr);
        c.write_all(b"HTTP").unwrap();
        assert_eq!(recv(&mut c).0, EPROTO);
        assert_serves(addr);
    }

    #[test]
    fn a_stalled_client_does_not_block_others() {
        let addr = start(FAST);
        let mut stalled = connect(addr);
        // header cut short, then silence
        stalled.write_all(&REQ_MAGIC.to_le_bytes()).unwrap();
        stalled.write_all(&1u32.to_le_bytes()).unwrap();
        let _idle = connect(addr); // connected, never sends
        let t = Instant::now();
        assert_serves(addr);
        assert!(t.elapsed() < Duration::from_secs(1), "served after {:?}", t.elapsed());
        // the stalled request is dropped after the io timeout
        let mut b = [0u8; 1];
        assert!(matches!(stalled.read(&mut b), Ok(0) | Err(_)));
        assert!(t.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn connections_beyond_the_limit_are_refused() {
        let addr = start(FAST);
        let held: Vec<_> = (0..FAST.max_clients).map(|_| connect(addr)).collect();
        std::thread::sleep(Duration::from_millis(100));
        let mut extra = connect(addr);
        let (status, _, _, p) = recv(&mut extra);
        assert_eq!((status, String::from_utf8_lossy(&p).as_ref()), (EBUSY, "too many clients"));
        drop(held);
        std::thread::sleep(Duration::from_millis(100));
        assert_serves(addr);
    }

    #[test]
    fn model_rejects_a_shape_it_was_not_packed_for() {
        let mut m = Model::from_bytes(&tiny_model(true)).unwrap();
        let mut cpu = CpuMatmul { bf16_inputs: false };
        m.run(&mut cpu, Tensor::new(vec![1, 2, 4, 4], face(1))).unwrap();
        let other = random_input(3, [1, 4, 4]);
        let e = m.run(&mut cpu, other).unwrap_err().to_string();
        assert!(e.contains("packed for"), "{e}");
    }
}
