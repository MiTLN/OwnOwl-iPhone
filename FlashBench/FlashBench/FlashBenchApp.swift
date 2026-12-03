// FlashBench: measures what the MoE engine depends on, on a real iPhone.
//  1) memory the app may use before iOS kills it (os_proc_available_memory)
//  2) flash read speed with expert-sized blocks: random, aligned, uncached (F_NOCACHE), 1..16 threads
//  3) GPU memory bandwidth (Metal blit copy) - bounds decode compute speed
// Results: on screen, stdout, and Documents/flashbench.json (copied back with devicectl).
import SwiftUI
import Metal
import os

@main
struct FlashBenchApp: App {
    @StateObject var b = Bench()
    var body: some Scene {
        WindowGroup {
            ScrollView {
                Text(b.log).font(.system(size: 12, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading).padding()
            }
            .onAppear { b.start() }
        }
    }
}

final class Bench: ObservableObject {
    @Published var log = "FlashBench\n"
    var res: [String: Any] = [:]
    var started = false

    func say(_ s: String) {
        print("[flashbench] " + s); fflush(stdout)
        DispatchQueue.main.async { self.log += s + "\n" }
    }

    func start() {
        if started { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true
        Thread.detachNewThread { self.run() }
    }

    func docs() -> URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    func save() {
        let url = docs().appendingPathComponent("flashbench.json")
        if let d = try? JSONSerialization.data(withJSONObject: res, options: [.prettyPrinted, .sortedKeys]) { try? d.write(to: url) }
    }

    func run() {
        var si = utsname(); uname(&si)
        let model = withUnsafeBytes(of: &si.machine) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) }
        res["device"] = model
        res["ios"] = UIDevice.current.systemVersion
        res["physical_memory_GB"] = Double(ProcessInfo.processInfo.physicalMemory) / 1e9
        let avail = os_proc_available_memory()
        res["app_available_memory_GiB"] = Double(avail) / 1073741824.0
        res["thermal_state_start"] = ProcessInfo.processInfo.thermalState.rawValue
        say("device \(model), iOS \(UIDevice.current.systemVersion), RAM \(String(format: "%.2f", Double(ProcessInfo.processInfo.physicalMemory) / 1e9)) GB")
        say("memory available to this app before iOS kills it: \(String(format: "%.2f", Double(avail) / 1073741824.0)) GiB")
        save()
        gpu()
        save()
        flash()
        res["thermal_state_end"] = ProcessInfo.processInfo.thermalState.rawValue
        res["done"] = true
        save()
        say("DONE - results in Documents/flashbench.json")
    }

    // GPU memory bandwidth: blit-copy 256 MiB buffers, bytes moved = read + write
    func gpu() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { say("no Metal"); return }
        let n = 256 << 20
        guard let a = dev.makeBuffer(length: n, options: .storageModePrivate),
              let b = dev.makeBuffer(length: n, options: .storageModePrivate) else { return }
        var best = 0.0
        for rep in 0..<6 {
            let cb = q.makeCommandBuffer()!
            let e = cb.makeBlitCommandEncoder()!
            for _ in 0..<8 { e.copy(from: a, sourceOffset: 0, to: b, destinationOffset: 0, size: n) }
            e.endEncoding()
            let t = CFAbsoluteTimeGetCurrent()
            cb.commit(); cb.waitUntilCompleted()
            let dt = cb.gpuEndTime > cb.gpuStartTime ? cb.gpuEndTime - cb.gpuStartTime : CFAbsoluteTimeGetCurrent() - t
            let gbs = Double(2 * 8 * n) / dt / 1e9
            if rep > 0 { best = max(best, gbs) }
        }
        res["gpu_copy_bandwidth_GBs"] = best
        say("GPU memory bandwidth (blit copy, read+write): \(String(format: "%.1f", best)) GB/s")
    }

    func flash() {
        let path = docs().appendingPathComponent("flash_test.bin").path
        let fileSize: Int64 = 3 << 30
        let chunk = 16 << 20
        // 1) write an incompressible test file (uncached)
        var exists = false
        var st = stat()
        if stat(path, &st) == 0 && st.st_size == fileSize { exists = true }
        if !exists {
            say("writing 3 GiB test file ...")
            let fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0o644)
            _ = fcntl(fd, F_NOCACHE, 1)
            var buf: UnsafeMutableRawPointer?
            posix_memalign(&buf, 16384, chunk)
            let p = buf!.bindMemory(to: UInt64.self, capacity: chunk / 8)
            var x: UInt64 = 0x9E3779B97F4A7C15
            let t = CFAbsoluteTimeGetCurrent()
            var off: Int64 = 0
            while off < fileSize {
                for i in 0..<(chunk / 8) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; p[i] = x }
                _ = pwrite(fd, buf, chunk, off)
                off += Int64(chunk)
            }
            fsync(fd); close(fd); free(buf)
            let dt = CFAbsoluteTimeGetCurrent() - t
            res["write_GBs_incl_rng"] = Double(fileSize) / dt / 1e9
            say(String(format: "written in %.1f s", dt))
        }
        // 2) random aligned uncached reads, like expert loads
        var rows: [[String: Any]] = []
        let blocks: [(String, Int)] = [("qwen30b_expert_2.53MiB", 2_654_208), ("1MiB", 1 << 20), ("gptoss_expert_13.2MB", 13_238_272 / 16384 * 16384)]
        for (name, bs) in blocks {
            for th in [1, 2, 4, 8, 16] {
                let r = readTest(path: path, fileSize: fileSize, block: bs, threads: th, seconds: 5)
                var row = r; row["block"] = name; row["block_bytes"] = bs; row["threads"] = th
                rows.append(row)
                say(String(format: "%@  %2d thr: %.2f GB/s  lat med %.1f ms p95 %.1f ms", name, th, r["GBs"] as! Double, r["lat_med_ms"] as! Double, r["lat_p95_ms"] as! Double))
                res["reads"] = rows; save()
            }
        }
        // 3) sequential uncached read for reference
        let seq = readTest(path: path, fileSize: fileSize, block: 16 << 20, threads: 4, seconds: 5, sequential: true)
        res["sequential_16MiB_4thr_GBs"] = seq["GBs"]
        say(String(format: "sequential 16 MiB x4: %.2f GB/s", seq["GBs"] as! Double))
    }

    func readTest(path: String, fileSize: Int64, block: Int, threads: Int, seconds: Double, sequential: Bool = false) -> [String: Any] {
        let lock = NSLock()
        var total: Int64 = 0
        var lats: [Double] = []
        var seqNext: Int64 = 0
        let nblocks = (fileSize - Int64(block)) / 16384
        let t0 = CFAbsoluteTimeGetCurrent()
        let g = DispatchGroup()
        for k in 0..<threads {
            g.enter()
            Thread.detachNewThread {
                let fd = open(path, O_RDONLY)
                _ = fcntl(fd, F_NOCACHE, 1)
                var buf: UnsafeMutableRawPointer?
                posix_memalign(&buf, 16384, block)
                var rng = SystemRandomNumberGenerator()
                var mine: Int64 = 0
                var ml: [Double] = []
                _ = k
                while CFAbsoluteTimeGetCurrent() - t0 < seconds {
                    var off: Int64
                    if sequential {
                        lock.lock(); off = seqNext; seqNext += Int64(block); if seqNext + Int64(block) > fileSize { seqNext = 0 }; lock.unlock()
                    } else {
                        off = Int64.random(in: 0..<nblocks, using: &rng) * 16384
                    }
                    let t = CFAbsoluteTimeGetCurrent()
                    var got = 0
                    while got < block {
                        let r = pread(fd, buf! + got, block - got, off + Int64(got))
                        if r <= 0 { break }
                        got += r
                    }
                    ml.append((CFAbsoluteTimeGetCurrent() - t) * 1000)
                    mine += Int64(got)
                }
                close(fd); free(buf)
                lock.lock(); total += mine; lats += ml; lock.unlock()
                g.leave()
            }
        }
        g.wait()
        let dt = CFAbsoluteTimeGetCurrent() - t0
        lats.sort()
        let med = lats.isEmpty ? 0 : lats[lats.count / 2]
        let p95 = lats.isEmpty ? 0 : lats[Int(Double(lats.count - 1) * 0.95)]
        return ["GBs": Double(total) / dt / 1e9, "lat_med_ms": med, "lat_p95_ms": p95, "reads": lats.count]
    }
}
