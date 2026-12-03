// Routed experts live on flash (16 KiB-aligned pack); a fixed slot pool in RAM holds the ones in use.
// Port of les_engine8.py (decode + prefill paths, next-layer prefetch) on the same C++ core (les_native.cpp).
import Foundation
#if canImport(LesNative)
import LesNative
#endif
import MLX
import MLXLMCommon
import MLXNN

/// What the engine needs from a model's MoE block.
protocol MoEBlock: AnyObject {
    var lid: Int { get set }
    var engine: ExpertEngine? { get set }
    /// The model's own router: expert ids and weights, exactly as the stock implementation.
    func select(_ x: MLXArray) -> (inds: MLXArray, scores: MLXArray)
    /// Prediction only (prefetch of the next layer): biased choice scores.
    func choiceScores(_ x: MLXArray) -> MLXArray
    /// Shared expert(s) added after the routed experts, or nil.
    func sharedOut(_ x: MLXArray) -> MLXArray?
}

struct EngineSpec {
    let numExperts: Int, topK: Int, hidden: Int, moeInter: Int, groupSize: Int, bits: Int, firstMoELayer: Int
    var gelu = false            // expert activation: GELU-gated (Gemma 4) instead of SiLU-gated
}

final class ExpertEngine {
    static let projs = ["gate_proj", "up_proj", "down_proj"]
    static let comps = ["weight", "scales", "biases"]

    let h: UnsafeMutableRawPointer
    let P: Int, L: Int, E: Int, k: Int, nPred: Int
    let groupSize: Int, bits: Int, gelu: Bool
    var pool: [String: MLXArray] = [:]          // "proj|comp" -> [P, ...]
    private var keep: [Data] = []
    let slotBytes: Int
    private var next: [(MoEBlock, MLXArray)?] = []
    private var out = [Int32](repeating: 0, count: 1 << 16)
    private var fds: [Int32] = []
    /// On-device reference: stock mlx-lm block on the layer's complete expert tensors (no pool, no prediction).
    var reference = false
    private var srcs: [Int: [String: (fd: Int32, base: Int64, stride: Int64, len: Int64)]] = [:]
    private var shapes: [String: ([Int], DType)] = [:]

    init(spec a: EngineSpec, moe: [MoEBlock], postNorms: [MLXArray], packDir: URL, slots: Int, threads: Int = 4) throws {
        L = moe.count; E = a.numExperts; k = a.topK; P = slots
        // lookahead width = experts the model routes per token (as les_core: Ling 8, GigaChat 4)
        nPred = Int(ProcessInfo.processInfo.environment["LES_PF_N"] ?? "") ?? a.topK
        groupSize = a.groupSize; bits = a.bits; gelu = a.gelu
        let H = a.hidden, I = a.moeInter, per32 = 32 / a.bits, gsz = a.groupSize
        let shape: (String, String) -> [Int] = { p, c in
            let (o, i) = p == "down_proj" ? (H, I) : (I, H)
            return c == "weight" ? [o, i / per32] : [o, i / gsz]
        }
        let reserve = 16 + nPred
        h = les_create(Int32(P), Int32(L), Int32(E), Int32(max(0, (P - reserve) / L)), 9, Int32(threads))!
        les_set_policy(h, 0.9, 1)
        var sb = 0, ci: Int32 = 0
        for p in Self.projs {
            for c in Self.comps {
                shapes["\(p)|\(c)"] = (shape(p, c), c == "weight" ? .uint32 : .bfloat16)
                let arr = MLXArray.zeros([P] + shape(p, c), dtype: c == "weight" ? .uint32 : .bfloat16)
                eval(arr)
                let d = arr.asData(access: .noCopy)
                let base = d.data.withUnsafeBytes { UnsafeMutableRawPointer(mutating: $0.baseAddress!) }
                let per = d.data.count / P
                les_set_comp(h, ci, base, Int64(per))
                pool["\(p)|\(c)"] = arr; keep.append(d.data); sb += per; ci += 1
            }
        }
        slotBytes = sb
        // expert sources: pack index "layer|proj|comp" -> [file, base, stride, total, len]
        let idx = try JSONSerialization.jsonObject(with: Data(contentsOf: packDir.appendingPathComponent("index.json"))) as! [String: [Any]]
        var files: [String: Int32] = [:]
        let l0 = a.firstMoELayer
        for (key, e) in idx {
            let parts = key.split(separator: "|").map(String.init)
            let l = Int(parts[0])! - l0
            guard let pi = Self.projs.firstIndex(of: parts[1]), let cj = Self.comps.firstIndex(of: parts[2]) else { continue }
            let fn = e[0] as! String
            if files[fn] == nil {
                let fd = open(packDir.appendingPathComponent(fn).path, O_RDONLY); _ = fcntl(fd, F_NOCACHE, 1)
                files[fn] = fd; fds.append(fd)
            }
            let len = e.count > 4 ? (e[4] as! NSNumber).int64Value : (e[2] as! NSNumber).int64Value
            les_set_src2(h, Int32(l), Int32(pi * 3 + cj), files[fn]!, (e[1] as! NSNumber).int64Value,
                         (e[2] as! NSNumber).int64Value, len)
            srcs[l, default: [:]]["\(parts[1])|\(parts[2])"] = (files[fn]!, (e[1] as! NSNumber).int64Value, (e[2] as! NSNumber).int64Value, len)
        }
        // next-layer router + norm ratio for the prefetch guess (as in les_engine8)
        for (i, m) in moe.enumerated() {
            m.lid = i; m.engine = self
            if i + 1 < moe.count {
                let w0 = postNorms[i], w1 = postNorms[i + 1]
                let r = MLX.where(abs(w0) .> 1e-12, w1 / w0, MLXArray(0)).asType(w0.dtype)
                eval(r)
                next.append((moe[i + 1], r))
            } else { next.append(nil) }
        }
    }

    deinit { les_destroy(h); fds.forEach { close($0) } }

    // MARK: expert MLP on pool arrays (mlx-lm SwitchGLU / QuantizedSwitchLinear)

    private func lin(_ x: MLXArray, _ p: String, _ idx: MLXArray, sorted: Bool, _ w: [String: MLXArray]) -> MLXArray {
        gatherQuantizedMM(x, w["\(p)|weight"]!, scales: w["\(p)|scales"]!, biases: w["\(p)|biases"]!,
                          rhsIndices: idx, transpose: true, groupSize: groupSize, bits: bits, sortedIndices: sorted)
    }

    private func mlp(_ x: MLXArray, _ idx: MLXArray, sorted: Bool, _ w: [String: MLXArray]? = nil) -> MLXArray {
        let w = w ?? pool
        let up = lin(x, "up_proj", idx, sorted: sorted, w)
        let gate = lin(x, "gate_proj", idx, sorted: sorted, w)
        return lin(gelu ? geluApproximate(gate) * up : compiledSiluProduct(gate, up), "down_proj", idx, sorted: sorted, w)
    }

    /// SwitchGLU.__call__ with slot ids as expert indices.
    private func switchGLU(_ x: MLXArray, _ indices: MLXArray, _ w: [String: MLXArray]? = nil) -> MLXArray {
        var xx = expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices, inv = MLXArray()
        if doSort { (xx, idx, inv) = gatherSort(x: xx, indices: indices) }
        var y = mlp(xx, idx, sorted: doSort, w)
        if doSort { y = scatterUnsort(x: y, invOrder: inv, shape: indices.shape) }
        return y.squeezed(axis: -2)
    }

    /// les_engine8.sw_exact: the sorted (>= 64 rows) SwitchGLU path, bit-identical to mlx-lm on the original
    /// E-expert tensors. rhs kernel case (B >= 16 and B / E >= 4): one call per expert on a 1-expert view of the
    /// pool (>= 16 rows); otherwise plain gather_qmm. Results come back in original row order.
    private func switchExact(_ x: MLXArray, _ slots: [Int32], shape: [Int]) -> MLXArray {
        let H = x.dim(-1)
        let xf = x.reshaped(-1, H)
        let B = slots.count, k = shape.last!
        let tok = (0 ..< B).map { Int32($0 / k) }
        if B >= 16 && B / E >= 4 {
            var pieces: [MLXArray] = [], order: [Int] = []
            for sl in Set(slots).sorted() {
                let rows = (0 ..< B).filter { slots[$0] == sl }
                let n = rows.count, pad = max(16, n)
                let rr = rows + Array(repeating: rows[0], count: pad - n)
                let loc = Int(sl)
                var view: [String: MLXArray] = [:]
                for (key, v) in pool { view[key] = v[loc ..< loc + 1] }
                let xr = xf[MLXArray(rr.map { tok[$0] })].expandedDimensions(axis: 1)
                let y = mlp(xr, MLXArray.zeros([pad], dtype: .uint32), sorted: true, view)
                pieces.append(pad != n ? y[..<n] : y); order += rows
            }
            let y = pieces.count > 1 ? concatenated(pieces, axis: 0) : pieces[0]
            var inv = [Int32](repeating: 0, count: B)
            for (i, r) in order.enumerated() { inv[r] = Int32(i) }
            return y[MLXArray(inv)].reshaped(shape + [y.dim(-1)])
        }
        let xr = xf[MLXArray(tok)].expandedDimensions(axis: 1)
        let y = mlp(xr, MLXArray(slots.map { UInt32($0) }), sorted: false)
        return y.reshaped(shape + [y.dim(-1)])
    }

    // MARK: MoE layer

    /// All experts of one layer read from the pack: the checkpoint's original tensors.
    private func fullLayer(_ l: Int) -> [String: MLXArray] {
        var w: [String: MLXArray] = [:]
        for (key, s) in srcs[l]! {
            let (shp, dt) = shapes[key]!
            var buf = [UInt8](repeating: 0, count: Int(s.len) * E)
            buf.withUnsafeMutableBytes { p in
                for e in 0 ..< E {
                    var got = 0
                    while got < Int(s.len) {
                        let r = pread(s.fd, p.baseAddress! + e * Int(s.len) + got, Int(s.len) - got, s.base + Int64(e) * s.stride + Int64(got))
                        if r <= 0 { break }; got += r
                    }
                }
            }
            w[key] = MLXArray(Data(buf), [E] + shp, dtype: dt)
        }
        return w
    }

    private func referenceMoE(_ m: MoEBlock, _ x: MLXArray) -> MLXArray {
        let (inds, scores) = m.select(x)
        let w = fullLayer(m.lid)
        let y = switchGLU(x, inds.asType(.uint32), w)
        var o = (y * scores[.ellipsis, .newAxis]).sum(axis: -2).asType(y.dtype)
        if let s = m.sharedOut(x) { o = o + s }
        eval(o)
        return o
    }

    func moe(_ m: MoEBlock, _ x: MLXArray) -> MLXArray {
        if reference { return referenceMoE(m, x) }
        let lid = m.lid
        let (inds, scores) = m.select(x)
        let ntok = x.size / x.dim(-1)
        let decode = ntok <= 8
        var pp: MLXArray? = nil
        if let (g1, r) = next[lid] {
            let lg = g1.choiceScores(x * r)
            pp = argPartition(lg, kth: E - nPred, axis: -1)[.ellipsis, (E - nPred)...].asType(.int32)
        }
        let ii = inds.asType(.int32), sc = scores.asType(.float32)
        if let pp { eval(ii, sc, pp) } else { eval(ii, sc) }
        let iiH = ii.asArray(Int32.self), scH = sc.asArray(Float.self)
        let nk = iiH.count

        if decode {
            let pH = pp?.asArray(Int32.self) ?? []
            let rc = iiH.withUnsafeBufferPointer { ip in scH.withUnsafeBufferPointer { sp in
                pH.withUnsafeBufferPointer { pq in out.withUnsafeMutableBufferPointer { op in
                    les_layer(h, Int32(lid), ip.baseAddress, sp.baseAddress, Int32(nk), pq.baseAddress,
                              Int32(pH.count), pp == nil ? -1 : Int32(lid + 1), op.baseAddress)
                } } } }
            precondition(rc == 0, "slot pool exhausted")
            let slots = MLXArray(out[0 ..< nk].map { UInt32($0) }).reshaped(inds.shape)
            let y = switchGLU(x, slots)
            var o = (y * scores[.ellipsis, .newAxis]).sum(axis: -2).asType(y.dtype)
            if let s = m.sharedOut(x) { o = o + s }
            return o
        }

        // prefill: touched experts ranked by total router weight, loaded in groups that fit the pool
        var wsum = [Float](repeating: 0, count: E)
        for (i, e) in iiH.enumerated() { wsum[Int(e)] += scH[i] }
        let touched = (0 ..< E).filter { wsum[$0] != 0 }.sorted { wsum[$0] > wsum[$1] }.map { Int32($0) }
        let G = max(8, P - 32)
        let single = touched.count <= G
        var total: MLXArray? = nil
        var g0 = 0
        while g0 < touched.count {
            let grp = Array(touched[g0 ..< min(touched.count, g0 + G)])
            var gs = [Int32](repeating: 0, count: grp.count)
            let rc = grp.withUnsafeBufferPointer { gp in gs.withUnsafeMutableBufferPointer { sp in
                les_ensure_group(h, Int32(lid), gp.baseAddress, Int32(grp.count), sp.baseAddress) } }
            precondition(rc == 0, "slot pool exhausted during prefill")
            if g0 == 0, single, let pp {
                var cnt = [Int](repeating: 0, count: E)
                for v in pp.asArray(Int32.self) { cnt[Int(v)] += 1 }
                let order = (0 ..< E).filter { cnt[$0] > 0 }.sorted { cnt[$0] > cnt[$1] }.map { Int32($0) }
                order.withUnsafeBufferPointer { les_prefetch(h, Int32(lid + 1), $0.baseAddress, Int32(order.count)) }
            }
            var lut = [Int32](repeating: 0, count: E), mask = [Bool](repeating: false, count: E)
            for (i, e) in grp.enumerated() { lut[Int(e)] = gs[i]; mask[Int(e)] = true }
            let slotsH = iiH.map { lut[Int($0)] }
            let maskA = MLXArray(iiH.map { mask[Int($0)] ? Float(1) : Float(0) }).reshaped(inds.shape).asType(scores.dtype)
            let s = scores * maskA
            let y: MLXArray
            if nk >= 64 {
                y = switchExact(x, slotsH, shape: inds.shape)
            } else {
                y = switchGLU(x, MLXArray(slotsH.map { UInt32($0) }).reshaped(inds.shape))
            }
            let part = (y * s[.ellipsis, .newAxis]).sum(axis: -2).asType(x.dtype)
            total = total == nil ? part : total! + part
            eval(total!)
            grp.withUnsafeBufferPointer {
                if single { les_retain_group(h, Int32(lid), $0.baseAddress, Int32(grp.count)) }
                else { les_release_group(h, Int32(lid), $0.baseAddress, Int32(grp.count)) }
            }
            g0 += G
        }
        if let sh = m.sharedOut(x) { total = total! + sh }
        return total!
    }

    // MARK: stats

    func stats() -> [String: Int64] {
        var v = [Int64](repeating: 0, count: 9); les_stats(h, &v)
        var w = [Int64](repeating: 0, count: 2); les_stats2(h, &w)
        let k = ["hit", "prefetch_hit", "miss", "prefetch_wasted", "prefetch_issued", "prefetch_skip", "evict", "bytes", "wait_us"]
        var d = Dictionary(uniqueKeysWithValues: zip(k, v))
        d["read_bytes"] = w[0]; d["cancelled"] = w[1]
        return d
    }

    /// Per-(layer, expert) request counts since the last reset: a flat array of length L*E (index = layer*E + expert).
    func usage() -> [Int64] { var v = [Int64](repeating: 0, count: L * E); les_usage(h, &v); return v }
    func resetUsage() { les_reset_usage(h) }
    var layers: Int { L }
    var expertsPerLayer: Int { E }
}
