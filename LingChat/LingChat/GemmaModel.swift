// Gemma 4 26B A4B (gemma4 / gemma4_text) for the on-device engine. Port of mlx-lm models/gemma4_text.py:
// sliding (window 1024) + full attention layers, K = V on full layers, q/k/v norms, a dense MLP next to
// 128 routed experts (top-8, GELU-gated). Routed experts run through ExpertEngine; the tied embedding
// stays in RAM because it is also the output projection.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct GemmaConfig: Codable, Sendable {
    var hiddenSize: Int, intermediateSize: Int, moeIntermediateSize: Int
    var numHiddenLayers: Int, numAttentionHeads: Int, numKeyValueHeads: Int, numGlobalKeyValueHeads: Int?
    var headDim: Int, globalHeadDim: Int, numExperts: Int, topKExperts: Int
    var vocabSize: Int, rmsNormEps: Float, slidingWindow: Int, finalLogitSoftcapping: Float?
    var attentionKEqV: Bool, layerTypes: [String]
    var ropeParameters: [String: [String: StringOrNumber]]

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size", moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", numGlobalKeyValueHeads = "num_global_key_value_heads"
        case headDim = "head_dim", globalHeadDim = "global_head_dim", numExperts = "num_experts", topKExperts = "top_k_experts"
        case vocabSize = "vocab_size", rmsNormEps = "rms_norm_eps", slidingWindow = "sliding_window"
        case finalLogitSoftcapping = "final_logit_softcapping", attentionKEqV = "attention_k_eq_v"
        case layerTypes = "layer_types", ropeParameters = "rope_parameters"
    }
}

/// config.json of the multimodal checkpoint: the text model sits under text_config.
struct GemmaFile: Codable { var textConfig: GemmaConfig; var quantization: LingConfig.Quant
    enum CodingKeys: String, CodingKey { case textConfig = "text_config", quantization } }

class GemmaAttention: Module {
    let sliding: Bool, heads: Int, kvHeads: Int, headDim: Int, kEqV: Bool
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let eps: Float
    let rope: RoPELayer

    init(_ c: GemmaConfig, layer: Int) {
        sliding = c.layerTypes[layer] == "sliding_attention"
        headDim = sliding ? c.headDim : c.globalHeadDim
        heads = c.numAttentionHeads
        kEqV = c.attentionKEqV && !sliding
        kvHeads = kEqV ? (c.numGlobalKeyValueHeads ?? c.numKeyValueHeads) : c.numKeyValueHeads
        eps = c.rmsNormEps
        _qProj.wrappedValue = Linear(c.hiddenSize, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false)
        if !kEqV { _vProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false) }
        _oProj.wrappedValue = Linear(heads * headDim, c.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        let rp = c.ropeParameters[sliding ? "sliding_attention" : "full_attention"] ?? [:]
        let base: Float = { if case .float(let f) = rp["rope_theta"] { return f }; if case .int(let i) = rp["rope_theta"] { return Float(i) }; return 10000 }()
        rope = initializeRope(dims: headDim, base: base, traditional: false, scalingConfig: rp, maxPositionEmbeddings: nil)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: KVCache) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(B, L, heads, headDim)).transposed(0, 2, 1, 3)
        let kRaw = kProj(x).reshaped(B, L, kvHeads, headDim)
        let vRaw = vProj.map { $0(x).reshaped(B, L, kvHeads, headDim) } ?? kRaw
        let off = cache.offset
        var k = kNorm(kRaw).transposed(0, 2, 1, 3)
        k = rope(k, offset: off)
        let v = MLXFast.rmsNorm(vRaw, weight: MLXArray.mlxNone, eps: eps).transposed(0, 2, 1, 3)
        q = rope(q, offset: off)
        let (kk, vv) = cache.update(keys: k, values: v)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: kk, values: vv, scale: 1.0,
                                                  mask: mask.map { .array($0) } ?? .none)
        return oProj(o.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

class GemmaMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ d: Int, _ h: Int) {
        _gate.wrappedValue = Linear(d, h, bias: false); _up.wrappedValue = Linear(d, h, bias: false)
        _down.wrappedValue = Linear(h, d, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(geluApproximate(gate(x)) * up(x)) }
}

/// gemma4_text.Router: rms_norm(x, scale / sqrt(hidden)) -> proj -> top-k -> softmax -> * per_expert_scale.
class GemmaRouter: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    var scale: MLXArray
    @ModuleInfo(key: "per_expert_scale") var perExpertScale: MLXArray
    let topK: Int, eps: Float, root: Float
    init(_ c: GemmaConfig) {
        _proj.wrappedValue = Linear(c.hiddenSize, c.numExperts, bias: false)
        scale = MLXArray.ones([c.hiddenSize]); _perExpertScale.wrappedValue = MLXArray.ones([c.numExperts])
        topK = c.topKExperts; eps = c.rmsNormEps; root = pow(Float(c.hiddenSize), -0.5)
    }
    func scores(_ x: MLXArray) -> MLXArray { proj(MLXFast.rmsNorm(x, weight: scale * root, eps: eps)) }
    func select(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let s = scores(x)
        let inds = stopGradient(argPartition(s, kth: -topK, axis: -1)[.ellipsis, (-topK)...])
        var w = softmax(takeAlong(s, inds, axis: -1), axis: -1)
        w = w * perExpertScale[inds]
        return (inds, w)
    }
}

/// The routed half of the layer as the engine sees it: the router reads the un-normed hidden state
/// (set by the layer just before the call), the experts read pre_feedforward_layernorm_2 of it.
final class GemmaMoE: MoEBlock {     // not a Module: owns no weights, reads the layer's own
    var lid = 0
    weak var engine: ExpertEngine?
    var routerIn: MLXArray?
    unowned let block: GemmaBlock
    init(_ b: GemmaBlock) { block = b }
    func select(_ x: MLXArray) -> (inds: MLXArray, scores: MLXArray) { block.router.select(routerIn ?? x) }
    /// Next-layer guess: x is this layer's pre_feedforward_layernorm_2 output rescaled to the next layer's
    /// weight by the engine; dividing by that weight gives the normed hidden state the router expects.
    func choiceScores(_ x: MLXArray) -> MLXArray {
        let w = block.preFF2.weight
        return block.router.scores(MLX.where(abs(w) .> 1e-12, x / w, MLXArray(0).asType(x.dtype))).asType(.float32)
    }
    func sharedOut(_ x: MLXArray) -> MLXArray? { nil }
}

class GemmaBlock: Module {
    @ModuleInfo(key: "self_attn") var attn: GemmaAttention
    @ModuleInfo(key: "mlp") var mlp: GemmaMLP
    @ModuleInfo(key: "router") var router: GemmaRouter
    @ModuleInfo(key: "input_layernorm") var inNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttn: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFF: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFF: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm_1") var postFF1: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm_2") var postFF2: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm_2") var preFF2: RMSNorm
    @ParameterInfo(key: "layer_scalar") var layerScalar: MLXArray
    var moeRef: [GemmaMoE] = []            // kept in an array so module reflection does not walk into it
    var moe: GemmaMoE { moeRef[0] }
    let sliding: Bool

    init(_ c: GemmaConfig, layer: Int) {
        sliding = c.layerTypes[layer] == "sliding_attention"
        _attn.wrappedValue = GemmaAttention(c, layer: layer)
        _mlp.wrappedValue = GemmaMLP(c.hiddenSize, c.intermediateSize)
        _router.wrappedValue = GemmaRouter(c)
        let n = { RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps) }
        _inNorm.wrappedValue = n(); _postAttn.wrappedValue = n(); _preFF.wrappedValue = n(); _postFF.wrappedValue = n()
        _postFF1.wrappedValue = n(); _postFF2.wrappedValue = n(); _preFF2.wrappedValue = n()
        _layerScalar.wrappedValue = MLXArray.ones([1])
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: KVCache) -> MLXArray {
        var h = x + postAttn(attn(inNorm(x), mask: mask, cache: cache))
        let dense = postFF1(mlp(preFF(h)))
        moe.routerIn = h
        let sparse = postFF2(moe.engine!.moe(moe, preFF2(h)))
        moe.routerIn = nil
        h = h + postFF(dense + sparse)
        return h * layerScalar
    }
}

class GemmaInner: Module {
    @ModuleInfo(key: "embed_tokens") var embed: Embedding     // becomes QuantizedEmbedding at load
    let layers: [GemmaBlock]
    let norm: RMSNorm
    init(_ c: GemmaConfig, q: LingConfig.Quant) {
        _embed.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: c.hiddenSize)
        layers = (0 ..< c.numHiddenLayers).map { GemmaBlock(c, layer: $0) }
        norm = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }
}

class GemmaLM: Module {
    let model: GemmaInner
    init(_ c: GemmaConfig, q: LingConfig.Quant) { model = GemmaInner(c, q: q) }
}

class GemmaModel: Module, ChatLM {
    @ModuleInfo(key: "language_model") var lm: GemmaLM
    let config: GemmaConfig, quant: LingConfig.Quant

    init(_ f: GemmaFile) {
        config = f.textConfig; quant = f.quantization
        _lm.wrappedValue = GemmaLM(f.textConfig, q: f.quantization)
        super.init()
        for b in lm.model.layers { b.moeRef = [GemmaMoE(b)] }
    }

    /// Causal mask (bool), limited to the last `window` keys on sliding layers; nil when nothing is masked.
    private func mask(_ L: Int, _ off: Int, window: Int?) -> MLXArray? {
        let total = off + L
        if L == 1 && (window == nil || total <= window!) { return nil }
        let q = MLXArray(Int32(off) ..< Int32(total)).expandedDimensions(axis: 1)
        let k = MLXArray(Int32(0) ..< Int32(total)).expandedDimensions(axis: 0)
        var m = q .>= k
        if let w = window { m = m .&& ((q - k) .< Int32(w)) }
        return m
    }

    func callAsFunction(_ ids: MLXArray, cache: [KVCache]) -> MLXArray {
        let inner = lm.model
        var h = inner.embed(ids) * pow(Float(config.hiddenSize), 0.5)
        let L = h.dim(1), off = cache[0].offset
        let full = mask(L, off, window: nil), slide = mask(L, off, window: config.slidingWindow)
        for (i, b) in inner.layers.enumerated() {
            h = b(h, mask: b.sliding ? slide : full, cache: cache[i])
        }
        var out = inner.embed.asLinear(inner.norm(h))
        if let cap = config.finalLogitSoftcapping { out = tanh(out / cap) * cap }
        return out
    }

    var numLayers: Int { lm.model.layers.count }
    var moeBlocks: [MoEBlock] { lm.model.layers.map { $0.moe } }
    var moePostNorms: [MLXArray] { lm.model.layers.map { $0.preFF2.weight } }
    func setEmbedding(_ e: FlashEmbedding) {}
    var spec: EngineSpec {
        EngineSpec(numExperts: config.numExperts, topK: config.topKExperts, hidden: config.hiddenSize,
                   moeInter: config.moeIntermediateSize, groupSize: quant.groupSize, bits: quant.bits,
                   firstMoELayer: 0, gelu: true)
    }
}
