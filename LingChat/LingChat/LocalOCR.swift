// On-device text recognition (Vision). No network, no key — runs entirely on the phone.
import Vision
import UIKit

enum LocalOCR {
    /// Recognize text in an image's data, on-device. Returns the text (lines joined), or "" if none.
    static func recognize(_ data: Data) -> String {
        guard let img = UIImage(data: data), let cg = img.cgImage else { return "" }
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = true
        req.recognitionLanguages = ["ru-RU", "en-US"]
        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        try? handler.perform([req])
        let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
