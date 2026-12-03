// Kept only so existing references compile. This public source has no expiry date and no kill switch:
// builds run indefinitely.
import Foundation

enum TestGuardState: Equatable { case ok, expired, tampered }

enum TestGuard {
    static let state: TestGuardState = .ok
    static var expired: Bool { false }
    static var fingerprint: String { "" }
    static var expiresDate: Date? { nil }
}
