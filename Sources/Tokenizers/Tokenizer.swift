// Copyright © Hugging Face SAS
// Copyright © Anthony DePasquale

import Foundation

/// A type alias for chat messages, represented as key-value pairs.
public typealias Message = [String: any Sendable]

/// A type alias for tool specifications used in chat templating.
public typealias ToolSpec = [String: any Sendable]

/// Errors that can occur during tokenizer operations.
public enum TokenizerError: LocalizedError, Equatable, Sendable {
    case missingConfig
    case chatTemplate(String)
    case missingChatTemplate
    case invalidConfiguration(String)
    case internalError(String)
    case invalidTokenId(Int)
    case invalidStreamingPrefix(tokenId: Int, expectedPrefix: String, actualString: String)

    public var errorDescription: String? {
        switch self {
        case .missingConfig:
            "Tokenizer configuration is missing."
        case let .chatTemplate(message):
            "Chat template error: \(message)"
        case .missingChatTemplate:
            "This tokenizer does not have a chat template, and no template was passed."
        case let .invalidConfiguration(message):
            "Invalid tokenizer configuration: \(message)"
        case let .internalError(message):
            "Internal tokenizer error: \(message)"
        case let .invalidTokenId(id):
            "Invalid token id: \(id)."
        case let .invalidStreamingPrefix(tokenId, expectedPrefix, actualString):
            "Streaming detokenizer prefix invariant violated for token \(tokenId): expected prefix \(expectedPrefix.debugDescription), got \(actualString.debugDescription)."
        }
    }
}

package enum JSONBridge {
    package static func foundationObject(from value: Any) throws(TokenizerError) -> Any {
        switch value {
        case let value as String:
            return value
        case let value as Bool:
            return value
        case let value as Int:
            return value
        case let value as Int8:
            return Int(value)
        case let value as Int16:
            return Int(value)
        case let value as Int32:
            return Int(value)
        case let value as Int64:
            return Int(value)
        case let value as UInt:
            return value
        case let value as UInt8:
            return Int(value)
        case let value as UInt16:
            return Int(value)
        case let value as UInt32:
            return Int(value)
        case let value as UInt64:
            return Int(value)
        case let value as Double:
            return value
        case let value as Float:
            return Double(value)
        case let value as NSNumber:
            return value
        case is NSNull:
            return NSNull()
        case let value as [String: any Sendable]:
            var result: [String: Any] = [:]
            result.reserveCapacity(value.count)
            for (key, nestedValue) in value {
                result[key] = try foundationObject(from: nestedValue)
            }
            return result
        case let value as [String: Any]:
            var result: [String: Any] = [:]
            result.reserveCapacity(value.count)
            for (key, nestedValue) in value {
                result[key] = try foundationObject(from: nestedValue)
            }
            return result
        case let value as [any Sendable]:
            var result: [Any] = []
            result.reserveCapacity(value.count)
            for nestedValue in value {
                result.append(try foundationObject(from: nestedValue))
            }
            return result
        case let value as [Any]:
            var result: [Any] = []
            result.reserveCapacity(value.count)
            for nestedValue in value {
                result.append(try foundationObject(from: nestedValue))
            }
            return result
        default:
            let mirror = Mirror(reflecting: value)
            switch mirror.displayStyle {
            case .optional:
                guard let child = mirror.children.first else {
                    return NSNull()
                }
                return try foundationObject(from: child.value)
            case .collection, .set:
                var result: [Any] = []
                for child in mirror.children {
                    result.append(try foundationObject(from: child.value))
                }
                return result
            case .dictionary:
                var result: [String: Any] = [:]
                for child in mirror.children {
                    let entryMirror = Mirror(reflecting: child.value)
                    let entryChildren = Array(entryMirror.children)
                    guard
                        entryChildren.count == 2,
                        let key = entryChildren[0].value as? String
                    else {
                        throw TokenizerError.invalidConfiguration(
                            "Tokenizer JSON bridge only supports string-keyed dictionaries"
                        )
                    }
                    result[key] = try foundationObject(from: entryChildren[1].value)
                }
                return result
            default:
                throw TokenizerError.invalidConfiguration(
                    "Tokenizer JSON bridge cannot encode value of type \(type(of: value))"
                )
            }
        }
    }

    package static func jsonString(from value: Any) throws(TokenizerError) -> String {
        let object = try foundationObject(from: value)
        let data: Data
        do {
            data = try JSONSerialization.data(withJSONObject: object)
        } catch {
            throw TokenizerError.internalError(error.localizedDescription)
        }
        return String(decoding: data, as: UTF8.self)
    }
}

/// Overrides for selecting which chat template to use when applying chat formatting.
public enum ChatTemplateOverride: Sendable {
    /// A Jinja template to use for the conversation.
    ///
    /// Normally it is not necessary to provide a template, since it will be read from the tokenizer config.
    case literal(String)

    /// For models whose tokenizer config includes multiple chat templates, the template can be specified by name.
    ///
    /// Normally this is not necessary.
    case name(String)
}

/// A complete tokenizer interface supporting encoding, decoding, and chat template functionality.
///
/// This is the main protocol that defines all tokenizer operations, including text processing,
/// chat template application, and special token handling.
public protocol Tokenizer: Sendable {
    /// Splits `text` into the subword token strings the tokenizer's model produces, without converting them to IDs and without adding special tokens.
    ///
    /// - Throws: ``TokenizerError`` if tokenization fails.
    func tokenize(text: String) throws(TokenizerError) -> [String]

    /// Encodes `text` (optionally paired with a second sequence) to vocabulary IDs.
    ///
    /// - Parameters:
    ///   - text: Primary text to encode.
    ///   - textPair: Secondary text for sentence-pair models, or `nil` for single-sequence encoding. Maps to Rust `Input::Pair` when supplied.
    ///   - addSpecialTokens: When `true`, applies the tokenizer's post-processor so that any required special tokens (such as bos/eos) are inserted.
    /// - Throws: ``TokenizerError`` if encoding fails.
    /// - Returns: Vocabulary IDs for the encoded input.
    func encode(text: String, textPair: String?, addSpecialTokens: Bool) throws(TokenizerError) -> [Int]

    /// Encodes a batch of inputs to vocabulary IDs in parallel. Each pair element supplies the primary text and an optional `textPair` for sentence-pair encoding.
    ///
    /// - Parameters:
    ///   - inputs: The batch of inputs.
    ///   - addSpecialTokens: When `true`, applies the tokenizer's post-processor to every entry.
    /// - Throws: ``TokenizerError`` if any entry fails to encode.
    /// - Returns: One token-ID array per input, in the same order.
    func encodeBatch(_ inputs: [(text: String, textPair: String?)], addSpecialTokens: Bool) throws(TokenizerError) -> [[Int]]

    /// Decodes a sequence of vocabulary IDs back to text.
    ///
    /// - Parameters:
    ///   - tokenIds: Vocabulary IDs to decode.
    ///   - skipSpecialTokens: When `true`, omits any special tokens from the decoded string.
    /// - Throws: ``TokenizerError`` if decoding fails or any token id is out of range.
    /// - Returns: Decoded text.
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) throws(TokenizerError) -> String

    /// Returns the vocabulary ID for `token`, or `nil` if it is not in the vocabulary.
    func convertTokenToId(_ token: String) -> Int?

    /// Returns the token string for vocabulary ID `id`, or `nil` if no such ID exists.
    func convertIdToToken(_ id: Int) -> String?

    /// The beginning-of-sequence token, if the tokenizer defines one.
    var bosToken: String? { get }

    /// The end-of-sequence token, if the tokenizer defines one.
    var eosToken: String? { get }

    /// The unknown token, if the tokenizer defines one.
    var unknownToken: String? { get }

    /// The size of the tokenizer's vocabulary.
    ///
    /// - Parameter withAddedTokens: When `true`, the result is the base model vocabulary size plus
    ///   any added tokens that are not already present in the base vocabulary, matching
    ///   `len(tokenizer)` in the Hugging Face Python library. When `false`, the result is the base
    ///   model vocabulary size only, matching Python's `vocab_size` property and the
    ///   `get_vocab_size(with_added_tokens: false)` flavor of the upstream Rust API.
    /// - Returns: The vocabulary size.
    func getVocabSize(withAddedTokens: Bool) -> Int

    /// `true` when the tokenizer carries at least one chat template that ``applyChatTemplate(messages:chatTemplate:addGenerationPrompt:truncation:maxLength:tools:additionalContext:)`` can use without an override.
    var hasChatTemplate: Bool { get }

    /// Renders `messages` through the selected chat template and tokenizes the resulting string.
    ///
    /// - Parameters:
    ///   - messages: The conversation to render. Each message is a dictionary; the keys expected depend on the template (typically `"role"` and `"content"`).
    ///   - chatTemplate: Optional override that selects either a literal Jinja template or a named template from the tokenizer config. Pass `nil` to use the tokenizer's default.
    ///   - addGenerationPrompt: When `true`, appends the prompt suffix that cues the model to begin a new assistant turn.
    ///   - truncation: When `true`, truncates the output to fit within `maxLength` (or the model's max length).
    ///   - maxLength: Maximum token count when truncation is enabled. Capped by the model's max length when both are set.
    ///   - tools: Optional list of tool specifications passed to the template (used by tool-calling models).
    ///   - additionalContext: Extra key-value pairs merged into the template's render context.
    /// - Throws: ``TokenizerError`` if no template is available, the override cannot be resolved, or the template fails to render.
    /// - Returns: Vocabulary IDs for the rendered chat prompt.
    func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateOverride?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws(TokenizerError) -> [Int]
}

extension Tokenizer {
    public var hasChatTemplate: Bool { false }

    /// Convenience overload that supplies default values for every parameter except `messages`.
    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateOverride? = nil,
        addGenerationPrompt: Bool = true,
        truncation: Bool = false,
        maxLength: Int? = nil,
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws(TokenizerError) -> [Int] {
        try applyChatTemplate(
            messages: messages,
            chatTemplate: chatTemplate,
            addGenerationPrompt: addGenerationPrompt,
            truncation: truncation,
            maxLength: maxLength,
            tools: tools,
            additionalContext: additionalContext
        )
    }

    /// Convenience overload that takes a literal Jinja template string instead of a ``ChatTemplateOverride``.
    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: String,
        addGenerationPrompt: Bool = true,
        truncation: Bool = false,
        maxLength: Int? = nil,
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws(TokenizerError) -> [Int] {
        try applyChatTemplate(
            messages: messages,
            chatTemplate: .literal(chatTemplate),
            addGenerationPrompt: addGenerationPrompt,
            truncation: truncation,
            maxLength: maxLength,
            tools: tools,
            additionalContext: additionalContext
        )
    }
}

public extension Tokenizer {
    /// Single-sequence convenience: encodes `text` to vocabulary IDs.
    func encode(text: String, addSpecialTokens: Bool = true) throws(TokenizerError) -> [Int] {
        try encode(text: text, textPair: nil, addSpecialTokens: addSpecialTokens)
    }

    /// Single-sequence batch convenience: encodes each text without a pair sequence.
    func encodeBatch(texts: [String], addSpecialTokens: Bool = true) throws(TokenizerError) -> [[Int]] {
        try encodeBatch(texts.map { ($0, nil) }, addSpecialTokens: addSpecialTokens)
    }

    /// Allows the tokenizer to be invoked as a function, equivalent to calling ``encode(text:addSpecialTokens:)``.
    func callAsFunction(_ text: String, addSpecialTokens: Bool = true) throws(TokenizerError) -> [Int] {
        try encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    /// Decodes a sequence of vocabulary IDs back to text without skipping special tokens.
    func decode(tokenIds: [Int]) throws(TokenizerError) -> String {
        try decode(tokenIds: tokenIds, skipSpecialTokens: false)
    }

    /// Returns the result of ``convertTokenToId(_:)`` for each input token.
    func convertTokensToIds(_ tokens: [String]) -> [Int?] {
        tokens.map { convertTokenToId($0) }
    }

    /// Returns the result of ``convertIdToToken(_:)`` for each input ID.
    func convertIdsToTokens(_ ids: [Int]) -> [String?] {
        ids.map { convertIdToToken($0) }
    }

    /// The vocabulary ID of ``bosToken``, if present.
    var bosTokenId: Int? { bosToken.flatMap { convertTokenToId($0) } }
    /// The vocabulary ID of ``eosToken``, if present.
    var eosTokenId: Int? { eosToken.flatMap { convertTokenToId($0) } }
    /// The vocabulary ID of ``unknownToken``, if present.
    var unknownTokenId: Int? { unknownToken.flatMap { convertTokenToId($0) } }
}

/// A `Tokenizer` that exposes a raw decode path for streaming detokenization.
///
/// Conforming tokenizers promise that ``rawDecode(tokenIds:skipSpecialTokens:)``
/// returns text without `cleanUp(text:)` post-processing — no whitespace
/// fixups, no contraction rewrites, nothing that would break the byte-prefix
/// monotonicity ``StreamingDetokenizer`` depends on.
public protocol StreamingDecodeTokenizer: Tokenizer {
    func rawDecode(tokenIds: [Int], skipSpecialTokens: Bool) throws(TokenizerError) -> String
}

/// Concrete ``Tokenizer`` conformance returned by ``AutoTokenizer``. Wraps a
/// `RustTokenizer` and applies chat-template policy from the runtime configuration.
package final class PreTrainedTokenizer: Sendable, Tokenizer, StreamingDecodeTokenizer {
    package let rustTokenizer: RustTokenizer
    package let runtimeConfiguration: TokenizerRuntimeConfiguration

    public var bosToken: String? { runtimeConfiguration.bosToken ?? rustTokenizer.bosToken }
    public var eosToken: String? { runtimeConfiguration.eosToken ?? rustTokenizer.eosToken }
    public var unknownToken: String? { runtimeConfiguration.unknownToken ?? rustTokenizer.unknownToken }
    public var bosTokenId: Int? { rustTokenizer.bosTokenId }
    public var eosTokenId: Int? { rustTokenizer.eosTokenId }
    public var unknownTokenId: Int? { rustTokenizer.unknownTokenId }

    public func getVocabSize(withAddedTokens: Bool) -> Int {
        rustTokenizer.getVocabSize(withAddedTokens: withAddedTokens)
    }

    package init(
        rustTokenizer: RustTokenizer,
        runtimeConfiguration: TokenizerRuntimeConfiguration
    ) {
        self.rustTokenizer = rustTokenizer
        self.runtimeConfiguration = runtimeConfiguration
    }

    package func selectedChatTemplate(
        chatTemplate: ChatTemplateOverride?,
        tools: [ToolSpec]?
    ) throws(TokenizerError) -> String {
        try runtimeConfiguration.selectedChatTemplate(chatTemplate: chatTemplate, tools: tools)
    }

    package func chatTemplateContextObject(
        messages: [Message],
        addGenerationPrompt: Bool,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws(TokenizerError) -> [String: Any] {
        try runtimeConfiguration.chatTemplateContextObject(
            messages: messages,
            addGenerationPrompt: addGenerationPrompt,
            tools: tools,
            additionalContext: additionalContext
        )
    }

    package func effectiveChatTemplateMaxLength(_ maxLength: Int?) -> Int? {
        runtimeConfiguration.effectiveChatTemplateMaxLength(maxLength)
    }

    package func renderChatTemplateToString(
        template: String,
        contextObject: [String: Any]
    ) throws(TokenizerError) -> String {
        try rustTokenizer.renderChatTemplate(template: template, contextObject: contextObject)
    }

    package func renderChatTemplateToString(
        messages: [Message],
        chatTemplate: ChatTemplateOverride?,
        addGenerationPrompt: Bool,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws(TokenizerError) -> String {
        let selectedTemplate = try selectedChatTemplate(chatTemplate: chatTemplate, tools: tools)
        let contextObject = try chatTemplateContextObject(
            messages: messages,
            addGenerationPrompt: addGenerationPrompt,
            tools: tools,
            additionalContext: additionalContext
        )
        return try renderChatTemplateToString(template: selectedTemplate, contextObject: contextObject)
    }

    package func cleanUp(text: String) -> String {
        guard runtimeConfiguration.cleanUpTokenizationSpaces else { return text }

        return
            text
            .replacingOccurrences(of: " .", with: ".")
            .replacingOccurrences(of: " ?", with: "?")
            .replacingOccurrences(of: " !", with: "!")
            .replacingOccurrences(of: " ,", with: ",")
            .replacingOccurrences(of: " ' ", with: "'")
            .replacingOccurrences(of: " n't", with: "n't")
            .replacingOccurrences(of: " 'm", with: "'m")
            .replacingOccurrences(of: " 's", with: "'s")
            .replacingOccurrences(of: " 've", with: "'ve")
            .replacingOccurrences(of: " 're", with: "'re")
    }

    public func tokenize(text: String) throws(TokenizerError) -> [String] {
        try rustTokenizer.tokenize(text: text)
    }

    public func encode(text: String, textPair: String?, addSpecialTokens: Bool) throws(TokenizerError) -> [Int] {
        try rustTokenizer.encode(text: text, textPair: textPair, addSpecialTokens: addSpecialTokens)
    }

    public func encodeBatch(_ inputs: [(text: String, textPair: String?)], addSpecialTokens: Bool) throws(TokenizerError) -> [[Int]] {
        try rustTokenizer.encodeBatch(inputs, addSpecialTokens: addSpecialTokens)
    }

    public func decode(tokenIds: [Int], skipSpecialTokens: Bool) throws(TokenizerError) -> String {
        let decoded = try rustTokenizer.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
        return cleanUp(text: decoded)
    }

    /// Decodes without applying the cleanUp post-processing pass. Used by
    /// ``StreamingDetokenizer`` to keep the decoder byte-prefix-monotonic so
    /// retroactive cleanup rewrites (e.g. inserting an apostrophe across a
    /// contraction) cannot trip the prefix invariant.
    public func rawDecode(tokenIds: [Int], skipSpecialTokens: Bool) throws(TokenizerError) -> String {
        try rustTokenizer.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    public func convertTokenToId(_ token: String) -> Int? {
        rustTokenizer.convertTokenToId(token)
    }

    public func convertIdToToken(_ id: Int) -> String? {
        rustTokenizer.convertIdToToken(id)
    }

    public var hasChatTemplate: Bool {
        runtimeConfiguration.hasChatTemplate
    }

    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateOverride?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws(TokenizerError) -> [Int] {
        let selectedTemplate = try selectedChatTemplate(chatTemplate: chatTemplate, tools: tools)
        let contextObject = try chatTemplateContextObject(
            messages: messages,
            addGenerationPrompt: addGenerationPrompt,
            tools: tools,
            additionalContext: additionalContext
        )
        return try rustTokenizer.applyChatTemplate(
            template: selectedTemplate,
            contextObject: contextObject,
            truncation: truncation,
            maxLength: effectiveChatTemplateMaxLength(maxLength)
        )
    }
}

/// A namespace for automatically creating appropriate tokenizer instances.
public enum AutoTokenizer {}
