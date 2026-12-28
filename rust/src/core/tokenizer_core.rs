// Copyright © Anthony DePasquale

use minijinja::Environment;
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::{DecodeOptions, EncodeOptions, Encoding, Input, Inputs, Tokenizer};

use crate::core::error::CoreError;
use crate::core::sidecars::{self, RuntimeConfiguration, TokenizerMetadata};
use crate::core::template;
use crate::core::tokenizer_json::{self, TokenizerJsonArtifacts};

pub(crate) struct TokenizerCore {
    tokenizer: Tokenizer,
    declared_tokens: DeclaredTokens,
    environment: Environment<'static>,
    pub(crate) metadata: TokenizerMetadata,
}

impl TokenizerCore {
    pub(crate) fn from_directory(directory: &Path) -> Result<Self, CoreError> {
        let artifacts = tokenizer_json::load_artifacts(directory)?;
        let runtime_configuration =
            sidecars::load_runtime_configuration(directory, &artifacts.metadata);
        Self::from_artifacts_and_runtime_configuration(artifacts, runtime_configuration)
    }

    pub(crate) fn from_artifacts_and_runtime_configuration(
        artifacts: TokenizerJsonArtifacts,
        runtime_configuration: RuntimeConfiguration,
    ) -> Result<Self, CoreError> {
        let declared_tokens = DeclaredTokens::new(&artifacts.tokenizer);
        let metadata =
            Self::metadata_from_artifacts(&artifacts, &declared_tokens, runtime_configuration);
        Ok(Self {
            tokenizer: artifacts.tokenizer,
            declared_tokens,
            environment: template::make_environment(),
            metadata,
        })
    }

    fn metadata_from_artifacts(
        artifacts: &TokenizerJsonArtifacts,
        declared_tokens: &DeclaredTokens,
        runtime_configuration: RuntimeConfiguration,
    ) -> TokenizerMetadata {
        let tokenizer = &artifacts.tokenizer;
        let resolve = |token: &Option<String>| {
            token
                .as_deref()
                .and_then(|token| declared_tokens.id(tokenizer, token))
        };
        TokenizerMetadata {
            bos_token_id: resolve(&runtime_configuration.bos_token),
            eos_token_id: resolve(&runtime_configuration.eos_token),
            unknown_token_id: resolve(&runtime_configuration.unknown_token),
            base_vocab_size: tokenizer.get_vocab_size(false),
            total_vocab_size: tokenizer.get_vocab_size(true),
            runtime_configuration,
        }
    }

    pub(crate) fn tokenize(&self, text: &str) -> Result<Vec<String>, CoreError> {
        let encoding = self.encode_one(text, None, false)?;
        Ok(encoding
            .ids()
            .iter()
            .filter_map(|id| self.declared_tokens.token(&self.tokenizer, *id))
            .collect())
    }

    pub(crate) fn encode(
        &self,
        text: &str,
        text_pair: Option<&str>,
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, CoreError> {
        self.encode_one(text, text_pair, add_special_tokens)
            .map(|encoding| signed_ids(&encoding))
    }

    pub(crate) fn encode_batch(
        &self,
        inputs: Vec<(String, Option<String>)>,
        add_special_tokens: bool,
    ) -> Result<Vec<Vec<i32>>, CoreError> {
        let inputs = inputs
            .into_iter()
            .map(|(text, pair)| make_input(text, pair))
            .collect();
        let encodings = self.encode_inputs(Inputs::Batch(inputs), add_special_tokens)?;
        Ok(encodings.iter().map(signed_ids).collect())
    }

    fn encode_one(
        &self,
        text: &str,
        text_pair: Option<&str>,
        add_special_tokens: bool,
    ) -> Result<Encoding, CoreError> {
        let input = make_input(text.to_owned(), text_pair.map(ToOwned::to_owned));
        self.encode_inputs(Inputs::Single(input), add_special_tokens)?
            .pop()
            .ok_or_else(|| CoreError::Internal("the tokenizer returned no encoding".to_owned()))
    }

    fn encode_inputs(
        &self,
        inputs: Inputs,
        add_special_tokens: bool,
    ) -> Result<Vec<Encoding>, CoreError> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        self.tokenizer
            .encode(inputs, &options)
            .wait()
            .map_err(|err| CoreError::Internal(err.to_string()))
    }

    pub(crate) fn decode(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<String, CoreError> {
        let ids = token_ids
            .iter()
            .map(|id| {
                u32::try_from(*id).map_err(|_| {
                    CoreError::MismatchedConfig("Token ids must be non-negative".to_owned())
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.tokenizer
            .decode(&ids, &options)
            .map_err(|err| CoreError::Internal(err.to_string()))
    }

    pub(crate) fn convert_token_to_id(&self, token: &str) -> Option<i32> {
        self.declared_tokens.id(&self.tokenizer, token)
    }

    pub(crate) fn convert_id_to_token(&self, token_id: i32) -> Option<String> {
        u32::try_from(token_id)
            .ok()
            .and_then(|token_id| self.declared_tokens.token(&self.tokenizer, token_id))
    }

    pub(crate) fn apply_chat_template(
        &self,
        template: &str,
        context: JsonValue,
        truncation: bool,
        max_length: Option<usize>,
    ) -> Result<Vec<i32>, CoreError> {
        let rendered = template::render(&self.environment, template, &context)?;
        let mut encoded = self.encode(&rendered, None, false)?;

        if truncation
            && let Some(max_length) = max_length
            && encoded.len() > max_length
        {
            encoded.truncate(max_length);
        }

        Ok(encoded)
    }
}

/// The added tokens that the tokenizer's own lookups know only by their normalized form,
/// such as `▁<s>` for `<s>`, by the name `tokenizer.json` declares.
struct DeclaredTokens {
    tokens: HashMap<u32, String>,
    /// Each declared name's ID, and for each normalized form the ID that the model itself
    /// gives that string, if any.
    ids: HashMap<String, Option<u32>>,
}

impl DeclaredTokens {
    fn new(tokenizer: &Tokenizer) -> Self {
        let tokens: HashMap<u32, String> = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .map(|(id, token)| (id, token.content))
            .filter(|(id, content)| tokenizer.id_to_token(*id).as_ref() != Some(content))
            .collect();
        let mut ids: HashMap<String, Option<u32>> = tokens
            .keys()
            .filter_map(|id| tokenizer.id_to_token(*id))
            .filter(|form| {
                tokenizer
                    .token_to_id(form)
                    .is_some_and(|id| tokens.contains_key(&id))
            })
            .map(|form| (form, None))
            .collect();
        if !ids.is_empty() {
            for (token, id) in tokenizer.get_vocab(false) {
                if let Some(model_id) = ids.get_mut(&token) {
                    *model_id = Some(id);
                }
            }
        }
        ids.extend(
            tokens
                .iter()
                .map(|(id, content)| (content.clone(), Some(*id))),
        );
        Self { tokens, ids }
    }

    fn token(&self, tokenizer: &Tokenizer, id: u32) -> Option<String> {
        self.tokens
            .get(&id)
            .cloned()
            .or_else(|| tokenizer.id_to_token(id))
    }

    fn id(&self, tokenizer: &Tokenizer, token: &str) -> Option<i32> {
        self.ids
            .get(token)
            .copied()
            .unwrap_or_else(|| tokenizer.token_to_id(token))
            .map(|id| id as i32)
    }
}

fn make_input(text: String, text_pair: Option<String>) -> Input {
    match text_pair {
        Some(pair) => Input::Pair(text, pair),
        None => Input::Single(text),
    }
}

fn signed_ids(encoding: &Encoding) -> Vec<i32> {
    encoding.ids().iter().map(|id| *id as i32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn offline_fixture_directory() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Tests/TokenizersTests/Resources")
    }

    #[test]
    fn creates_tokenizer_core_from_offline_fixture_directory() {
        let directory = offline_fixture_directory();
        let core = TokenizerCore::from_directory(&directory)
            .unwrap_or_else(|error| panic!("failed to build tokenizer core: {error}"));

        assert_eq!(core.convert_token_to_id("<unk>"), Some(3));
        assert_eq!(
            core.metadata.runtime_configuration.unknown_token.as_deref(),
            Some("<unk>")
        );
    }

    fn core_from_json(tokenizer_json: &JsonValue, eos_token: &str) -> TokenizerCore {
        let directory =
            std::env::temp_dir().join(format!("tokenizer-core-{}-{eos_token}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let config = serde_json::json!({ "eos_token": eos_token });
        std::fs::write(directory.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();
        std::fs::write(directory.join("tokenizer_config.json"), config.to_string()).unwrap();
        let core = TokenizerCore::from_directory(&directory);
        std::fs::remove_dir_all(&directory).unwrap();
        core.unwrap_or_else(|error| panic!("failed to build tokenizer core: {error}"))
    }

    #[test]
    fn a_normalized_added_token_keeps_its_declared_name() {
        let core = core_from_json(
            &serde_json::json!({
                "version": "1.0",
                "added_tokens": [{
                    "id": 4, "content": "[END]", "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": true, "special": true
                }, {
                    "id": 5, "content": "a", "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": true, "special": false
                }],
                "normalizer": { "type": "Prepend", "prepend": "▁" },
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "BPE", "unk_token": "<unk>",
                    "vocab": { "<unk>": 0, "▁": 1, "b": 2, "▁a": 3 }, "merges": []
                }
            }),
            "[END]",
        );

        assert_eq!(core.convert_token_to_id("[END]"), Some(4));
        assert_eq!(core.convert_id_to_token(4).as_deref(), Some("[END]"));
        assert_eq!(core.metadata.eos_token_id, Some(4));
        assert_eq!(core.convert_token_to_id("b"), Some(2));
        // The normalized form of an added token is only what the model says it is.
        assert_eq!(core.convert_token_to_id("▁[END]"), None);
        assert_eq!(core.convert_token_to_id("a"), Some(5));
        assert_eq!(core.convert_token_to_id("▁a"), Some(3));
    }

    #[test]
    fn a_large_batch_keeps_its_order() {
        let core = TokenizerCore::from_directory(&offline_fixture_directory()).unwrap();
        let texts: Vec<String> = (0..256).map(|index| "offline ".repeat(index + 1)).collect();
        let inputs = texts.iter().map(|text| (text.clone(), None)).collect();

        let batch = core.encode_batch(inputs, false).unwrap();

        let single: Vec<_> = texts
            .iter()
            .map(|text| core.encode(text, None, false).unwrap())
            .collect();
        assert!(single.windows(2).all(|pair| pair[0] != pair[1]));
        assert_eq!(batch, single);
    }
}
